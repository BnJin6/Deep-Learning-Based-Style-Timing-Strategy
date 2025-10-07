import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ==================== 数据准备模块 ====================
class FeatureEngineering:
    """特征工程类：构建研报中的趋势和拐点特征"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        
    def calculate_moving_average_signals(self, data, short_windows=[1,5,10,15,20], 
                                        long_windows=[5,10,15,20,30,40,60,90,120,180,250]):
        """多组双均线系统"""
        signals = []
        for short in short_windows:
            for long in long_windows:
                if long > short:
                    ma_short = data.rolling(window=short).mean()
                    ma_long = data.rolling(window=long).mean()
                    signal = (ma_short > ma_long).astype(int)
                    signals.append(signal)
        
        # 计算金叉/死叉比例
        signals_df = pd.DataFrame(signals).T
        golden_cross_ratio = signals_df.mean(axis=1)
        return golden_cross_ratio
    
    def calculate_momentum_features(self, small_cap_ret, large_cap_ret, windows=[5,10,20,30,40,50,60]):
        """动量特征"""
        features = {}
        for w in windows:
            small_momentum = small_cap_ret.rolling(window=w).sum()
            large_momentum = large_cap_ret.rolling(window=w).sum()
            features[f'momentum_diff_{w}'] = small_momentum - large_momentum
        return pd.DataFrame(features)
    
    def calculate_volume_features(self, small_volume, large_volume, windows=[5,10,20,30,40,50,60]):
        """成交额特征"""
        features = {}
        for w in windows:
            small_vol = small_volume.rolling(window=w).sum()
            large_vol = large_volume.rolling(window=w).sum()
            features[f'volume_ratio_{w}'] = small_vol / (large_vol + 1e-8)
        return pd.DataFrame(features)
    
    def calculate_volatility_features(self, small_cap_ret, large_cap_ret, windows=[10,20,30,40,50,60]):
        """波动率特征"""
        features = {}
        for w in windows:
            small_vol = small_cap_ret.rolling(window=w).std()
            large_vol = large_cap_ret.rolling(window=w).std()
            features[f'volatility_ratio_{w}'] = small_vol / (large_vol + 1e-8)
        return pd.DataFrame(features)
    
    def calculate_correlation_features(self, small_cap_prices, large_cap_prices, windows=[10,20,30,40,50,60]):
        """相关性特征（简化版）"""
        features = {}
        for w in windows:
            corr = small_cap_prices.rolling(window=w).corr(large_cap_prices)
            features[f'correlation_{w}'] = corr
        return pd.DataFrame(features)
    
    def calculate_congestion_score(self, features_df, quantile_window=252*3):
        """拥挤度得分计算"""
        congestion_scores = pd.DataFrame(index=features_df.index)
        
        for col in features_df.columns:
            rolling_quantile = features_df[col].rolling(window=quantile_window, min_periods=quantile_window//2).apply(
                lambda x: pd.Series(x).rank().iloc[-1] / len(x), raw=False
            )
            congestion_scores[f'{col}_quantile'] = rolling_quantile
        
        # 小市值拥挤度：取高分位数的均值
        small_cap_congestion = congestion_scores.apply(
            lambda x: x.nlargest(len(x)//2).mean() if len(x) > 0 else np.nan, axis=1
        )
        
        # 大市值拥挤度：取低分位数的均值
        large_cap_congestion = congestion_scores.apply(
            lambda x: x.nsmallest(len(x)//2).mean() if len(x) > 0 else np.nan, axis=1
        )
        
        return small_cap_congestion, large_cap_congestion


# ==================== 数据集类 ====================
class TimeSeriesDataset(Dataset):
    """时间序列数据集"""
    
    def __init__(self, features, labels, seq_length=20):
        self.features = torch.FloatTensor(features)
        self.labels   = torch.FloatTensor(labels)
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.features) - self.seq_length
    
    def __getitem__(self, idx):
        x = self.features[idx:idx+self.seq_length]
        y = self.labels[idx+self.seq_length]
        return x, y


# ==================== 深度学习模型 ====================
class MarketCapTimingModel(nn.Module):
    """市值因子择时模型: 结合LSTM和注意力机制"""
    
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.3):
        super(MarketCapTimingModel, self).__init__()
        
        # LSTM层捕捉时间序列特征
        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0
        )
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim = hidden_dim,
            num_heads = 4,
            dropout   = dropout, batch_first = True
        )
        
        # 全连接层
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 3)  # 输出3个类别：买入(1)、持有(0)、卖出(-1)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x):
        # LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 层归一化
        lstm_out = self.layer_norm(lstm_out)
        
        # 自注意力机制
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # 取最后一个时间步
        last_out = attn_out[:, -1, :]
        
        # 全连接层
        out = self.relu(self.fc1(last_out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        
        return out   #[B,3]


class TrendInflectionModel(nn.Module):
    """趋势+拐点双分支模型"""
    
    def __init__(self, trend_input_dim, inflection_input_dim, hidden_dim=128, dropout=0.3):
        super(TrendInflectionModel, self).__init__()
        
        # 趋势分支（宏观指标）
        self.trend_lstm = nn.LSTM(
            input_size=trend_input_dim,
            hidden_size=hidden_dim//2,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )
        
        # 拐点分支（拥挤度指标）
        self.inflection_lstm = nn.LSTM(
            input_size=inflection_input_dim,
            hidden_size=hidden_dim//2,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )
        
        # 融合层
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # 输出层
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 3)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, trend_x, inflection_x):
        # 趋势分支
        trend_out, _ = self.trend_lstm(trend_x)
        
        # 拐点分支
        inflection_out, _ = self.inflection_lstm(inflection_x)
        
        # 特征融合
        combined = torch.cat([trend_out, inflection_out], dim=-1)
        
        # 注意力融合
        fused, _ = self.fusion_attention(combined, combined, combined)
        
        # 取最后时间步
        last_out = fused[:, -1, :]
        
        # 输出层
        out = self.relu(self.fc1(last_out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        
        return out


# ==================== 训练器 ====================
class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device).long()
            
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device).long()
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
        
        accuracy = correct / total
        avg_loss = total_loss / len(val_loader)
        
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader, epochs=100, early_stop_patience=10):
        """完整训练流程"""
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            self.scheduler.step(val_loss)
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                
            if patience_counter >= early_stop_patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
        
        # 加载最佳模型
        self.model.load_state_dict(torch.load('best_model.pth'))
        return self.model
    
    def predict(self, test_loader):
        """预测"""
        self.model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch_x, _ in test_loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                predictions.extend(predicted.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(predictions), np.array(probabilities)


# ==================== 信号生成器 ====================
class SignalGenerator:
    """择时信号生成器"""
    
    def __init__(self, model, threshold_high=0.6, threshold_low=0.4):
        self.model = model
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low
        
    def generate_signals(self, probabilities):
        """
        根据模型输出概率生成交易信号
        probabilities: shape (n_samples, 3) [卖出概率, 持有概率, 买入概率]
        返回: -1(卖出), 0(持有), 1(买入)
        """
        signals = np.zeros(len(probabilities))
        
        for i, probs in enumerate(probabilities):
            sell_prob, hold_prob, buy_prob = probs
            
            # 买入信号：买入概率高于阈值
            if buy_prob > self.threshold_high:
                signals[i] = 1
            # 卖出信号：卖出概率高于阈值
            elif sell_prob > self.threshold_high:
                signals[i] = -1
            # 持有信号：其他情况
            else:
                signals[i] = 0
        
        return signals
    
    def backtest(self, signals, market_cap_returns):
        """简单回测"""
        portfolio_returns = []
        position = 0
        
        for i, signal in enumerate(signals):
            if i == 0:
                position = signal
            else:
                # 根据前一天的信号决定今天的持仓
                if position == 1:  # 持有小市值
                    portfolio_returns.append(market_cap_returns[i])
                elif position == -1:  # 持有大市值（做空小市值）
                    portfolio_returns.append(-market_cap_returns[i])
                else:  # 空仓
                    portfolio_returns.append(0)
                
                position = signal
        
        portfolio_returns = np.array(portfolio_returns)
        cumulative_returns = (1 + portfolio_returns).cumprod()
        
        # 计算业绩指标
        annual_return = (cumulative_returns[-1] ** (252 / len(portfolio_returns))) - 1
        annual_vol = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_vol if annual_vol > 0 else 0
        max_drawdown = self._calculate_max_drawdown(cumulative_returns)
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'cumulative_returns': cumulative_returns
        }
    
    def _calculate_max_drawdown(self, cumulative_returns):
        """计算最大回撤"""
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown.min()


# ==================== 使用示例 ====================
def example_usage():
    """使用示例"""
    # 1. 准备模拟数据（实际使用时替换为真实数据）
    n_samples = 2000
    n_features = 50  # 趋势特征 + 拐点特征总数
    
    # 模拟特征数据
    X = np.random.randn(n_samples, n_features)
    
    # 模拟标签：0(卖出), 1(持有), 2(买入)
    y = np.random.randint(0, 3, n_samples)
    
    # 模拟市值因子收益率
    market_cap_returns = np.random.randn(n_samples) * 0.02
    
    # 2. 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. 划分训练集、验证集、测试集
    train_size = int(0.6 * n_samples)
    val_size = int(0.2 * n_samples)
    
    X_train = X_scaled[:train_size]
    y_train = y[:train_size]
    
    X_val = X_scaled[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    
    X_test = X_scaled[train_size+val_size:]
    y_test = y[train_size+val_size:]
    returns_test = market_cap_returns[train_size+val_size:]
    
    # 4. 创建数据集和数据加载器
    seq_length = 20
    train_dataset = TimeSeriesDataset(X_train, y_train, seq_length)
    val_dataset = TimeSeriesDataset(X_val, y_val, seq_length)
    test_dataset = TimeSeriesDataset(X_test, y_test, seq_length)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 5. 创建模型
    model = MarketCapTimingModel(input_dim=n_features, hidden_dim=128, num_layers=2, dropout=0.3)
    
    # 6. 训练模型
    trainer = ModelTrainer(model)
    trained_model = trainer.train(train_loader, val_loader, epochs=50, early_stop_patience=10)
    
    # 7. 预测
    predictions, probabilities = trainer.predict(test_loader)
    
    # 8. 生成交易信号
    signal_generator = SignalGenerator(trained_model, threshold_high=0.6, threshold_low=0.4)
    signals = signal_generator.generate_signals(probabilities)
    
    # 9. 回测
    backtest_results = signal_generator.backtest(signals, returns_test[seq_length:])
    
    print("\n回测结果:")
    print(f"年化收益率: {backtest_results['annual_return']:.2%}")
    print(f"年化波动率: {backtest_results['annual_volatility']:.2%}")
    print(f"夏普比率: {backtest_results['sharpe_ratio']:.2f}")
    print(f"最大回撤: {backtest_results['max_drawdown']:.2%}")
    
    return trained_model, backtest_results


if __name__ == "__main__":
    print("市值因子择时深度学习模型")
    print("=" * 60)
    print("\n模型特点:")
    print("1. 结合研报中的趋势模型（宏观指标）和拐点模型（拥挤度指标）")
    print("2. 使用LSTM捕捉时间序列特征")
    print("3. 引入注意力机制关注重要特征")
    print("4. 输出三分类信号：买入(1)、持有(0)、卖出(-1)")
    print("5. 支持双分支模型分别处理趋势和拐点特征")
    print("\n开始训练示例...")
    print("=" * 60)
    
    # 运行示例
    model, results = example_usage()