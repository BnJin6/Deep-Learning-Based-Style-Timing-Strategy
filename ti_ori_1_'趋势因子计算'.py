from quant.util.util import read_data_from_dir, get_factor_group_returns, show_pic, summary_simple
import utils
import pandas as pd
import numpy as np
from scipy.stats import linregress


def cal_regression_annual_return(return_series, return_type="log_return"):
    assert return_type in ("log_return", "just_return")

    # 计算累积收益率
    if return_type == "just_return":
        return_cum = (1 + return_series).cumprod()
    else:
        return_cum = np.exp(return_series.cumsum())

    ln_return_cum_diff = np.log(return_cum) - np.log(return_cum.iloc[0])
    t = np.arange(len(ln_return_cum_diff))  # 构造 t 值，从 0 开始递增

    # 线性回归，获取斜率 k
    slope, _, _, _, _ = linregress(t, ln_return_cum_diff)
    # 计算回归年化收益，乘以 250 个交易日
    regression_annual_return = slope * 250
    return regression_annual_return


def cal_longest_new_high_days(return_series, return_type="log_return"):
    assert return_type in ("log_return", "just_return")

    # 计算累积收益率
    if return_type == "just_return":
        return_cum = (1 + return_series).cumprod()
    else:
        return_cum = np.exp(return_series.cumsum())

    new_high_days = []
    last_new_high_day = 0
    max_return_cum = return_cum.iloc[0]

    for i in range(1, len(return_cum)):
        if return_cum.iloc[i] > max_return_cum:
            days_since_last_high = i - last_new_high_day
            new_high_days.append(days_since_last_high)
            max_return_cum = return_cum.iloc[i]
            last_new_high_day = i

    longest_days = max(new_high_days)
    return longest_days


def gen_ma_pairs():
    short_windows = [1, 5, 10, 15, 20]
    long_windows = [5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 250]

    ma_pairs = []
    for short in short_windows:
        for long in long_windows:
            if long > short:
                ma_pairs.append((short, long))
    return ma_pairs


def gen_golden_death_ratio(df, factor_name):
    # 获取均线组合
    ma_pairs = gen_ma_pairs()

    # 确保数据按日期排序
    df = df.sort_values('date').reset_index(drop=True).copy()

    # 收集所有需要计算的窗口大小
    all_windows = set()
    for short, long in ma_pairs:
        all_windows.add(short)
        all_windows.add(long)
    all_windows = list(all_windows)

    # 全局计算所有需要的均线，避免重复计算
    for window in all_windows:
        df[f'ma_{window}'] = df[factor_name].rolling(window=window).mean()

    # 初始化计数数组
    golden_counts = np.zeros(len(df), dtype=int)
    death_counts = np.zeros(len(df), dtype=int)

    # 对每个均线组合进行向量化处理
    for short, long in ma_pairs:
        # 获取短均线和长均线列
        short_col = f'ma_{short}'
        long_col = f'ma_{long}'

        # # 计算前一天的值（移位操作）
        # prev_short = df[short_col].shift(1)
        # prev_long = df[long_col].shift(1)
        # golden_conditions = (prev_short <= prev_long) & (df[short_col] > df[long_col])
        # death_conditions = (prev_short >= prev_long) & (df[short_col] < df[long_col])

        golden_conditions = df[short_col] > df[long_col]
        death_conditions = df[short_col] < df[long_col]

        # 排除NaN值
        valid_mask = ~(df[short_col].isna() | df[long_col].isna())  # 必须要求两者不为空
        golden_conditions = golden_conditions & valid_mask
        death_conditions = death_conditions & valid_mask

        # 累加计数（只从start_idx开始），还可以保存每次的condition，最后求和，效率提升不大
        golden_counts += golden_conditions.astype(int).values
        death_counts += death_conditions.astype(int).values

    # 计算结果
    total_pairs = len(ma_pairs)
    result_df = pd.DataFrame({
        'date': df['date'],
        'golden_count': golden_counts,
        'death_count': death_counts,
    })

    # 计算比例
    result_df['golden_ratio'] = result_df['golden_count'] / total_pairs
    result_df['death_ratio'] = result_df['death_count'] / total_pairs
    return result_df

"""
数据读取 + 预处理
"""
def read_data():
    df_ms = utils.read_data_from_dir("./data/55_筹码结构/原始文件")
    df_ms.columns = ['date', 'code', 'open', 'close', 'low', 'high', 'vwap', 'volume', 'capitalization', 'market_cap',
                     'turnover_rate']
    df_ms.sort_values(by=['date', "code"], ascending=True, inplace=True)
    df_ms = df_ms[df_ms['volume'] > 0]
    df_ms = df_ms[df_ms['market_cap'] > 0]
    df_ms = df_ms.reset_index(drop=True)
    df_ms = df_ms[['date', 'code', 'close', 'vwap', 'volume', 'market_cap']]
    return df_ms


def read_index_data():
    df = pd.read_excel("./data/_macroindex.xlsx")

    df.columns = df.iloc[2, :] # 'S0069672_ema','S0069669_ema'....
    df = df.iloc[4:, :]

    df = df.set_index("指标ID")
    df.index.name = "date"
    df = df.replace(0, np.nan)
    return df


def preprocess_csv(df):
    # 按日历日升采样（如果数据频率不是日度，升采样到日度；如果已经是日度，此操作无影响）
    df = df.asfreq('D', method='ffill')
    cols_fillna0 = ["S5104483"]
    print(len(df.columns))
    assert len(df.columns) == 12

    for col in df.columns:
        if col not in cols_fillna0:  # 前向填充
            df[col] = df[col].ffill()
        else:
            df[col] = df[col].fillna(0)

    # rolling 各个宏观指标
    df['S0069672_ema'] = df['S0069672'].ewm(span=364, adjust=False).mean()
    df['S0069669_ema'] = df['S0069669'].ewm(span=364, adjust=False).mean()
    df['copper_gold_ratio'] = df['S0069672_ema'] / df['S0069669_ema']
    df['S0031550_28d_ma']   = df['S0031550'].rolling(window=28, min_periods=1).mean()

    df['S5417017_28d_ma'] = df['S5417017'].rolling(window=28, min_periods=1).mean()
    df['S5417018_28d_ma'] = df['S5417018'].rolling(window=28, min_periods=1).mean()
    df['S5417019_28d_ma'] = df['S5417019'].rolling(window=28, min_periods=1).mean()
    df['PTA'] = (df['S5417017_28d_ma'] + df['S5417018_28d_ma'] + df['S5417019_28d_ma']) / 3
    df['S5919832_28d_ma'] = df['S5919832'].rolling(window=28, min_periods=1).mean()
    df['S5104483_28d_ma'] = df['S5104483'].rolling(window=28, min_periods=1).mean()  # 缺失值填0

    # 流动性维度
    df['M0041653_ema'] = df['M0041653'].ewm(span=364, adjust=False).mean()
    df['M0017142_ema'] = df['M0017142'].ewm(span=364, adjust=False).mean()
    df['S0059744_ema'] = df['S0059744'].ewm(span=364, adjust=False).mean()
    df['S0059749_ema'] = df['S0059749'].ewm(span=7, adjust=False).mean()
    cols_economic = ["copper_gold_ratio", "S0031550_28d_ma", "PTA", "S5919832_28d_ma", "S5104483_28d_ma"]
    cols_liq = ["M0041653_ema", "M0017142_ema", "S0059744_ema", "S0059749_ema"]
    return df, cols_economic, cols_liq


"""
市值因子收益率计算
"""
def cal_mv_factor_return(df):
    """
    计算市值因子每日收益率
    """
    df = df.sort_values(['date', 'code'])

    # 计算每日对数收益率
    df['log_return'] = df.groupby('code')['close'].apply(
        lambda x: np.log(x / x.shift(1))
    )

    # 计算过去63日平均成交额和平均总市值
    rolling_window = 63
    df['avg_turnover_63d'] = df.groupby('code')['volume'].rolling(rolling_window).mean().reset_index(0, drop=True)
    df['avg_market_cap_63d'] = df.groupby('code')['market_cap'].rolling(rolling_window).mean().reset_index(0, drop=True)

    # 计算每个交易日的市值因子收益率
    def calculate_daily_factor_return(date_df):
        # 剔除过去63日平均成交额位于后10%的股票
        quantile_10 = date_df['avg_turnover_63d'].quantile(0.1)
        filtered_df = date_df[date_df['avg_turnover_63d'] > quantile_10]

        # 按过去63日平均总市值从高到低排序并分为十组
        filtered_df = filtered_df.sort_values('avg_market_cap_63d', ascending=False)
        filtered_df['size_group'] = pd.qcut(filtered_df['avg_market_cap_63d'], q=10, labels=False) + 1

        # 计算小市值组和大市值组的平均对数收益率
        small_cap_group = filtered_df[filtered_df['size_group'] == 1]
        large_cap_group = filtered_df[filtered_df['size_group'] == 10]

        # 计算市值因子收益率 (小市值平均收益 - 大市值平均收益)
        small_cap_return = small_cap_group['log_return'].mean()
        large_cap_return = large_cap_group['log_return'].mean()
        size_factor_return = small_cap_return - large_cap_return

        return pd.DataFrame({
            'date': [date_df['date'].iloc[0]],
            'mv_factor_log_return': [size_factor_return],
            'num_stocks': [len(filtered_df)]
        })

    df = df.dropna()
    df_mv_factor_returns = df.groupby('date').apply(calculate_daily_factor_return).reset_index(drop=True)

    return df_mv_factor_returns


def back_test(df_mv_factor_returns, factor_log_return_name="mv_factor_log_return"):
    df_mv_factor_returns['mv_factor_return_cum'] = np.exp(df_mv_factor_returns[factor_log_return_name].cumsum()) - 1
    df_mv_factor_returns["datetime"] = df_mv_factor_returns["date"]
    show_pic(df_mv_factor_returns, ["mv_factor_return_cum"], title="基于趋势和拐点的市值因子择时模型")

    regression_annual_return = cal_regression_annual_return(df_mv_factor_returns[factor_log_return_name])
    longest_new_high_days = cal_longest_new_high_days(df_mv_factor_returns[factor_log_return_name])

    df_mv_factor_returns['mv_factor_return'] = np.exp(df_mv_factor_returns[factor_log_return_name]) - 1
    df_summary = summary_simple(df_mv_factor_returns[['mv_factor_return']])
    df_summary = df_summary.reset_index()
    new_data = pd.DataFrame([['回归年化收益', regression_annual_return],
                             ['最长新高天数', longest_new_high_days]], columns=df_summary.columns)
    df_summary = pd.concat([df_summary, new_data], ignore_index=True)
    df_summary = df_summary.set_index("index")
    print(df_summary)
    return df_summary


def judge_ratio(x, threshold):
    if x >= threshold:
        return 1
    elif x <= 1 - threshold:
        return -1
    else:
        return 0


def cal_signal(df_macroscopic, cols_economic, golden_ratio=True, threshold=0.55):
    df_signal = pd.DataFrame()
    df_signal.index = df_macroscopic["date"]
    for col_name in cols_economic:
        df_ma_ratio = gen_golden_death_ratio(df_macroscopic, col_name)
        col_name = col_name + "sig"
        if golden_ratio:
            ratio_col_name = "golden_ratio"
        else:
            ratio_col_name = "death_ratio"
        ratio = df_ma_ratio[ratio_col_name].apply(lambda x: judge_ratio(x, threshold))
        ratio.index = df_macroscopic["date"]
        df_signal[col_name] = ratio

    df_signal["signal"] = df_signal.sum(axis=1)
    df_signal["signal"] = df_signal["signal"].replace(0, np.nan).ffill()
    df_signal["signal"] = df_signal["signal"].apply(lambda x: 1 if x >= 1 else 0)

    df_signal = df_signal.reset_index()
    df_signal["date"] = pd.to_datetime(df_signal["date"])
    df_mv_factor_returns["date"] = pd.to_datetime(df_mv_factor_returns["date"])
    df_res = pd.merge(df_mv_factor_returns, df_signal, how='inner', on=["date"])
    return df_res


if __name__ == '__main__':
    df_ms = read_data()
    df_mv_factor_returns = cal_mv_factor_return(df_ms)  # 理解是每天的对数收益率

    # 市值因子收益率，base_line，回测效果
    df_summary = back_test(df_mv_factor_returns, factor_log_return_name="mv_factor_log_return")

    # 宏观因子择时
    ## 预处理--计算宏观择时因子

    df_macroscopic_origin = read_index_data()

    df_macroscopic, cols_economic, cols_liq = preprocess_csv(df_macroscopic_origin)
    df_macroscopic = df_macroscopic.loc["2013-01-01":, :]
    df_macroscopic = df_macroscopic.reset_index()

    df_res = cal_signal(df_macroscopic, cols_economic, golden_ratio=False, threshold=0.65)
    df_res["mv_factor_log_return"] = df_res["mv_factor_log_return"] * df_res["signal"]
    df_summary = back_test(df_res, factor_log_return_name="mv_factor_log_return")

    df_res = cal_signal(df_macroscopic, cols_liq, golden_ratio=False, threshold=0.65)
    df_res["mv_factor_log_return"] = df_res["mv_factor_log_return"] * df_res["signal"]
    df_summary = back_test(df_res, factor_log_return_name="mv_factor_log_return")

    print(1)
