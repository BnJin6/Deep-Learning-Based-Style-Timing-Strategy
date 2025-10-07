from tqdm import tqdm

from quant.util.util import read_data_from_dir, get_factor_group_returns, show_pic, summary_simple
import pandas as pd
import numpy as np

"""
数据读取
"""
def read_data():
    df = read_data_from_dir("./data/ohlc/原始文件")
    df.columns = ['date', 'code', 'open', 'close', 'low', 'high', 'vwap', 'volume', 'capitalization', 'market_cap', 'turnover_rate']
    df.sort_values(by=['date', "code"], ascending=True, inplace=True)
    df = df[df['volume'] > 0]
    df = df[df['market_cap'] > 0]
    df = df.reset_index(drop=True)
    df = df[['date', 'code', 'open', 'close', 'low', 'high', 'vwap', 'volume', 'market_cap', 'turnover_rate']]
    return df

"""
市值因子收益率
"""
def gen_bucket(df):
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

        # small_cap_group = filtered_df[filtered_df['size_group'] == 1]
        # large_cap_group = filtered_df[filtered_df['size_group'] == 10]

        # 按过去63日平均总市值从高到低排序并分为十组
        filtered_df = filtered_df.sort_values('avg_market_cap_63d', ascending=False)
        filtered_df['bucket'] = pd.qcut(filtered_df['avg_market_cap_63d'], q=10, labels=False) + 1
        return filtered_df

    df = df.dropna()
    df_mv_factor_returns = df.groupby('date').apply(calculate_daily_factor_return).reset_index(drop=True)

    return df_mv_factor_returns

"""
拐点因子计算
"""
# 动量之差
def cal_momentum_factor(df, col_name="log_return", T_list=[5, 10, 20, 30, 40, 50, 60], fac_fst_aggr="mean",
                        fac_sec_agg="sum", sto_fst_aggr="mean", sto_sec_agg="mean", last_opt="minus",
                        res_col_pre="momentumn"):
    df = df.sort_values(['date', 'code']).copy()

    # 对因子视角，避免重复计算，先将每日的数据都先处理
    if fac_fst_aggr == "mean":
        daily_group = df.groupby(['date', 'bucket'])[col_name].mean().reset_index()
    elif fac_fst_aggr == "sum":
        daily_group = df.groupby(['date', 'bucket'])[col_name].sum().reset_index()

    small_daily = daily_group[daily_group['bucket'] == 1][['date', col_name]].rename(
        columns={col_name: 'small'})
    large_daily = daily_group[daily_group['bucket'] == 10][['date', col_name]].rename(
        columns={col_name: 'large'})
    factor_merged = pd.merge(small_daily, large_daily, on='date', how='inner')

    # 存储两种视角的结果
    factor_view_results = []
    stock_view_results = []
    for T in T_list:
        # 因子视角
        if fac_sec_agg == "sum":
            factor_merged[f'small_roll_{T}'] = factor_merged['small'].rolling(window=T, min_periods=T).sum()
            factor_merged[f'large_roll_{T}'] = factor_merged['large'].rolling(window=T, min_periods=T).sum()
        elif fac_sec_agg == "mean":
            factor_merged[f'small_roll_{T}'] = factor_merged['small'].rolling(window=T, min_periods=T).mean()
            factor_merged[f'large_roll_{T}'] = factor_merged['large'].rolling(window=T, min_periods=T).mean()

        factor_result = factor_merged[['date']].copy()
        if last_opt == "minus":
            factor_result[f'{res_col_pre}_factor_view_{T}'] = factor_merged[f'small_roll_{T}'] - factor_merged[
                f'large_roll_{T}']
        elif last_opt == "ratio":
            factor_result[f'{res_col_pre}_factor_view_{T}'] = factor_merged[f'small_roll_{T}'] / factor_merged[
                f'large_roll_{T}']

        factor_result = factor_result.set_index("date")
        factor_view_results.append(factor_result)

        # 个股视角
        if sto_fst_aggr == "mean":
            df[f'stock_roll_{T}'] = df.groupby('code')[col_name].rolling(window=T,
                                                                         min_periods=T).mean().reset_index(level=0, drop=True)
        elif sto_fst_aggr == "sum":
            df[f'stock_roll_{T}'] = df.groupby('code')[col_name].rolling(window=T,
                                                                         min_periods=T).sum().reset_index(level=0, drop=True)
        if sto_sec_agg == "mean":
            stock_group = df.groupby(['date', 'bucket'])[f'stock_roll_{T}'].mean().reset_index()
        elif sto_sec_agg == "sum":
            stock_group = df.groupby(['date', 'bucket'])[f'stock_roll_{T}'].sum().reset_index()

        small_stock = stock_group[stock_group['bucket'] == 1][['date', f'stock_roll_{T}']].rename(
            columns={f'stock_roll_{T}': 'small_mean'})
        large_stock = stock_group[stock_group['bucket'] == 10][['date', f'stock_roll_{T}']].rename(
            columns={f'stock_roll_{T}': 'large_mean'})

        stock_merged = pd.merge(small_stock, large_stock, on='date', how='inner')
        stock_result = stock_merged[['date']].copy()

        if last_opt == "minus":
            stock_result[f'{res_col_pre}_stock_view_{T}'] = stock_merged['small_mean'] - stock_merged['large_mean']
        elif last_opt == "ratio":
            stock_result[f'{res_col_pre}_stock_view_{T}'] = stock_merged['small_mean'] / stock_merged['large_mean']

        stock_result = stock_result.set_index("date")
        stock_view_results.append(stock_result)
    stock_view_final = pd.concat(stock_view_results, axis=1)
    factor_view_final = pd.concat(factor_view_results, axis=1)

    return factor_view_final, stock_view_final


# 成交额之比
def cal_money_factor(df, T_list=[5, 10, 20, 30, 40, 50, 60]):
    df = df.sort_values(['date', 'code']).copy()
    df["money"] = df['vwap'] * df["volume"]
    factor_view_final, stock_view_final = cal_momentum_factor(df, col_name="money", T_list=T_list, fac_fst_aggr="sum",
                                                              fac_sec_agg="sum", sto_fst_aggr="sum", sto_sec_agg="sum",
                                                              last_opt="ratio", res_col_pre="money")
    return factor_view_final, stock_view_final


# 换手率之比
def cal_tr_factor(df, T_list=[5, 10, 20, 30, 40, 50, 60]):
    df = df.sort_values(['date', 'code']).copy()
    factor_view_final, stock_view_final = cal_momentum_factor(df, col_name="turnover_rate", T_list=T_list,
                                                              fac_fst_aggr="mean",
                                                              fac_sec_agg="mean", sto_fst_aggr="mean",
                                                              sto_sec_agg="mean",
                                                              last_opt="ratio", res_col_pre="tr")
    return factor_view_final, stock_view_final


# 真实波幅之比
def cal_true_range_ratio(df, T_list=[5, 10, 20, 30, 40, 50, 60]):
    df = df.sort_values(['date', 'code']).copy()
    """
    计算单日真实波幅 TR：
    TR_t = max(high_t - low_t, |high_t - close_{t-1}|, |close_{t-1} - low_t|) / close_{t-1}
    """
    grouped = df.groupby('code')
    # 计算前一日收盘价
    df['close_yesterday'] = grouped['close'].shift(1)
    # 计算三个波动分量
    high_low = df['high'] - df['low']
    high_close_yesterday = np.abs(df['high'] - df['close_yesterday'])
    close_yesterday_low  = np.abs(df['close_yesterday'] - df['low'])

    df['true_range_ratio'] = np.max([high_low, high_close_yesterday, close_yesterday_low], axis=0) / df['close_yesterday']

    factor_view_final, stock_view_final = cal_momentum_factor(df, col_name="true_range_ratio", T_list=T_list,
                                                              fac_fst_aggr="mean",
                                                              fac_sec_agg="sum", sto_fst_aggr="mean",
                                                              sto_sec_agg="mean",
                                                              last_opt="ratio", res_col_pre="trr")
    return factor_view_final, stock_view_final


def cal_adr_diff(df, T_list=[5, 10, 20, 30, 40, 50, 60]):
    """
    计算涨跌比之差，包含因子视角和个股视角
    """
    df = df.sort_values(['date', 'code']).copy()

    df['adr'] = df['log_return'].apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    daily_group = df.groupby(['date', 'bucket'])['adr'].mean().reset_index()

    small_daily = daily_group[daily_group['bucket'] == 1][['date', 'adr']].rename(columns={'adr': 'small'})
    large_daily = daily_group[daily_group['bucket'] == 10][['date', 'adr']].rename(columns={'adr': 'large'})
    factor_merged = pd.merge(small_daily, large_daily, on='date', how='inner')

    factor_view_results = []
    stock_view_results = []
    # 遍历每个T值
    for T in T_list:
        # 因子视角
        factor_merged[f'small_roll_{T}'] = factor_merged['small'].rolling(window=T, min_periods=T).mean()
        factor_merged[f'large_roll_{T}'] = factor_merged['large'].rolling(window=T, min_periods=T).mean()
        factor_result = factor_merged[['date']].copy()
        factor_result[f'adr_factor_view_{T}'] = factor_merged[f'small_roll_{T}'] - factor_merged[f'large_roll_{T}']
        factor_result = factor_result.set_index("date")
        factor_view_results.append(factor_result)

        # 个股视角
        df[f'stock_roll_{T}'] = df.groupby('code')['log_return'].rolling(window=T,
                                                                         min_periods=T).sum().reset_index(
            level=0, drop=True)

        df[f'adr_{T}'] = df[f'stock_roll_{T}'].apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))

        stock_group = df.groupby(['date', 'bucket'])[f'adr_{T}'].mean().reset_index()

        small_stock = stock_group[stock_group['bucket'] == 1][['date', f'adr_{T}']].rename(
            columns={f'adr_{T}': 'small_mean'})
        large_stock = stock_group[stock_group['bucket'] == 10][['date', f'adr_{T}']].rename(
            columns={f'adr_{T}': 'large_mean'})
        stock_merged = pd.merge(small_stock, large_stock, on='date', how='inner')
        stock_result = stock_merged[['date']].copy()
        stock_result[f'adr_stock_view_{T}'] = stock_merged['small_mean'] - stock_merged['large_mean']
        stock_result = stock_result.set_index("date")
        stock_view_results.append(stock_result)

    stock_view_final = pd.concat(stock_view_results, axis=1)
    factor_view_final = pd.concat(factor_view_results, axis=1)

    return factor_view_final, stock_view_final


# 刻画走势趋同程度
# 计算配对相关性
def _cal_cor_mean(cor_matrix):
    mask = np.triu(np.ones(cor_matrix.shape), k=1).astype(bool)
    mean_cor = cor_matrix[mask].mean()
    return mean_cor

# 计算第一主成分贡献率
def _cal_pca_contrib(cor_matrix):
    eig_vals, _ = np.linalg.eig(cor_matrix)

    eig_vals = np.real(eig_vals)
    total = eig_vals.sum()
    if total == 0:
        return np.nan
    max_contrib = np.max(eig_vals) / total
    return max_contrib

def _cal_risk_hedge_ratio(df_log_return):
    # 等权组合波动率：个股 T 日收益率均值的标准差
    ret_mean = df_log_return.mean()
    ret_mean_std = ret_mean.std()

    # 全体个股波动率之和：计算个股 T 日对数收益率的标准差（波动率）的和
    ret_std = df_log_return.std()
    ret_std_sum = ret_std.sum(skipna=True)

    hedge_ratio = ret_mean_std / ret_std_sum if ret_std_sum != 0 else np.nan
    return hedge_ratio

def cal_trends(df, T_list=[10, 20, 30, 40, 50, 60]):
    """
    计算走势趋同程度
    :param df: 输入DataFrame，包含date, code, bucket, log_return列
    :param T_list: T的取值列表
    """
    # 确保数据按股票和日期排序
    df = df.sort_values(['date', 'code']).copy()
    all_date = df["date"].drop_duplicates().reset_index()
    df_all_data = df.pivot_table(index='date', columns='code', values='log_return')

    trends = []

    for T in T_list:
        pairwise_correlation = []
        pca_contrib = []
        risk_hedge = []

        for date, daily_data in tqdm(df.groupby('date')):
            small_code = daily_data[daily_data['bucket'] == 1]["code"]
            large_code = daily_data[daily_data['bucket'] == 10]["code"]

            end_index = all_date[all_date["date"] == date].index.values[0]
            beg_index = end_index - T + 1
            if beg_index < 0:
                pairwise_correlation.append(np.nan)
                pca_contrib.append(np.nan)
                risk_hedge.append(np.nan)
                continue
            beg_date = all_date.loc[beg_index]["date"]

            # 收益率序列
            df_ms_small = df_all_data.loc[beg_date:date, small_code]
            df_ms_small = df_ms_small.replace(np.nan, 0) # 其实不太严谨，但是也没办法。
            # df_ms_small = df_ms_small.dropna(axis=1, how='any')  # T* 股票数量

            # 需要删除全是0的列，否则计算特征值时会报错
            mask = (df_ms_small != 0).any(axis=0)
            df_ms_small = df_ms_small[df_ms_small.columns[mask]]

            df_ms_large = df_all_data.loc[beg_date:date, large_code]
            df_ms_large = df_ms_large.replace(np.nan, 0) # 其实不太严谨，但是也没办法。
            # df_ms_large = df_ms_large.dropna(axis=1, how='any')

            mask = (df_ms_large != 0).any(axis=0)
            df_ms_large = df_ms_large[df_ms_large.columns[mask]]

            # 相关系数矩阵
            cor_matrix_small = np.corrcoef(df_ms_small.T)  # 必须要求行代表股票，列代表date
            cor_matrix_large = np.corrcoef(df_ms_large.T)  # 必须要求行代表股票，列代表date

            # 计算大小市值配对相关性
            mean_cor_small = _cal_cor_mean(cor_matrix_small)
            mean_cor_large = _cal_cor_mean(cor_matrix_large)


            pairwise_correlation.append(mean_cor_small - mean_cor_large)

            # 计算大小市值主成分贡献
            pca_contrib_small = _cal_pca_contrib(cor_matrix_small)
            pca_contrib_large = _cal_pca_contrib(cor_matrix_large)

            pca_contrib.append(pca_contrib_small - pca_contrib_large)

            # 计算大小市值风险对冲系数
            risk_hedge_small = _cal_risk_hedge_ratio(df_ms_small)
            risk_hedge_large = _cal_risk_hedge_ratio(df_ms_large)

            risk_hedge.append(risk_hedge_small - risk_hedge_large)

        trend_T = all_date[['date']].copy()
        trend_T[f"pairwise_correlation_{T}"] = pairwise_correlation
        trend_T[f"pca_contrib_{T}"] = pca_contrib
        trend_T[f"risk_hedge_{T}"] = risk_hedge
        trend_T = trend_T.set_index("date")
        trends.append(trend_T)
    trends_final = pd.concat(trends, axis=1)
    return trends_final


if __name__ == '__main__':
    df_ms = read_data()
    df_code_bucket = gen_bucket(df_ms)  # 理解是每天的对数收益率

    # 动量之差
    # 14
    momentum_factor_view_final, momentum_stock_view_final = cal_momentum_factor(df_code_bucket)
    #
    # # 成交额之比
    # # 14
    money_factor_view_final, money_stock_view_final = cal_money_factor(df_code_bucket)
    #
    # # 换手率之比
    # # 14
    tr_factor_view_final, tr_stock_view_final = cal_tr_factor(df_code_bucket)
    #
    #
    # # 真实波幅之比
    # # 14
    trr_factor_view_final, trr_stock_view_final = cal_true_range_ratio(df_code_bucket)

    # 涨跌比之差
    # 14
    adr_factor_view_df, adr_stock_view_df = cal_adr_diff(df_code_bucket)

    # 刻画走势趋同程度
    all_trends = cal_trends(df_code_bucket)

    all_factor = [momentum_factor_view_final, momentum_stock_view_final, money_factor_view_final, money_stock_view_final,
                  tr_factor_view_final, tr_stock_view_final, trr_factor_view_final, trr_stock_view_final, adr_factor_view_df, 
                  adr_stock_view_df, all_trends]
    
    all_factor_df = pd.concat(all_factor, axis=1)
    all_factor_df.to_csv("拐点模型因子.csv")
    print(1)
