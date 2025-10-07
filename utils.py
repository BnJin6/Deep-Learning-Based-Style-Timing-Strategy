import os, glob
import pandas as pd
from typing import List
import warnings

warnings.filterwarnings(
    "ignore",
    message="The argument 'infer_datetime_format' is deprecated",
    category=UserWarning
)
warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

TARGET_COLS = [
    "date","code","open","close","low","high","vwap","volume",
    "capitalization","market_cap","turnover_rate"
]

def read_data_from_dir(dir_path: str = "./data/ohlc") -> pd.DataFrame:
    pattern = os.path.join(dir_path, "data_1d_9col_*.csv")
    files: List[str] = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files like data_1d_9col_*.csv under {dir_path}")

    dfs = []
    for fp in files:
        # 只取前 11 列；code 保持字符串；跳过坏行；允许不规则分隔
        df = pd.read_csv(
            fp,
            header=0,
            usecols=list(range(11)),           # 防止行末多逗号造成的多列
            dtype={"code": "string"},
            skipinitialspace=True,             # 忽略分隔符后的空格
            on_bad_lines="skip",               # 遇到坏行直接跳过
            engine="python"                    # 对不规则 CSV 更稳
        )

        # 统一列名到下游习惯
        df = df.rename(columns={
            "time": "date",
            "avg": "vwap",
            "turnover_ratio": "turnover_rate",
        })

        # 只保留目标列并按顺序排列（以防万一）
        for col in TARGET_COLS:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[TARGET_COLS]

        # 解析日期 & 数值转换
        df["date"] = pd.to_datetime(df["date"], errors="coerce", infer_datetime_format=True)

        num_cols = ["open","close","low","high","vwap","volume","capitalization","market_cap","turnover_rate"]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        # 基础清洗
        df = df.dropna(subset=["date","code"])
        df = df[df["volume"].fillna(0) > 0]
        df = df[df["market_cap"].fillna(0) > 0]

        dfs.append(df)

    out = pd.concat(dfs, axis=0, ignore_index=True)
    out = out.sort_values(["date","code"], kind="mergesort", ignore_index=True)
    return out