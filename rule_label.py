import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_direction_label(
    df: pd.DataFrame,
    close_col: str = "close",
    up_th: float = 0.002,
    down_th: float = -0.002,
) -> pd.Series:
    """
    构建三分类方向标签：
    - 上涨: next_return > +0.2% -> 1
    - 下跌: next_return < -0.2% -> -1
    - 震荡: 其余 -> 0
    """
    next_return = (df[close_col].shift(-1) - df[close_col]) / df[close_col]
    direction_label = np.where(next_return > up_th, 1, np.where(next_return < down_th, -1, 0))
    return pd.Series(direction_label, index=df.index, name="direction_label")


def build_trend_label(
    df: pd.DataFrame,
    close_col: str = "close",
    w_trend: int = 24,
    theta_trend: float = 0.02,
) -> pd.Series:
    """
    基于过去 W_trend 根K线累计收益构建趋势/震荡二分类标签。

    R_t = (close_t - close_{t-W}) / close_{t-W}
    - |R_t| >= theta_trend -> trend_label = 1（趋势）
    - 否则                -> trend_label = 0（震荡）
    """
    if w_trend <= 0:
        raise ValueError("w_trend 必须为正整数")

    past_close = df[close_col].shift(w_trend)
    r_t = (df[close_col] - past_close) / past_close
    trend_label = (r_t.abs() >= theta_trend).astype("float")
    trend_label.name = "trend_label"
    return trend_label


def build_vol_label(
    df: pd.DataFrame,
    close_col: str = "close",
    w_vol: int = 24,
    q: float = 0.7,
) -> pd.Series:
    """
    基于滚动波动率构建高/低波动二分类标签。

    1) r_t = (close_t - close_{t-1}) / close_{t-1}
    2) sigma_t = rolling_std(r_t, window=W_vol)
    3) sigma_t >= quantile(sigma_t, q) -> vol_label = 1（高波动）
       否则                            -> vol_label = 0（低波动）
    """
    if w_vol <= 1:
        raise ValueError("w_vol 必须大于 1")
    if not (0.0 < q < 1.0):
        raise ValueError("q 必须在 (0, 1) 区间内")

    r_t = (df[close_col] - df[close_col].shift(1)) / df[close_col].shift(1)
    sigma_t = r_t.rolling(window=w_vol, min_periods=w_vol).std()

    # 分位数阈值仅在非空样本上计算
    sigma_threshold = sigma_t.quantile(q)
    vol_label = (sigma_t >= sigma_threshold).astype("float")
    vol_label.name = "vol_label"
    return vol_label


def print_label_distribution(df: pd.DataFrame, col: str) -> None:
    """
    打印标签分布（计数 + 占比）。
    """
    counts = df[col].value_counts().sort_index()
    ratios = (counts / counts.sum() * 100).round(2)
    print(f"\n{col} 分布：")
    for k in counts.index:
        print(f"  {int(k)}: {int(counts.loc[k])} ({ratios.loc[k]}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="在原始 BTC K 线上构建趋势/波动规则伪标签")
    parser.add_argument(
        "--input_csv",
        type=str,
        default=r"w:\graduation_design\BTCUSDT_4h_3years.csv",
        help="输入原始K线CSV路径",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=r"w:\graduation_design\BTCUSDT_4h_3years_labeled.csv",
        help="输出带标签CSV路径",
    )
    parser.add_argument("--w_trend", type=int, default=24, help="趋势窗口长度")
    parser.add_argument("--theta_trend", type=float, default=0.02, help="趋势阈值")
    parser.add_argument("--w_vol", type=int, default=24, help="波动率滚动窗口长度")
    parser.add_argument("--q", type=float, default=0.7, help="波动率分位数阈值")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    # 确保时间升序，保证时序标签定义正确
    if "open_time" in df.columns:
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
        df = df.sort_values("open_time").reset_index(drop=True)

    required_cols = {"open", "high", "low", "close", "volume"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"缺少必要输入列: {sorted(missing_cols)}")

    # 若原始数据没有 direction_label，则按默认规则构建
    if "direction_label" not in df.columns:
        df["direction_label"] = build_direction_label(df)

    # 构建 trend_label、vol_label（先保留 float，后统一在去 NaN 后转 int）
    df["trend_label"] = build_trend_label(
        df=df,
        close_col="close",
        w_trend=args.w_trend,
        theta_trend=args.theta_trend,
    )
    df["vol_label"] = build_vol_label(
        df=df,
        close_col="close",
        w_vol=args.w_vol,
        q=args.q,
    )

    # 只丢弃标签相关列的 NaN，尽量保留其余有效数据
    df = df.dropna(subset=["direction_label", "trend_label", "vol_label"]).copy()

    # 标签转整数类型，便于后续建模
    df["direction_label"] = df["direction_label"].astype(np.int8)
    df["trend_label"] = df["trend_label"].astype(np.int8)
    df["vol_label"] = df["vol_label"].astype(np.int8)

    print(f"有效样本数: {len(df)}")
    print_label_distribution(df, "direction_label")
    print_label_distribution(df, "trend_label")
    print_label_distribution(df, "vol_label")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n已保存带标签数据: {output_path}")


if __name__ == "__main__":
    main()
