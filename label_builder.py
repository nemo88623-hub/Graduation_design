import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_direction_labels(
    df: pd.DataFrame,
    close_col: str = "close",
    threshold: float = 0.002,
    drop_last_nan: bool = True,
) -> pd.DataFrame:
    """
    基于下一根K线收益率构建方向标签。

    标签定义：
    - 上涨：next_return > +threshold -> 1
    - 下跌：next_return < -threshold -> -1
    - 震荡：其余 -> 0

    参数
    ----
    df : pd.DataFrame
        原始K线数据，至少包含 close_col 列。
    close_col : str
        收盘价列名，默认 "close"。
    threshold : float
        标签阈值，默认 0.002（即 0.2%）。
    drop_last_nan : bool
        是否删除最后一条无 next_return 的样本。

    返回
    ----
    pd.DataFrame
        包含 next_return 与 direction_label 的新数据。
    """
    if close_col not in df.columns:
        raise ValueError(f"找不到收盘价列: {close_col}")

    out = df.copy()

    # 计算下一根K线收益率：r_{t+1} = (close_{t+1} - close_t) / close_t
    out["next_return"] = (out[close_col].shift(-1) - out[close_col]) / out[close_col]

    # 按阈值构建方向标签：上涨=1，震荡=0，下跌=-1
    out["direction_label"] = np.where(
        out["next_return"] > threshold,
        1,
        np.where(out["next_return"] < -threshold, -1, 0),
    )

    # 最后一条样本没有 next_close，收益率为 NaN；可按实验需求删除
    out.loc[out["next_return"].isna(), "direction_label"] = np.nan

    if drop_last_nan:
        out = out.dropna(subset=["direction_label"]).copy()

    out["direction_label"] = out["direction_label"].astype(int)
    return out


def process_csv(
    input_csv: str,
    output_csv: str | None = None,
    time_col: str = "open_time",
    close_col: str = "close",
    threshold: float = 0.002,
    drop_last_nan: bool = True,
) -> pd.DataFrame:
    """
    从CSV读取K线数据，按时间排序后构建标签，并可保存结果。
    """
    df = pd.read_csv(input_csv)

    # 时序任务必须保证时间有序，避免标签错位和未来信息泄漏
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        df = df.sort_values(time_col).reset_index(drop=True)

    labeled_df = build_direction_labels(
        df=df,
        close_col=close_col,
        threshold=threshold,
        drop_last_nan=drop_last_nan,
    )

    if output_csv:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        labeled_df.to_csv(output_path, index=False)

    return labeled_df


def main() -> None:
    parser = argparse.ArgumentParser(description="构建BTC方向预测标签（上涨/震荡/下跌）")
    parser.add_argument("--input_csv", type=str, required=True, help="输入CSV路径")
    parser.add_argument("--output_csv", type=str, default="", help="输出CSV路径（可选）")
    parser.add_argument("--time_col", type=str, default="open_time", help="时间列名")
    parser.add_argument("--close_col", type=str, default="close", help="收盘价列名")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.002,
        help="方向阈值，默认0.002（即0.2%）",
    )
    parser.add_argument(
        "--keep_last_nan",
        action="store_true",
        help="保留最后一条无标签样本（默认会删除）",
    )
    args = parser.parse_args()

    labeled_df = process_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv if args.output_csv else None,
        time_col=args.time_col,
        close_col=args.close_col,
        threshold=args.threshold,
        drop_last_nan=not args.keep_last_nan,
    )

    print("标签构建完成。")
    print(labeled_df[[args.close_col, "next_return", "direction_label"]].head(10))
    print("\n标签分布：")
    print(labeled_df["direction_label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
