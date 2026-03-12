import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_and_prepare_dataframe(csv_path: str) -> pd.DataFrame:
    """
    读取并预处理带标签数据：
    1) 按 open_time 升序
    2) 仅丢弃关键列中的 NaN，尽量保留有效样本
    3) 统一标签类型
    """
    df = pd.read_csv(csv_path)

    required_cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "direction_label",
        "trend_label",
        "vol_label",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}")

    # 时序任务必须保证严格时间顺序
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
    df = df.sort_values("open_time").reset_index(drop=True)

    # 仅对特征+标签列去 NaN，避免无关列影响
    key_cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "direction_label",
        "trend_label",
        "vol_label",
    ]
    df = df.dropna(subset=key_cols).copy()

    # 标签转整数，便于后续建模
    df["direction_label"] = df["direction_label"].astype(np.int8)
    df["trend_label"] = df["trend_label"].astype(np.int8)
    df["vol_label"] = df["vol_label"].astype(np.int8)

    return df


def build_multitask_samples(
    df: pd.DataFrame,
    feature_cols: list[str],
    L: int = 128,
    H: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    构建多任务滑动窗口样本。

    对齐规则：
    - 输入窗口为 [t-L+1, ..., t]
    - 标签取同一时刻 t 的：
      direction_label, trend_label, vol_label

    说明：
    - 当前实验使用 H=1。
    - 为兼容参数形式，内部将标签索引写成：
      label_idx = window_end_idx + (H - 1)
      当 H=1 时，标签正好对齐窗口末端 t。
    """
    if L <= 0 or H <= 0:
        raise ValueError("L 和 H 必须为正整数")

    features = df[feature_cols].to_numpy(dtype=np.float32)
    y_dir_all = df["direction_label"].to_numpy(dtype=np.int8)
    y_trend_all = df["trend_label"].to_numpy(dtype=np.int8)
    y_vol_all = df["vol_label"].to_numpy(dtype=np.int8)

    n = len(df)
    # 需要满足 label_idx <= n-1
    # label_idx = i + (L-1) + (H-1)
    # => i <= n - L - H + 1
    num_samples = n - L - H + 2
    if num_samples <= 0:
        raise ValueError(f"数据长度不足，当前 n={n}，需要至少 >= L+H-1={L+H-1}")

    num_features = len(feature_cols)
    X = np.empty((num_samples, L, num_features), dtype=np.float32)
    y_direction = np.empty((num_samples,), dtype=np.int8)
    y_trend = np.empty((num_samples,), dtype=np.int8)
    y_vol = np.empty((num_samples,), dtype=np.int8)

    for i in range(num_samples):
        X[i] = features[i : i + L]
        label_idx = i + L + H - 2
        y_direction[i] = y_dir_all[label_idx]
        y_trend[i] = y_trend_all[label_idx]
        y_vol[i] = y_vol_all[label_idx]

    return X, y_direction, y_trend, y_vol


def split_by_time(
    X: np.ndarray,
    y_dir: np.ndarray,
    y_trend: np.ndarray,
    y_vol: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
):
    """
    按时间顺序切分：前70% train，中间15% val，后15% test。
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")

    n = len(X)
    if not (len(y_dir) == len(y_trend) == len(y_vol) == n):
        raise ValueError("X 与各任务标签样本数不一致")

    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    split = {
        "train": (
            X[:train_end],
            y_dir[:train_end],
            y_trend[:train_end],
            y_vol[:train_end],
        ),
        "val": (
            X[train_end:val_end],
            y_dir[train_end:val_end],
            y_trend[train_end:val_end],
            y_vol[train_end:val_end],
        ),
        "test": (
            X[val_end:],
            y_dir[val_end:],
            y_trend[val_end:],
            y_vol[val_end:],
        ),
    }
    return split


def print_distribution(name: str, arr: np.ndarray) -> None:
    """
    打印标签分布（计数 + 占比）。
    """
    values, counts = np.unique(arr, return_counts=True)
    total = counts.sum()
    print(f"  {name} 分布：")
    for v, c in zip(values, counts):
        ratio = c / total * 100
        print(f"    {int(v)}: {int(c)} ({ratio:.2f}%)")


def save_split(split_data: dict, output_dir: Path) -> None:
    """
    保存各 split 的多任务数组。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_dir_train, y_trend_train, y_vol_train = split_data["train"]
    X_val, y_dir_val, y_trend_val, y_vol_val = split_data["val"]
    X_test, y_dir_test, y_trend_test, y_vol_test = split_data["test"]

    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_dir_train.npy", y_dir_train)
    np.save(output_dir / "y_trend_train.npy", y_trend_train)
    np.save(output_dir / "y_vol_train.npy", y_vol_train)

    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_dir_val.npy", y_dir_val)
    np.save(output_dir / "y_trend_val.npy", y_trend_val)
    np.save(output_dir / "y_vol_val.npy", y_vol_val)

    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_dir_test.npy", y_dir_test)
    np.save(output_dir / "y_trend_test.npy", y_trend_test)
    np.save(output_dir / "y_vol_test.npy", y_vol_test)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建多任务时序数据集（direction/trend/vol）")
    parser.add_argument(
        "--input_csv",
        type=str,
        default=r"w:\graduation_design\BTCUSDT_4h_3years_labeled.csv",
        help="输入带标签 CSV 路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"w:\graduation_design\dataset_multitask",
        help="输出目录",
    )
    parser.add_argument("--L", type=int, default=128, help="窗口长度")
    parser.add_argument("--H", type=int, default=1, help="预测步长")
    args = parser.parse_args()

    feature_cols = ["open", "high", "low", "close", "volume"]

    # 1) 读取并预处理
    df = load_and_prepare_dataframe(args.input_csv)

    # 2) 构建多任务窗口样本
    X, y_direction, y_trend, y_vol = build_multitask_samples(
        df=df,
        feature_cols=feature_cols,
        L=args.L,
        H=args.H,
    )

    # 3) 一致性检查
    if not (len(X) == len(y_direction) == len(y_trend) == len(y_vol)):
        raise RuntimeError("样本构建后 X 与标签长度不一致，请检查对齐逻辑")

    print("整体数据形状：")
    print(f"  X: {X.shape}")
    print(f"  y_direction: {y_direction.shape}")
    print(f"  y_trend: {y_trend.shape}")
    print(f"  y_vol: {y_vol.shape}")

    # 4) 时间顺序切分
    split_data = split_by_time(X, y_direction, y_trend, y_vol, 0.70, 0.15, 0.15)

    # 5) 打印每个 split 的标签分布
    for split_name in ["train", "val", "test"]:
        X_s, y_d_s, y_t_s, y_v_s = split_data[split_name]
        print(f"\n[{split_name}] 样本数: {len(X_s)}")
        print_distribution("direction", y_d_s)
        print_distribution("trend", y_t_s)
        print_distribution("vol", y_v_s)

    # 6) 保存 npy
    output_dir = Path(args.output_dir)
    save_split(split_data, output_dir)
    print(f"\n已保存到: {output_dir}")


if __name__ == "__main__":
    main()
