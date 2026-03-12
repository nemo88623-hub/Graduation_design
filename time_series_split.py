import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def add_direction_label(
    df: pd.DataFrame,
    close_col: str = "close",
    up_th: float = 0.002,
    down_th: float = -0.002,
) -> pd.DataFrame:
    """
    构建方向标签：
    - 上涨：next_return > +0.2% -> 1
    - 下跌：next_return < -0.2% -> -1
    - 震荡：其余 -> 0
    """
    out = df.copy()
    out["next_return"] = (out[close_col].shift(-1) - out[close_col]) / out[close_col]
    out["direction_label"] = np.where(
        out["next_return"] > up_th,
        1,
        np.where(out["next_return"] < down_th, -1, 0),
    )

    # 最后一条样本没有 next_return，无法形成监督标签
    out = out.dropna(subset=["direction_label"]).copy()
    out["direction_label"] = out["direction_label"].astype(np.int64)
    return out


def build_samples(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "direction_label",
    L: int = 128,
    H: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    构建模型输入输出：
    - X shape: (样本数, L, 特征数)
    - y shape: (样本数,)
    """
    if L <= 0 or H <= 0:
        raise ValueError("L 和 H 必须为正整数")

    features = df[feature_cols].to_numpy(dtype=np.float32)
    labels = df[label_col].to_numpy(dtype=np.int64)
    n = len(df)

    # 每个样本窗口对应一个预测标签，按时间顺序滑窗生成
    num_samples = n - L - H + 2
    if num_samples <= 0:
        raise ValueError(f"样本不足：n={n}, L={L}, H={H}")

    num_features = len(feature_cols)
    X = np.empty((num_samples, L, num_features), dtype=np.float32)
    y = np.empty((num_samples,), dtype=np.int64)

    for i in range(num_samples):
        X[i] = features[i : i + L]
        y_idx = i + L + H - 2
        y[i] = labels[y_idx]

    return X, y


def split_by_time(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    按时间顺序切分数据（不打乱）：
    前70%训练 + 中间15%验证 + 后15%测试
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")
    if len(X) != len(y):
        raise ValueError("X 和 y 的样本数不一致")

    n = len(X)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description="按时间顺序划分 BTC 时序数据集")
    parser.add_argument(
        "--input_csv",
        type=str,
        default=r"w:\graduation_design\BTCUSDT_4h_3years.csv",
        help="输入CSV路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"w:\graduation_design\dataset_split",
        help="划分后数据保存目录",
    )
    parser.add_argument("--L", type=int, default=128, help="输入窗口长度")
    parser.add_argument("--H", type=int, default=1, help="预测步长")
    args = parser.parse_args()

    feature_cols = ["open", "high", "low", "close", "volume"]
    label_col = "direction_label"

    # 1) 读取并排序，确保严格时序
    df = pd.read_csv(args.input_csv)
    if "open_time" in df.columns:
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
        df = df.sort_values("open_time").reset_index(drop=True)

    # 2) 若没有标签则先构建方向标签
    if label_col not in df.columns:
        df = add_direction_label(df, close_col="close", up_th=0.002, down_th=-0.002)
    else:
        df = df.dropna(subset=[label_col]).copy()
        df[label_col] = df[label_col].astype(np.int64)

    # 3) 生成样本张量
    X, y = build_samples(df, feature_cols=feature_cols, label_col=label_col, L=args.L, H=args.H)

    # 4) 按时间顺序切分
    X_train, y_train, X_val, y_val, X_test, y_test = split_by_time(X, y)

    # 5) 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)

    # 6) 打印信息
    print("数据集划分完成（按时间顺序，不打乱）")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    print(f"保存目录: {output_dir}")


if __name__ == "__main__":
    main()
