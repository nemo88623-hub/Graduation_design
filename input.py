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
    - 上涨: next_return > +0.5% -> 1
    - 下跌: next_return < -0.5% -> -1
    - 震荡: 其余 -> 0
    """
    out = df.copy()

    # 下一根K线收益率：r_{t+1} = (close_{t+1} - close_t) / close_t
    out["next_return"] = (out[close_col].shift(-1) - out[close_col]) / out[close_col]

    # 三分类方向标签
    out["direction_label"] = np.where(
        out["next_return"] > up_th,
        1,
        np.where(out["next_return"] < down_th, -1, 0),
    )

    # 最后一行没有 next_return，无法构建监督标签，删除
    out = out.dropna(subset=["direction_label"]).copy()
    out["direction_label"] = out["direction_label"].astype(np.int8)

    return out


def build_samples(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "direction_label",
    L: int = 128,
    H: int = 1,
):
    """
    构建时序模型输入样本：
    - X shape: (样本数, L, 特征数)
    - y shape: (样本数,)
    """
    if L <= 0 or H <= 0:
        raise ValueError("L 和 H 必须为正整数")

    # 特征与标签转为 numpy，便于高效切片
    features = df[feature_cols].to_numpy(dtype=np.float32)
    labels = df[label_col].to_numpy(dtype=np.int64)

    n = len(df)
    # y_idx = i + (L - 1) + (H - 1) = i + L + H - 2
    # 需满足 y_idx <= n - 1
    num_samples = n - (L + H - 1) + 1
    if num_samples <= 0:
        raise ValueError(
            f"数据长度不足，当前 n={n}，至少需要 >= L+H-1={L+H-1}"
        )

    num_features = len(feature_cols)
    X = np.empty((num_samples, L, num_features), dtype=np.float32)
    y = np.empty((num_samples,), dtype=np.int64)

    for i in range(num_samples):
        X[i] = features[i : i + L]
        y_idx = i + L + H - 2
        y[i] = labels[y_idx]

    return X, y


def main():
    # ===== 参数 =====
    csv_path = r"w:\graduation_design\BTCUSDT_4h_3years.csv"
    L = 128
    H = 1
    feature_cols = ["open", "high", "low", "close", "volume"]
    label_col = "direction_label"

    # ===== 读取并按时间排序 =====
    df = pd.read_csv(csv_path)
    if "open_time" in df.columns:
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
        df = df.sort_values("open_time").reset_index(drop=True)

    # ===== 若没有标签则自动构建 =====
    if label_col not in df.columns:
        df = add_direction_label(
            df,
            close_col="close",
            up_th=0.002,    # +0.2%
            down_th=-0.002  # -0.2%
        )
    else:
        # 若已有标签，确保类型正确
        df = df.dropna(subset=[label_col]).copy()
        df[label_col] = df[label_col].astype(np.int8)

    # ===== 构建样本 =====
    X, y = build_samples(
        df=df,
        feature_cols=feature_cols,
        label_col=label_col,
        L=L,
        H=H,
    )

    # ===== 输出结果 =====
    print("X shape:", X.shape)  # (样本数, 128, 5)
    print("y shape:", y.shape)  # (样本数,)
    print("y 标签分布:", {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})

    # 可选：保存为 .npy，供训练阶段直接加载
  #  np.save(r"w:\graduation_design\X.npy", X)
  #  np.save(r"w:\graduation_design\y.npy", y)
   # print("已保存: w:\\graduation_design\\X.npy, w:\\graduation_design\\y.npy")


if __name__ == "__main__":
    main()