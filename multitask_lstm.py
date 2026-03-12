import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

L1 = 0.5
L2 = 0.01
L3 = 0.01

class MultiTaskDataset(Dataset):
    """
    多任务时序数据集：
    - X: (N, 128, 5)
    - y_dir: {-1, 0, 1}，训练时映射到 {0, 1, 2}
    - y_trend: {0, 1}
    - y_vol: {0, 1}
    """

    def __init__(self, x_path: str, y_dir_path: str, y_trend_path: str, y_vol_path: str):
        self.X = np.load(x_path).astype(np.float32)
        y_dir_raw = np.load(y_dir_path).astype(np.int64)
        self.y_trend = np.load(y_trend_path).astype(np.int64)
        self.y_vol = np.load(y_vol_path).astype(np.int64)

        # 方向标签映射：-1/0/1 -> 0/1/2，满足 CrossEntropyLoss 的类别索引要求
        self.y_dir = y_dir_raw + 1

        n = len(self.X)
        if not (len(self.y_dir) == len(self.y_trend) == len(self.y_vol) == n):
            raise ValueError("X 与三个任务标签的样本数不一致")
        if self.X.ndim != 3:
            raise ValueError(f"X 维度错误，期望 3 维，实际 {self.X.ndim} 维")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.tensor(self.y_dir[idx], dtype=torch.long),
            torch.tensor(self.y_trend[idx], dtype=torch.long),
            torch.tensor(self.y_vol[idx], dtype=torch.long),
        )


def standardize_by_train(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    使用 StandardScaler 做特征标准化：
    - 仅在训练集拟合，避免验证/测试信息泄漏
    - 对 train/val/test 分别做 transform
    """
    scaler = StandardScaler()

    train_shape = X_train.shape
    val_shape = X_val.shape
    test_shape = X_test.shape

    X_train_2d = X_train.reshape(-1, train_shape[-1])
    X_val_2d = X_val.reshape(-1, val_shape[-1])
    X_test_2d = X_test.reshape(-1, test_shape[-1])

    scaler.fit(X_train_2d)
    X_train_scaled = scaler.transform(X_train_2d).reshape(train_shape).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_2d).reshape(val_shape).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_2d).reshape(test_shape).astype(np.float32)
    return X_train_scaled, X_val_scaled, X_test_scaled


class MultiTaskLSTM(nn.Module):
    """
    共享 LSTM Backbone + 3 个任务头：
    - Direction Head: 3分类
    - Trend Head: 2分类
    - Vol Head: 2分类
    """


    def __init__(self, input_size: int = 5, hidden_size: int = 64):
        super().__init__()
        self.backbone = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dir_head = nn.Linear(hidden_size, 3)
        self.trend_head = nn.Linear(hidden_size, 2)
        self.vol_head = nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor):
        out, _ = self.backbone(x)
        h = out[:, -1, :]  # 共享时序表征：最后时间步 hidden state
        dir_logits = self.dir_head(h)
        trend_logits = self.trend_head(h)
        vol_logits = self.vol_head(h)
        return dir_logits, trend_logits, vol_logits


def get_device() -> torch.device:
    print("========== GPU 检查 ==========")
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"检测到 {gpu_count} 个可用 GPU：")
        for i in range(gpu_count):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
        device = torch.device("cuda")
        print(f"将使用 GPU 训练：{torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("未检测到可用 GPU，将使用 CPU 训练。")
    print("=============================\n")
    return device


def compute_multitask_loss(
    dir_logits: torch.Tensor,
    trend_logits: torch.Tensor,
    vol_logits: torch.Tensor,
    y_dir: torch.Tensor,
    y_trend: torch.Tensor,
    y_vol: torch.Tensor,
    ce_loss: nn.Module,
):
    """
    多任务损失：
    L = L1 * L_dir + L2 * L_trend + L3 * L_vol
    """
    loss_dir = ce_loss(dir_logits, y_dir)
    loss_trend = ce_loss(trend_logits, y_trend)
    loss_vol = ce_loss(vol_logits, y_vol)
    total_loss = L1 * loss_dir + L2 * loss_trend + L3 * loss_vol
    return total_loss, loss_dir, loss_trend, loss_vol


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ce_loss: nn.Module,
    device: torch.device,
):
    model.train()
    running_total = 0.0

    for x, y_dir, y_trend, y_vol in loader:
        x = x.to(device)
        y_dir = y_dir.to(device)
        y_trend = y_trend.to(device)
        y_vol = y_vol.to(device)

        dir_logits, trend_logits, vol_logits = model(x)
        total_loss, _, _, _ = compute_multitask_loss(
            dir_logits, trend_logits, vol_logits, y_dir, y_trend, y_vol, ce_loss
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        running_total += total_loss.item() * x.size(0)

    return running_total / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    ce_loss: nn.Module,
    device: torch.device,
):
    model.eval()

    running_total = 0.0
    dir_true_list, dir_pred_list = [], []
    trend_true_list, trend_pred_list = [], []
    vol_true_list, vol_pred_list = [], []

    for x, y_dir, y_trend, y_vol in loader:
        x = x.to(device)
        y_dir = y_dir.to(device)
        y_trend = y_trend.to(device)
        y_vol = y_vol.to(device)

        dir_logits, trend_logits, vol_logits = model(x)
        total_loss, _, _, _ = compute_multitask_loss(
            dir_logits, trend_logits, vol_logits, y_dir, y_trend, y_vol, ce_loss
        )
        running_total += total_loss.item() * x.size(0)

        dir_pred = torch.argmax(dir_logits, dim=1)
        trend_pred = torch.argmax(trend_logits, dim=1)
        vol_pred = torch.argmax(vol_logits, dim=1)

        dir_true_list.append(y_dir.cpu().numpy())
        dir_pred_list.append(dir_pred.cpu().numpy())
        trend_true_list.append(y_trend.cpu().numpy())
        trend_pred_list.append(trend_pred.cpu().numpy())
        vol_true_list.append(y_vol.cpu().numpy())
        vol_pred_list.append(vol_pred.cpu().numpy())

    dir_true = np.concatenate(dir_true_list)
    dir_pred = np.concatenate(dir_pred_list)
    trend_true = np.concatenate(trend_true_list)
    trend_pred = np.concatenate(trend_pred_list)
    vol_true = np.concatenate(vol_true_list)
    vol_pred = np.concatenate(vol_pred_list)

    # direction 在训练内部使用 0/1/2，评估时映射回 -1/0/1 更符合金融语义
    dir_true_raw = dir_true - 1
    dir_pred_raw = dir_pred - 1

    metrics = {
        "total_loss": running_total / len(loader.dataset),
        "dir_acc": accuracy_score(dir_true_raw, dir_pred_raw),
        "dir_f1": f1_score(dir_true_raw, dir_pred_raw, average="macro"),
        "dir_cm": confusion_matrix(dir_true_raw, dir_pred_raw, labels=[-1, 0, 1]),
        "trend_acc": accuracy_score(trend_true, trend_pred),
        "trend_f1": f1_score(trend_true, trend_pred, average="macro"),
        "vol_acc": accuracy_score(vol_true, vol_pred),
        "vol_f1": f1_score(vol_true, vol_pred, average="macro"),
    }
    return metrics


def plot_losses(train_losses: list[float], val_losses: list[float], save_path: str):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="train total loss")
    plt.plot(val_losses, label="val total loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Multitask LSTM Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss 曲线已保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="多任务 LSTM：Direction + Trend + Vol")
    parser.add_argument("--data_dir", type=str, default=r"w:\graduation_design\dataset_multitask", help="多任务数据目录")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"w:\graduation_design\outputs_multitask_lstm",
        help="输出目录",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--hidden_size", type=int, default=64, help="LSTM hidden size")
    parser.add_argument("--cm_print_every", type=int, default=5, help="每隔多少个 epoch 打印一次 val direction 混淆矩阵")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()

    # 先读取原始数组
    X_train = np.load(data_dir / "X_train.npy").astype(np.float32)
    y_dir_train = np.load(data_dir / "y_dir_train.npy").astype(np.int64)
    y_trend_train = np.load(data_dir / "y_trend_train.npy").astype(np.int64)
    y_vol_train = np.load(data_dir / "y_vol_train.npy").astype(np.int64)

    X_val = np.load(data_dir / "X_val.npy").astype(np.float32)
    y_dir_val = np.load(data_dir / "y_dir_val.npy").astype(np.int64)
    y_trend_val = np.load(data_dir / "y_trend_val.npy").astype(np.int64)
    y_vol_val = np.load(data_dir / "y_vol_val.npy").astype(np.int64)

    X_test = np.load(data_dir / "X_test.npy").astype(np.float32)
    y_dir_test = np.load(data_dir / "y_dir_test.npy").astype(np.int64)
    y_trend_test = np.load(data_dir / "y_trend_test.npy").astype(np.int64)
    y_vol_test = np.load(data_dir / "y_vol_test.npy").astype(np.int64)

    # 仅用训练集拟合标准化器，再分别变换 val/test
    X_train, X_val, X_test = standardize_by_train(X_train, X_val, X_test)

    # 写入临时标准化数组供 Dataset 复用
    tmp_dir = output_dir / "_tmp_scaled"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    np.save(tmp_dir / "X_train_scaled.npy", X_train)
    np.save(tmp_dir / "X_val_scaled.npy", X_val)
    np.save(tmp_dir / "X_test_scaled.npy", X_test)
    np.save(tmp_dir / "y_dir_train.npy", y_dir_train)
    np.save(tmp_dir / "y_trend_train.npy", y_trend_train)
    np.save(tmp_dir / "y_vol_train.npy", y_vol_train)
    np.save(tmp_dir / "y_dir_val.npy", y_dir_val)
    np.save(tmp_dir / "y_trend_val.npy", y_trend_val)
    np.save(tmp_dir / "y_vol_val.npy", y_vol_val)
    np.save(tmp_dir / "y_dir_test.npy", y_dir_test)
    np.save(tmp_dir / "y_trend_test.npy", y_trend_test)
    np.save(tmp_dir / "y_vol_test.npy", y_vol_test)

    train_dataset = MultiTaskDataset(
        str(tmp_dir / "X_train_scaled.npy"),
        str(tmp_dir / "y_dir_train.npy"),
        str(tmp_dir / "y_trend_train.npy"),
        str(tmp_dir / "y_vol_train.npy"),
    )
    val_dataset = MultiTaskDataset(
        str(tmp_dir / "X_val_scaled.npy"),
        str(tmp_dir / "y_dir_val.npy"),
        str(tmp_dir / "y_trend_val.npy"),
        str(tmp_dir / "y_vol_val.npy"),
    )
    test_dataset = MultiTaskDataset(
        str(tmp_dir / "X_test_scaled.npy"),
        str(tmp_dir / "y_dir_test.npy"),
        str(tmp_dir / "y_trend_test.npy"),
        str(tmp_dir / "y_vol_test.npy"),
    )

    # 不打乱时间顺序，保持时序一致
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = MultiTaskLSTM(input_size=5, hidden_size=args.hidden_size).to(device)
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_dir_f1 = -1.0
    best_ckpt_path = output_dir / "best_multitask_lstm.pt"
    train_losses, val_losses = [], []

    print("开始训练多任务 LSTM...\n")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, ce_loss, device)
        val_metrics = evaluate(model, val_loader, ce_loss, device)

        train_losses.append(train_loss)
        val_losses.append(val_metrics["total_loss"])

        print(f"Epoch [{epoch:02d}/{args.epochs}]")
        print(
            f"  train total loss: {train_loss:.6f} | "
            f"val total loss: {val_metrics['total_loss']:.6f}"
        )
        print(
            f"  Direction - acc: {val_metrics['dir_acc']:.6f}, "
            f"macro-f1: {val_metrics['dir_f1']:.6f}"
        )
        print(
            f"  Trend     - acc: {val_metrics['trend_acc']:.6f}, "
            f"macro-f1: {val_metrics['trend_f1']:.6f}"
        )
        print(
            f"  Vol       - acc: {val_metrics['vol_acc']:.6f}, "
            f"macro-f1: {val_metrics['vol_f1']:.6f}"
        )

        if args.cm_print_every > 0 and (epoch % args.cm_print_every == 0 or epoch == 1 or epoch == args.epochs):
            print("  Val Direction confusion matrix (labels=[-1, 0, 1]):")
            print(val_metrics["dir_cm"])

        # 以 val direction macro-f1 作为 best 模型标准
        if val_metrics["dir_f1"] > best_dir_f1:
            best_dir_f1 = val_metrics["dir_f1"]
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  [Best] 已更新 best checkpoint，val dir macro-f1={best_dir_f1:.6f}")

        print("-" * 70)

    # 保存 loss 曲线
    plot_losses(train_losses, val_losses, str(output_dir / "loss_curve_L1_0.2.png"))

    # 加载最优模型并在测试集评估
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    test_metrics = evaluate(model, test_loader, ce_loss, device)

    print("\n========== Test 最终结果（Best Checkpoint）==========")
    print(
        f"Direction - acc: {test_metrics['dir_acc']:.6f}, "
        f"macro-f1: {test_metrics['dir_f1']:.6f}"
    )
    print(
        f"Trend     - acc: {test_metrics['trend_acc']:.6f}, "
        f"macro-f1: {test_metrics['trend_f1']:.6f}"
    )
    print(
        f"Vol       - acc: {test_metrics['vol_acc']:.6f}, "
        f"macro-f1: {test_metrics['vol_f1']:.6f}"
    )
    print("Direction confusion matrix (labels=[-1, 0, 1]):")
    print(test_metrics["dir_cm"])
    print("=====================================================")

    np.save(output_dir / "test_direction_confusion_matrix.npy", test_metrics["dir_cm"])
    print(f"best checkpoint: {best_ckpt_path}")
    print(f"test confusion matrix 已保存到: {output_dir / 'test_direction_confusion_matrix.npy'}")


if __name__ == "__main__":
    main()
