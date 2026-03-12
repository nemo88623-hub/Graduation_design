import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class ArrayTimeSeriesDataset(Dataset):
    """
    读取 .npy 时序样本：
    - X: (N, 128, 5)
    - y: (N,), 原始标签为 -1/0/1
    """

    def __init__(self, X: np.ndarray, y_raw: np.ndarray):
        self.X = X.astype(np.float32)
        y_raw = y_raw.astype(np.int64)

        # CrossEntropyLoss 要求类别索引从 0 开始，这里做映射：
        # -1 -> 0, 0 -> 1, 1 -> 2
        self.y = y_raw + 1

        if self.X.ndim != 3:
            raise ValueError(f"X 维度错误，期望 3 维，实际 {self.X.ndim} 维")
        if self.y.ndim != 1:
            raise ValueError(f"y 维度错误，期望 1 维，实际 {self.y.ndim} 维")
        if len(self.X) != len(self.y):
            raise ValueError("X 与 y 的样本数不一致")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)


def standardize_by_train(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    使用 StandardScaler 做特征标准化：
    - 仅在训练集拟合，防止验证/测试信息泄漏
    - 对 train/val/test 分别 transform
    """
    scaler = StandardScaler()

    # 将 (N, L, F) 展平为 (N*L, F)，按特征维做标准化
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


class LSTMBaseline(nn.Module):
    """
    最小可运行 LSTM 三分类基线：
    输入 -> 1层LSTM(hidden=64) -> 取最后时间步 -> 全连接3分类
    """

    def __init__(self, input_size: int = 5, hidden_size: int = 64, num_layers: int = 1, num_classes: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len=128, feature_dim=5)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]  # 取最后一个时间步表示
        logits = self.fc(last_hidden)
        return logits


def get_device() -> torch.device:
    """
    打印可用 GPU 信息，并返回训练设备。
    """
    print("========== GPU 检查 ==========")
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"检测到 {gpu_count} 个可用 GPU：")
        for i in range(gpu_count):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
        device = torch.device("cuda")
        print(f"将使用 GPU 训练：{torch.cuda.get_device_name(device.index or 0)}")
    else:
        print("未检测到可用 GPU，将退回 CPU 训练。")
        device = torch.device("cpu")
    print("=============================\n")
    return device


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
):
    """
    训练或验证一个 epoch。
    optimizer 不为 None 时执行训练；否则执行验证。
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.set_grad_enabled(is_train):
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(y_batch.detach().cpu().numpy())

    epoch_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return epoch_loss, acc, macro_f1, y_true, y_pred


def plot_loss_curve(train_losses: list[float], val_losses: list[float], save_path: str):
    """
    绘制并保存训练/验证损失曲线。
    """
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LSTM Baseline Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss 曲线已保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="最小可运行 LSTM 三分类 baseline")
    parser.add_argument("--data_dir", type=str, default=r"w:\graduation_design\dataset_split", help="npy 数据目录")
    parser.add_argument("--batch_size", type=int, default=64, help="批大小")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--hidden_size", type=int, default=64, help="LSTM hidden size")
    parser.add_argument("--output_dir", type=str, default=r"w:\graduation_design\outputs_lstm", help="输出目录")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) 设备选择（优先 GPU）
    device = get_device()

    # 2) 读取 npy 数据
    X_train = np.load(data_dir / "X_train.npy").astype(np.float32)
    y_train = np.load(data_dir / "y_train.npy").astype(np.int64)
    X_val = np.load(data_dir / "X_val.npy").astype(np.float32)
    y_val = np.load(data_dir / "y_val.npy").astype(np.int64)
    X_test = np.load(data_dir / "X_test.npy").astype(np.float32)
    y_test = np.load(data_dir / "y_test.npy").astype(np.int64)

    # 3) 标准化（仅用训练集拟合）
    X_train, X_val, X_test = standardize_by_train(X_train, X_val, X_test)

    # 4) 构建 Dataset / DataLoader
    train_dataset = ArrayTimeSeriesDataset(X_train, y_train)
    val_dataset = ArrayTimeSeriesDataset(X_val, y_val)
    test_dataset = ArrayTimeSeriesDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 5) 模型、损失、优化器
    model = LSTMBaseline(input_size=5, hidden_size=args.hidden_size, num_layers=1, num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("开始训练 LSTM baseline...\n")
    train_losses = []
    val_losses = []

    # 6) 训练与验证
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _, _, _ = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc, val_f1, _, _ = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch [{epoch:02d}/{args.epochs}] | "
            f"train loss: {train_loss:.6f} | "
            f"val loss: {val_loss:.6f} | "
            f"val accuracy: {val_acc:.6f} | "
            f"val macro-f1: {val_f1:.6f}"
        )

    # 7) 绘制 loss 曲线
    plot_loss_curve(train_losses, val_losses, str(output_dir / "loss_curve.png"))

    # 8) 在测试集评估最终结果
    test_loss, test_acc, test_f1, y_true_idx, y_pred_idx = run_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
    )

    # 将类别索引映射回原始标签：0/1/2 -> -1/0/1
    y_true = y_true_idx - 1
    y_pred = y_pred_idx - 1

    cm = confusion_matrix(y_true, y_pred, labels=[-1, 0, 1])

    print("\n========== Test 最终结果 ==========")
    print(f"test loss: {test_loss:.6f}")
    print(f"test accuracy: {test_acc:.6f}")
    print(f"test macro-f1: {test_f1:.6f}")
    print("confusion matrix (labels=[-1, 0, 1]):")
    print(cm)
    print("===================================")

    # 保存模型和测试结果
    torch.save(model.state_dict(), output_dir / "lstm_baseline.pt")
    np.save(output_dir / "test_confusion_matrix.npy", cm)
    print(f"模型已保存到: {output_dir / 'lstm_baseline.pt'}")
    print(f"混淆矩阵已保存到: {output_dir / 'test_confusion_matrix.npy'}")


if __name__ == "__main__":
    main()
