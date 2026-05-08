"""
scripts/train_anomaly.py
Train the AnomalyTransformer on recorded normal track data.
Normal tracks are auto-labeled; anomalies are OOD samples.

Usage:
  python scripts/train_anomaly.py --data_dir data/tracks/ --epochs 50 --batch 64
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from anomaly.detector import AnomalyTransformer, encode_track_history
from tracking.tracker import Track


# ──────────────────────────────────────────────
# Dataset: load saved track histories as numpy arrays
# ──────────────────────────────────────────────

class TrackDataset(Dataset):
    """
    Expects .npy files of shape (T, 9) where T = history_len.
    Directory: data_dir/normal/*.npy and data_dir/anomaly/*.npy
    """

    def __init__(self, data_dir: str, history_len: int = 60):
        self.history_len = history_len
        self.samples = []
        self.labels = []

        normal_dir = Path(data_dir) / "normal"
        anomaly_dir = Path(data_dir) / "anomaly"

        for p in sorted(normal_dir.glob("*.npy")):
            arr = np.load(p).astype(np.float32)
            if arr.shape[0] >= history_len:
                for start in range(0, len(arr) - history_len + 1, history_len // 2):
                    self.samples.append(arr[start:start + history_len])
                    self.labels.append(0)

        if anomaly_dir.exists():
            for p in sorted(anomaly_dir.glob("*.npy")):
                arr = np.load(p).astype(np.float32)
                if arr.shape[0] >= history_len:
                    for start in range(0, len(arr) - history_len + 1, history_len // 2):
                        self.samples.append(arr[start:start + history_len])
                        self.labels.append(1)

        logger.info(
            f"Dataset: {sum(1 for l in self.labels if l==0)} normal, "
            f"{sum(1 for l in self.labels if l==1)} anomaly samples"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.samples[idx]),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


def generate_synthetic_data(data_dir: str, n: int = 5000, history_len: int = 60):
    """Generate synthetic normal + anomaly track data for prototyping."""
    normal_dir = Path(data_dir) / "normal"
    anomaly_dir = Path(data_dir) / "anomaly"
    normal_dir.mkdir(parents=True, exist_ok=True)
    anomaly_dir.mkdir(parents=True, exist_ok=True)

    # Normal: smooth linear + slight random walk in [0.1, 0.9]
    for i in range(n):
        T = history_len + np.random.randint(0, 30)
        cx = np.clip(np.cumsum(np.random.randn(T) * 0.005) + 0.5, 0.05, 0.95)
        cy = np.clip(np.cumsum(np.random.randn(T) * 0.005) + 0.5, 0.05, 0.95)
        bw = np.ones(T) * np.random.uniform(0.04, 0.1)
        bh = np.ones(T) * np.random.uniform(0.1, 0.25)
        conf = np.clip(np.random.randn(T) * 0.05 + 0.85, 0.3, 1.0)
        vcx = np.gradient(cx)
        vcy = np.gradient(cy)
        speed = np.sqrt(vcx**2 + vcy**2)
        accel = np.gradient(speed)
        arr = np.stack([cx, cy, bw, bh, conf, vcx, vcy, speed, accel], axis=1)
        np.save(normal_dir / f"normal_{i:05d}.npy", arr.astype(np.float32))

    # Anomaly: sudden speed spike or teleport
    for i in range(n // 4):
        T = history_len + np.random.randint(0, 30)
        cx = np.clip(np.cumsum(np.random.randn(T) * 0.003) + 0.5, 0.05, 0.95)
        cy = np.clip(np.cumsum(np.random.randn(T) * 0.003) + 0.5, 0.05, 0.95)
        # Inject anomaly: sudden jump
        spike = np.random.randint(T // 2, T - 5)
        cx[spike:spike+3] += np.random.choice([-0.3, 0.3])
        cy[spike:spike+3] += np.random.choice([-0.3, 0.3])
        bw = np.ones(T) * np.random.uniform(0.04, 0.1)
        bh = np.ones(T) * np.random.uniform(0.1, 0.25)
        conf = np.clip(np.random.randn(T) * 0.05 + 0.85, 0.3, 1.0)
        vcx = np.gradient(cx)
        vcy = np.gradient(cy)
        speed = np.sqrt(vcx**2 + vcy**2)
        accel = np.gradient(speed)
        arr = np.stack([cx, cy, bw, bh, conf, vcx, vcy, speed, accel], axis=1)
        np.save(anomaly_dir / f"anomaly_{i:05d}.npy", arr.astype(np.float32))

    logger.success(f"Synthetic data generated → {data_dir}")


# ──────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Training on {device}")

    if args.synthetic or not Path(args.data_dir).exists():
        logger.info("Generating synthetic training data...")
        generate_synthetic_data(args.data_dir, n=args.synthetic_n, history_len=args.history_len)

    dataset = TrackDataset(args.data_dir, history_len=args.history_len)
    val_n = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = random_split(dataset, [len(dataset) - val_n, val_n])

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model = AnomalyTransformer(
        input_dim=9,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.nlayers,
        seq_len=args.history_len,
    ).to(device)

    if args.resume and Path(args.resume).exists():
        model.load_state_dict(torch.load(args.resume, map_location=device), strict=False)
        logger.info(f"Resumed from {args.resume}")

    recon_loss_fn = nn.L1Loss()
    class_loss_fn = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = float("inf")
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for x, labels in train_loader:
            x, labels = x.to(device), labels.to(device)
            optimizer.zero_grad()
            recon, scores, _ = model(x)
            loss_r = recon_loss_fn(recon, x)
            loss_c = class_loss_fn(scores, labels)
            loss = loss_r + 0.3 * loss_c
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, labels in val_loader:
                x, labels = x.to(device), labels.to(device)
                recon, scores, _ = model(x)
                val_loss += recon_loss_fn(recon, x).item()
        val_loss /= len(val_loader)

        logger.info(f"Epoch {epoch:3d}/{args.epochs} | train={avg_loss:.4f} val={val_loss:.4f} lr={scheduler.get_last_lr()[0]:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            save_path = Path(args.save_dir) / "anomaly_transformer_best.pth"
            torch.save(model.state_dict(), save_path)
            logger.success(f"Best model saved → {save_path} (val={val_loss:.4f})")

    logger.success(f"Training complete. Best val loss: {best_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/tracks")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--nlayers", type=int, default=4)
    parser.add_argument("--history_len", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save_dir", default="models")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--synthetic_n", type=int, default=5000)
    args = parser.parse_args()
    train(args)
