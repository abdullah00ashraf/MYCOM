"""Trains lightweight (<10M params) Turn Arbitrator neural classifier on multimodal features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class BackchannelArbitratorNet(nn.Module):
    """Compact ~50k-param residual MLP for sub-2ms ONNX multimodal turn arbitration."""

    def __init__(self, in_features: int = 12, hidden_dim: int = 128, num_classes: int = 4) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = h + self.res_block(h)
        return self.head(h)


def train_classifier(
    dataset_path: Path = Path("training/artifacts/multimodal_features.npz"),
    checkpoint_path: Path = Path("training/artifacts/backchannel_arbitrator.pt"),
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict[str, float]:
    torch.manual_seed(seed)
    data = np.load(dataset_path)
    X = torch.from_numpy(data["X"]).float()
    y = torch.from_numpy(data["y"]).long()

    split_idx = int(0.8 * X.shape[0])
    train_ds = TensorDataset(X[:split_idx], y[:split_idx])
    val_X, val_y = X[split_idx:], y[split_idx:]

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    model = BackchannelArbitratorNet(in_features=X.shape[1], num_classes=4)
    param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_X)
            preds = torch.argmax(val_logits, dim=-1)
            val_acc = float((preds == val_y).float().mean().item())
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_loss = float(criterion(model(val_X), val_y).item())

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": int(X.shape[1]),
            "num_classes": 4,
            "param_count": param_count,
            "val_acc": best_val_acc,
            "val_loss": val_loss,
        },
        checkpoint_path,
    )
    metrics = {
        "param_count": float(param_count),
        "val_accuracy": round(best_val_acc, 4),
        "val_loss": round(val_loss, 4),
    }
    (checkpoint_path.parent / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Turn Arbitrator neural classifier")
    parser.add_argument("--dataset", type=Path, default=Path("training/artifacts/multimodal_features.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("training/artifacts/backchannel_arbitrator.pt"))
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    metrics = train_classifier(dataset_path=args.dataset, checkpoint_path=args.checkpoint, epochs=args.epochs)
    print(f"Trained BackchannelArbitratorNet: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
