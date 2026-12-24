"""Train the Turn Arbitrator classifier with episode-isolated splits and dev-only calibration metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.preprocess_multimodal import (
    CLASS_NAMES,
    DEFAULT_ARTIFACTS_DIR,
    build_real_multimodal_dataset,
    build_synthetic_multimodal_dataset,
)

# Restrict CPU threads for safe laptop thermals
torch.set_num_threads(2)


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


def compute_binary_roc_auc(y_true_binary: np.ndarray, scores: np.ndarray) -> float:
    """Computes exact ROC-AUC via rank-order Mann-Whitney statistic."""
    y_bin = np.asarray(y_true_binary, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    pos = int(np.sum(y_bin == 1))
    neg = int(np.sum(y_bin == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    ranks = np.empty_like(sc)
    ranks[order] = np.arange(1, len(sc) + 1, dtype=np.float64)
    # Handle tied scores cleanly with average rank
    uniq_vals, inverse, counts = np.unique(sc, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inverse, weights=ranks)
        avg_ranks = sum_ranks / counts
        ranks = avg_ranks[inverse]
    pos_rank_sum = float(np.sum(ranks[y_bin == 1]))
    auc = (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(max(0.0, min(1.0, auc)))


def train(
    dataset_path: Path = DEFAULT_ARTIFACTS_DIR / "multimodal_features_real.npz",
    checkpoint_out: Path = DEFAULT_ARTIFACTS_DIR / "backchannel_arbitrator.pt",
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
    use_real: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if not dataset_path.exists():
        if use_real and (DEFAULT_ARTIFACTS_DIR / "dataset_manifests.json").exists():
            build_real_multimodal_dataset(output=dataset_path)
        else:
            build_synthetic_multimodal_dataset(output=dataset_path)

    data = np.load(dataset_path, allow_pickle=True)
    X_all = data["X"].astype(np.float32)
    y_all = data["y"].astype(np.int64)

    metadata: dict[str, Any] = {}
    if "metadata_json" in data:
        try:
            metadata = json.loads(str(data["metadata_json"][0]))
        except Exception:
            metadata = {}

    if "splits" in data:
        splits = np.asarray(data["splits"], dtype=str)
        tr_mask = splits == "train"
        dv_mask = splits == "dev"
        te_mask = splits == "test"
        X_train, y_train = X_all[tr_mask], y_all[tr_mask]
        X_val, y_val = X_all[dv_mask], y_all[dv_mask]
        test_count = int(np.sum(te_mask))
    else:
        split_idx = int(len(X_all) * 0.85)
        X_train, X_val = X_all[:split_idx], X_all[split_idx:]
        y_train, y_val = y_all[:split_idx], y_all[split_idx:]
        test_count = 0

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    # Inverse-frequency class weights capped safely for balanced calibration
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)
    raw_weights = float(np.sum(safe_counts)) / (len(CLASS_NAMES) * safe_counts)
    class_weights = torch.from_numpy(np.clip(raw_weights, 0.4, 3.0).astype(np.float32))

    model = BackchannelArbitratorNet(in_features=X_all.shape[1], num_classes=len(CLASS_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_loss = float("inf")
    best_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_int_auc = 0.5
    best_dev_eot_auc = 0.5

    for _epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(X_val))
            val_loss = float(criterion(val_logits, torch.from_numpy(y_val)).item())
            preds = val_logits.argmax(dim=1).numpy()
            val_acc = float(np.mean(preds == y_val)) if y_val.size else 0.0
            probs = torch.softmax(val_logits, dim=1).numpy()

            # Dev track AUCs (strictly no test peeking)
            int_mask = np.isin(y_val, [0, 2])
            int_auc = (
                compute_binary_roc_auc((y_val[int_mask] == 2).astype(np.int64), probs[int_mask, 2])
                if int(np.sum(int_mask)) > 0
                else 0.5
            )
            eot_mask = np.isin(y_val, [1, 3])
            eot_auc = (
                compute_binary_roc_auc((y_val[eot_mask] == 3).astype(np.int64), probs[eot_mask, 3])
                if int(np.sum(eot_mask)) > 0
                else 0.5
            )

        if val_loss <= best_loss:
            best_loss = val_loss
            best_acc = val_acc
            best_dev_int_auc = int_auc
            best_dev_eot_auc = eot_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    param_count = sum(p.numel() for p in model.parameters())
    torch.save(
        {
            "state_dict": best_state or model.state_dict(),
            "in_features": int(X_all.shape[1]),
            "num_classes": len(CLASS_NAMES),
            "param_count": param_count,
            "val_acc": best_acc,
            "val_loss": best_loss,
            "dev_int_auc": best_dev_int_auc,
            "dev_eot_auc": best_dev_eot_auc,
        },
        checkpoint_out,
    )

    metrics: dict[str, Any] = {
        "param_count": float(param_count),
        "train_samples": int(len(X_train)),
        "dev_samples": int(len(X_val)),
        "test_samples_held_out": test_count,
        "val_accuracy": round(best_acc, 4),
        "val_loss": round(best_loss, 4),
        "dev_int_auc": round(best_dev_int_auc, 4),
        "dev_eot_auc": round(best_dev_eot_auc, 4),
        "visual_modality_note": metadata.get("visual_modality_note", "synthetic_or_legacy"),
    }
    (checkpoint_out.parent / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Turn Arbitrator neural classifier")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_ARTIFACTS_DIR / "multimodal_features_real.npz")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_ARTIFACTS_DIR / "backchannel_arbitrator.pt")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    metrics = train(args.dataset, args.checkpoint, epochs=args.epochs)
    print(f"Training completed: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
