"""Dataset utilities and supervised training loop for Stage 3 value networks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import chess
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from chessbot.encoding import encode_board_planes
from chessbot.value_net import build_value_net, cp_to_target


class PositionDataset(Dataset):
    """In-memory dataset of encoded board tensors and scalar value targets in [-1, 1]."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.from_numpy(features.astype(np.float32, copy=False))
        self.targets = torch.from_numpy(targets.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]

    @classmethod
    def from_fens_and_cps(
        cls,
        fens: Sequence[str],
        centipawns: Sequence[float],
    ) -> PositionDataset:
        features = np.stack([encode_board_planes(chess.Board(f)) for f in fens], axis=0)
        targets = np.array([cp_to_target(cp) for cp in centipawns], dtype=np.float32)
        return cls(features, targets)

    @classmethod
    def from_jsonl(cls, path: str | Path, max_samples: int | None = None) -> PositionDataset:
        """Load JSONL with {'fen': ..., 'cp': ...} or {'fen': ..., 'value': ...}."""
        fens: list[str] = []
        targets: list[float] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if max_samples is not None and len(fens) >= max_samples:
                    break
                row = json.loads(line)
                fens.append(row["fen"])
                if "value" in row:
                    targets.append(float(row["value"]))
                else:
                    targets.append(cp_to_target(float(row["cp"])))
        features = np.stack([encode_board_planes(chess.Board(fen)) for fen in fens], axis=0)
        return cls(features, np.array(targets, dtype=np.float32))


def train_value_network(
    dataset: PositionDataset,
    arch: Literal["nnue", "cnn"] = "nnue",
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_fraction: float = 0.1,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train a value network with MSE loss and return (model, history)."""
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_value_net(arch).to(resolved_device)

    n_val = max(1, int(len(dataset) * val_fraction)) if len(dataset) > 1 else 0
    n_train = len(dataset) - n_val
    if n_val > 0:
        train_ds, val_ds = random_split(dataset, [n_train, n_val])
    else:
        train_ds, val_ds = dataset, None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size) if val_ds is not None else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for x, y in train_loader:
            x = x.to(resolved_device)
            y = y.to(resolved_device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            total_items += len(y)
        history["train_loss"].append(total_loss / max(total_items, 1))

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_items = 0
            with torch.inference_mode():
                for x, y in val_loader:
                    x = x.to(resolved_device)
                    y = y.to(resolved_device)
                    pred = model(x)
                    val_loss += float(criterion(pred, y).item()) * len(y)
                    val_items += len(y)
            history["val_loss"].append(val_loss / max(val_items, 1))

    if checkpoint_path is not None:
        out = Path(checkpoint_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)

    return model, history
