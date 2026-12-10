"""Game-split dataset, top-1/top-3 accuracy evaluation, and training for PolicyValueResNet."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chess
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from chessbot.encoding import encode_board_planes
from chessbot.move_encoding import encode_move
from chessbot.policy_value_net import PolicyValueResNet


@dataclass(frozen=True)
class GameSample:
    """A single game's sequence of (fen, uci_move, value_target) training examples."""

    positions: list[tuple[str, str, float]]


def split_games(
    games: Sequence[GameSample],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[GameSample], list[GameSample]]:
    """Split games into train and validation sets by game (not by position)."""
    indices = list(range(len(games)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_val = max(1, int(len(games) * val_fraction)) if len(games) > 1 else 0
    val_idx = set(indices[:n_val])
    train_games = [games[i] for i in range(len(games)) if i not in val_idx]
    val_games = [games[i] for i in range(len(games)) if i in val_idx]
    return train_games, val_games


class PolicyValueDataset(Dataset):
    """Dataset of (board_planes, move_index, value_target) from a list of GameSamples."""

    def __init__(self, games: Sequence[GameSample]) -> None:
        feats: list[np.ndarray] = []
        moves: list[int] = []
        values: list[float] = []
        for game in games:
            for fen, uci, val in game.positions:
                board = chess.Board(fen)
                move = chess.Move.from_uci(uci)
                feats.append(encode_board_planes(board))
                moves.append(encode_move(move))
                values.append(float(val))
        self.features = torch.from_numpy(np.stack(feats, axis=0).astype(np.float32, copy=False))
        self.move_targets = torch.tensor(moves, dtype=torch.long)
        self.value_targets = torch.tensor(values, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.move_targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.features[idx], self.move_targets[idx], self.value_targets[idx]


@torch.inference_mode()
def evaluate_policy_accuracy(
    model: PolicyValueResNet,
    loader: DataLoader,
    device: str | torch.device = "cpu",
) -> tuple[float, float]:
    """Return (top1_accuracy, top3_accuracy) over the given DataLoader."""
    model.eval()
    dev = torch.device(device)
    correct_1 = 0
    correct_3 = 0
    total = 0
    for x, move_y, _ in loader:
        x = x.to(dev)
        move_y = move_y.to(dev)
        logits, _ = model(x)
        top3 = torch.topk(logits, k=3, dim=1).indices
        correct_1 += int((top3[:, 0] == move_y).sum().item())
        correct_3 += int((top3 == move_y.unsqueeze(1)).any(dim=1).sum().item())
        total += len(move_y)
    if total == 0:
        return 0.0, 0.0
    return correct_1 / total, correct_3 / total


def train_policy_value_net(
    games: Sequence[GameSample],
    num_blocks: int = 4,
    channels: int = 64,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    val_fraction: float = 0.1,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
) -> tuple[PolicyValueResNet, dict[str, list[float]]]:
    """Train PolicyValueResNet with game-level train/val split."""
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_games, val_games = split_games(games, val_fraction=val_fraction)
    train_ds = PolicyValueDataset(train_games)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = (
        DataLoader(PolicyValueDataset(val_games), batch_size=batch_size)
        if val_games
        else None
    )

    model = PolicyValueResNet(num_blocks=num_blocks, channels=channels).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_top1": [],
        "val_top3": [],
    }

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for x, move_y, val_y in train_loader:
            x = x.to(resolved_device)
            move_y = move_y.to(resolved_device)
            val_y = val_y.to(resolved_device)
            optimizer.zero_grad()
            logits, val_pred = model(x)
            loss = ce_loss(logits, move_y) + mse_loss(val_pred, val_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(move_y)
            total_items += len(move_y)
        history["train_loss"].append(total_loss / max(total_items, 1))

        if val_loader is not None:
            top1, top3 = evaluate_policy_accuracy(model, val_loader, resolved_device)
            history["val_top1"].append(top1)
            history["val_top3"].append(top3)

    if checkpoint_path is not None:
        out = Path(checkpoint_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)

    return model, history
