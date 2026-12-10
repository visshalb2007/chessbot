"""Value networks (NNUE-style MLP and CNN) and search-ready evaluator wrapper."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import chess
import torch
import torch.nn as nn

from chessbot.encoding import NUM_PLANES, encode_board_planes

CP_SCALE = 400.0


def cp_to_target(cp: float) -> float:
    """Map centipawn score to [-1, 1] via tanh."""
    return math.tanh(cp / CP_SCALE)


def target_to_cp(val: float) -> int:
    """Map [-1, 1] network output back to centipawns."""
    clamped = max(min(val, 0.9999), -0.9999)
    return int(round(CP_SCALE * math.atanh(clamped)))


class NNUEValueNet(nn.Module):
    """Fast NNUE-style MLP operating on flattened 18x8x8 board features."""

    def __init__(self, input_dim: int = NUM_PLANES * 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CNNValueNet(nn.Module):
    """Compact convolutional value network operating on (B, 18, 8, 8) tensors."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x)).squeeze(-1)


def build_value_net(arch: Literal["nnue", "cnn"] = "nnue") -> nn.Module:
    if arch == "nnue":
        return NNUEValueNet()
    if arch == "cnn":
        return CNNValueNet()
    raise ValueError(f"Unknown architecture: {arch!r}")


class LearnedEvaluator:
    """Callable evaluator compatible with ClassicalPlayer(eval_fn=...)."""

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        arch: Literal["nnue", "cnn"] = "nnue",
        device: str | torch.device = "cpu",
    ) -> LearnedEvaluator:
        model = build_value_net(arch)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        return cls(model=model, device=device)

    @torch.inference_mode()
    def __call__(self, board: chess.Board) -> int:
        if board.is_checkmate():
            return -30000
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        planes = encode_board_planes(board)
        tensor = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        val = float(self.model(tensor).item())
        return target_to_cp(val)
