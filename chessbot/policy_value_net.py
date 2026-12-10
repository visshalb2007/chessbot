"""Dual-head residual network (policy + value) and raw PolicyPlayer."""

from __future__ import annotations

from pathlib import Path

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessbot.encoding import NUM_PLANES, encode_board_planes
from chessbot.move_encoding import NUM_ACTIONS, legal_move_indices
from chessbot.player import Player, SearchLimit


class ResBlock(nn.Module):
    """Standard two-layer convolutional residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(x + out)


class PolicyValueResNet(nn.Module):
    """AlphaZero-style residual network with policy logits (4672) and scalar value [-1, 1]."""

    def __init__(self, num_blocks: int = 4, channels: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 64, NUM_ACTIONS),
        )

        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.trunk(self.stem(x))
        policy_logits = self.policy_head(feat)
        value = self.value_head(feat).squeeze(-1)
        return policy_logits, value


class PolicyPlayer(Player):
    """Player that selects moves directly from the masked policy head."""

    def __init__(
        self,
        model: PolicyValueResNet,
        name: str = "PolicyBot",
        temperature: float = 0.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(name)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.temperature = temperature

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        num_blocks: int = 4,
        channels: int = 64,
        name: str = "PolicyBot",
        temperature: float = 0.0,
        device: str | torch.device = "cpu",
    ) -> PolicyPlayer:
        model = PolicyValueResNet(num_blocks=num_blocks, channels=channels)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        return cls(model=model, name=name, temperature=temperature, device=device)

    @torch.inference_mode()
    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        idx_to_move = legal_move_indices(board)
        if not idx_to_move:
            raise ValueError("No legal moves available in the current position.")

        planes = encode_board_planes(board)
        tensor = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        logits, _ = self.model(tensor)
        logits = logits.squeeze(0)

        legal_indices = list(idx_to_move.keys())
        legal_logits = logits[legal_indices]

        if self.temperature <= 0.0:
            best_pos = int(torch.argmax(legal_logits).item())
        else:
            probs = F.softmax(legal_logits / self.temperature, dim=0)
            best_pos = int(torch.multinomial(probs, num_samples=1).item())

        return idx_to_move[legal_indices[best_pos]]
