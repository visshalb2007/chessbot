"""Self-play reinforcement learning loop with replay buffer, gating, and reference eval."""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from chessbot.encoding import encode_board_planes
from chessbot.match import MatchConfig, MatchRunner
from chessbot.mcts import MCTSPlayer
from chessbot.move_encoding import NUM_ACTIONS, encode_move
from chessbot.openings import DEFAULT_OPENINGS, Opening
from chessbot.player import Player, SearchLimit
from chessbot.policy_value_net import PolicyValueResNet


@dataclass(frozen=True)
class SelfPlayConfig:
    """Configuration for one generation of AlphaZero-style self-play."""

    games_per_iter: int = 4
    num_simulations: int = 32
    mcts_batch_size: int = 4
    temp_threshold_plies: int = 16
    max_plies: int = 160
    replay_buffer_size: int = 10000
    train_epochs: int = 3
    train_batch_size: int = 64
    lr: float = 5e-4
    gating_games: int = 4
    promote_threshold: float = 0.55


class ReplayBuffer:
    """Fixed-capacity ring buffer of (planes, policy_target, value_target)."""

    def __init__(self, capacity: int = 10000) -> None:
        self._buffer: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._buffer)

    def extend(self, samples: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> None:
        self._buffer.extend(samples)

    def to_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        planes = np.stack([s[0] for s in self._buffer], axis=0).astype(np.float32, copy=False)
        policies = np.stack([s[1] for s in self._buffer], axis=0).astype(np.float32, copy=False)
        values = np.array([s[2] for s in self._buffer], dtype=np.float32)
        return (
            torch.from_numpy(planes),
            torch.from_numpy(policies),
            torch.from_numpy(values),
        )


def play_self_play_game(
    model: PolicyValueResNet,
    openings: Sequence[Opening],
    config: SelfPlayConfig,
    device: str | torch.device = "cpu",
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Play one self-play game and return (planes, visit_dist_4672, outcome) samples."""
    opening = random.choice(openings)
    board = opening.to_board()

    mcts = MCTSPlayer(
        model=model,
        num_simulations=config.num_simulations,
        batch_size=config.mcts_batch_size,
        dirichlet_eps=0.25,
        temperature=1.0,
        device=device,
    )

    trajectory: list[tuple[np.ndarray, np.ndarray, chess.Color]] = []
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < config.max_plies:
        mcts.temperature = 1.0 if plies < config.temp_threshold_plies else 0.0
        move, visit_dist = mcts.search_with_policy(board)

        policy_target = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for m, prob in visit_dist.items():
            policy_target[encode_move(m)] = float(prob)

        trajectory.append((encode_board_planes(board), policy_target, board.turn))
        board.push(move)
        plies += 1

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        winner_val = 0.0
    else:
        winner_val = 1.0 if outcome.winner == chess.WHITE else -1.0

    samples: list[tuple[np.ndarray, np.ndarray, float]] = []
    for planes, policy_target, turn in trajectory:
        z = winner_val if turn == chess.WHITE else -winner_val
        samples.append((planes, policy_target, z))
    return samples


def run_self_play_generation(
    incumbent: PolicyValueResNet,
    replay_buffer: ReplayBuffer,
    config: SelfPlayConfig | None = None,
    openings: Sequence[Opening] = DEFAULT_OPENINGS,
    device: str | torch.device | None = None,
    reference_player: Player | None = None,
) -> tuple[PolicyValueResNet, dict[str, float | bool]]:
    """Run one generation: self-play -> train candidate -> gating match -> optional ref eval."""
    cfg = config or SelfPlayConfig()
    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    for _ in range(cfg.games_per_iter):
        replay_buffer.extend(play_self_play_game(incumbent, openings, cfg, device=dev))

    candidate = copy.deepcopy(incumbent).to(dev)
    candidate.train()
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=cfg.lr, weight_decay=1e-4)

    planes_t, policy_t, value_t = replay_buffer.to_tensors()
    loader = DataLoader(
        TensorDataset(planes_t, policy_t, value_t),
        batch_size=cfg.train_batch_size,
        shuffle=True,
    )

    total_loss = 0.0
    total_steps = 0
    for _ in range(cfg.train_epochs):
        for x, p_target, v_target in loader:
            x, p_target, v_target = x.to(dev), p_target.to(dev), v_target.to(dev)
            optimizer.zero_grad()
            logits, v_pred = candidate(x)
            # Soft cross-entropy against MCTS visit distribution + MSE on game outcome.
            log_probs = F.log_softmax(logits, dim=1)
            policy_loss = -(p_target * log_probs).sum(dim=1).mean()
            value_loss = F.mse_loss(v_pred, v_target)
            loss = policy_loss + value_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            total_steps += 1

    # Gating match: candidate vs incumbent.
    cand_player = MCTSPlayer(
        candidate, name="Candidate", num_simulations=cfg.num_simulations,
        batch_size=cfg.mcts_batch_size, device=dev,
    )
    inc_player = MCTSPlayer(
        incumbent, name="Incumbent", num_simulations=cfg.num_simulations,
        batch_size=cfg.mcts_batch_size, device=dev,
    )
    gating_res = MatchRunner(
        MatchConfig(num_games=cfg.gating_games, limit=SearchLimit(nodes=cfg.num_simulations), max_plies=cfg.max_plies)
    ).run(cand_player, inc_player)

    promoted = gating_res.elo_diff.score >= cfg.promote_threshold
    best_model = candidate if promoted else incumbent

    metrics: dict[str, float | bool] = {
        "buffer_size": float(len(replay_buffer)),
        "train_loss": total_loss / max(total_steps, 1),
        "gating_score": gating_res.elo_diff.score,
        "promoted": promoted,
    }

    if reference_player is not None:
        best_player = MCTSPlayer(
            best_model, name="BestNet", num_simulations=cfg.num_simulations,
            batch_size=cfg.mcts_batch_size, device=dev,
        )
        ref_res = MatchRunner(
            MatchConfig(num_games=cfg.gating_games, limit=SearchLimit(nodes=cfg.num_simulations), max_plies=cfg.max_plies)
        ).run(best_player, reference_player)
        metrics["ref_elo_diff"] = ref_res.elo_diff.elo

    return best_model, metrics
