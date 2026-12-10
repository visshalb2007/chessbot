"""Tests for Stage 6: Self-play RL loop, replay buffer, and gating."""

from __future__ import annotations

from chessbot.player import RandomPlayer
from chessbot.policy_value_net import PolicyValueResNet
from chessbot.self_play import ReplayBuffer, SelfPlayConfig, run_self_play_generation


def test_self_play_generation_and_gating() -> None:
    model = PolicyValueResNet(num_blocks=1, channels=16)
    buf = ReplayBuffer(capacity=500)
    cfg = SelfPlayConfig(
        games_per_iter=2,
        num_simulations=8,
        mcts_batch_size=2,
        temp_threshold_plies=4,
        max_plies=16,
        train_epochs=1,
        train_batch_size=8,
        gating_games=2,
    )
    ref = RandomPlayer(name="RefRandom", seed=7)
    best_model, metrics = run_self_play_generation(
        model,
        buf,
        config=cfg,
        device="cpu",
        reference_player=ref,
    )
    assert isinstance(best_model, PolicyValueResNet)
    assert len(buf) > 0
    assert "train_loss" in metrics
    assert "gating_score" in metrics
    assert "ref_elo_diff" in metrics
