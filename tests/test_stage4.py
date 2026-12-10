"""Tests for Stage 4: Move encoding, PolicyValueResNet, PolicyPlayer, and game-split training."""

from __future__ import annotations

from pathlib import Path

import chess
import torch

from chessbot.move_encoding import NUM_ACTIONS, encode_move, legal_move_indices, legal_move_mask
from chessbot.policy_value_net import PolicyPlayer, PolicyValueResNet
from chessbot.train_policy_value import GameSample, split_games, train_policy_value_net


def test_move_encoding_covers_all_legal_moves_uniquely() -> None:
    board = chess.Board()
    indices = [encode_move(m) for m in board.legal_moves]
    assert len(indices) == len(set(indices))
    assert all(0 <= i < NUM_ACTIONS for i in indices)

    # Test underpromotion encoding.
    promo_board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    promo_indices = [encode_move(m) for m in promo_board.legal_moves]
    assert len(promo_indices) == len(set(promo_indices))
    assert legal_move_mask(promo_board).sum() == len(list(promo_board.legal_moves))
    assert len(legal_move_indices(promo_board)) == len(list(promo_board.legal_moves))


def test_policy_value_resnet_shapes_and_player() -> None:
    model = PolicyValueResNet(num_blocks=2, channels=32)
    x = torch.randn(2, 18, 8, 8)
    logits, val = model(x)
    assert logits.shape == (2, NUM_ACTIONS)
    assert val.shape == (2,)

    player = PolicyPlayer(model, temperature=0.0, device="cpu")
    board = chess.Board()
    move = player.select_move(board)
    assert move in board.legal_moves


def test_game_split_and_training(tmp_path: Path) -> None:
    games = [
        GameSample([
            (chess.STARTING_FEN, "e2e4", 0.1),
            ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5", -0.1),
        ])
        for _ in range(10)
    ]
    train_g, val_g = split_games(games, val_fraction=0.2, seed=1)
    assert len(train_g) == 8
    assert len(val_g) == 2

    ckpt = tmp_path / "pv_net.pt"
    model, history = train_policy_value_net(
        games,
        num_blocks=1,
        channels=16,
        epochs=2,
        batch_size=4,
        val_fraction=0.2,
        device="cpu",
        checkpoint_path=ckpt,
    )
    assert ckpt.exists()
    assert len(history["train_loss"]) == 2
    assert len(history["val_top1"]) == 2
    assert len(history["val_top3"]) == 2
    assert isinstance(model, PolicyValueResNet)
