"""Tests for Stage 3: Board encoding, value networks, training, and search integration."""

from __future__ import annotations

from pathlib import Path

import chess
import torch

from chessbot.classical import ClassicalPlayer
from chessbot.encoding import NUM_PLANES, encode_board_planes
from chessbot.player import SearchLimit
from chessbot.train_value import PositionDataset, train_value_network
from chessbot.value_net import CNNValueNet, LearnedEvaluator, NNUEValueNet


def test_encode_board_planes_shape_and_features() -> None:
    board = chess.Board()
    board.push_uci("e2e4")  # Black to move, ep square e3.
    planes = encode_board_planes(board)
    assert planes.shape == (NUM_PLANES, 8, 8)
    assert planes[12, 0, 0] == 0.0  # Black to move
    assert planes[13, 0, 0] == 1.0  # White kingside castling
    assert planes[17, 2, 4] == 1.0  # e3 en passant (rank 2, file 4)


def test_value_nets_forward_shapes() -> None:
    x = torch.randn(4, NUM_PLANES, 8, 8)
    nnue = NNUEValueNet()
    cnn = CNNValueNet()
    assert nnue(x).shape == (4,)
    assert cnn(x).shape == (4,)


def test_train_and_plug_into_classical_player(tmp_path: Path) -> None:
    fens = [
        chess.STARTING_FEN,
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # White +Q
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",  # White -Q
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    ] * 8
    cps = [0.0, 900.0, -900.0, 0.0] * 8
    ds = PositionDataset.from_fens_and_cps(fens, cps)
    ckpt = tmp_path / "nnue.pt"

    _, history = train_value_network(
        ds,
        arch="nnue",
        epochs=3,
        batch_size=8,
        device="cpu",
        checkpoint_path=ckpt,
    )
    assert ckpt.exists()
    assert len(history["train_loss"]) == 3

    evaluator = LearnedEvaluator.from_checkpoint(ckpt, arch="nnue", device="cpu")
    engine = ClassicalPlayer(
        name="NNUE-d2",
        default_limit=SearchLimit(depth=2),
        eval_fn=evaluator,
    )
    move = engine.select_move(chess.Board())
    assert move in chess.Board().legal_moves
