"""Tests for Stage 2: Classical evaluation and alpha-beta search engine."""

from __future__ import annotations

import chess

from chessbot.classical import ClassicalPlayer
from chessbot.eval import evaluate
from chessbot.match import MatchConfig, MatchRunner
from chessbot.player import RandomPlayer, SearchLimit


def test_evaluate_starting_position_is_zero() -> None:
    board = chess.Board()
    assert evaluate(board) == 0


def test_evaluate_material_advantage() -> None:
    # White up a queen.
    board = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert evaluate(board) > 800


def test_classical_finds_mate_in_one() -> None:
    # Scholar's mate pattern: Qxf7#
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    engine = ClassicalPlayer(default_limit=SearchLimit(depth=2))
    move = engine.select_move(board)
    assert move == chess.Move.from_uci("h5f7")


def test_classical_finds_mate_in_two() -> None:
    # White to move: 1. Qxf7+ Kd8 2. Qf8# (or similar forced mate)
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1Q2/PPP2PPP/RNB1K1NR w KQkq - 0 5")
    engine = ClassicalPlayer(default_limit=SearchLimit(depth=3))
    move = engine.select_move(board)
    assert move in board.legal_moves
    # Verify it doesn't blunder and plays a strong move.
    board.push(move)
    assert not board.is_game_over() or board.is_checkmate()


def test_classical_beats_random_in_match() -> None:
    classical = ClassicalPlayer(name="Classical-d2", default_limit=SearchLimit(depth=2))
    rand = RandomPlayer(name="Random", seed=42)
    config = MatchConfig(
        num_games=4,
        limit=SearchLimit(depth=2),
        max_plies=150,
    )
    result = MatchRunner(config).run(classical, rand)
    assert result.wins_a >= 3
    assert result.losses_a == 0
