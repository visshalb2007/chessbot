"""Tests for Stage 7: HybridPlayer, time management, and ablation study runner."""

from __future__ import annotations

import chess

from chessbot.classical import ClassicalPlayer
from chessbot.hybrid import HybridPlayer, allocate_move_time, run_ablation_study
from chessbot.match import MatchConfig
from chessbot.player import RandomPlayer, SearchLimit


def test_allocate_move_time_scales_with_tactics() -> None:
    quiet_board = chess.Board()
    check_board = chess.Board("rnbqkbnr/ppppp2p/5p2/6pQ/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 3")
    t_quiet = allocate_move_time(quiet_board, remaining_sec=30.0)
    t_check = allocate_move_time(check_board, remaining_sec=30.0)
    assert t_check > t_quiet > 0.0


def test_hybrid_player_and_ablation_study() -> None:
    variants = {
        "Classical-d1": ClassicalPlayer(name="Classical-d1", default_limit=SearchLimit(depth=1)),
        "Hybrid-d1": HybridPlayer(name="Hybrid-d1", default_limit=SearchLimit(depth=1)),
    }
    opponent = RandomPlayer(name="Random", seed=99)
    results = run_ablation_study(
        variants,
        opponent,
        match_config=MatchConfig(num_games=2, limit=SearchLimit(depth=1), max_plies=40),
    )
    assert set(results.keys()) == {"Classical-d1", "Hybrid-d1"}
    assert len(results["Hybrid-d1"].games) == 2
