"""Tests for Stage 1: Player interface, openings, match runner, and Elo estimator."""

from __future__ import annotations

from pathlib import Path

import chess

from chessbot.elo import compute_elo_from_wdl, estimate_elo_ratings
from chessbot.match import MatchConfig, MatchRunner
from chessbot.openings import DEFAULT_OPENINGS, load_openings
from chessbot.player import RandomPlayer


def test_default_openings_are_valid() -> None:
    for opening in DEFAULT_OPENINGS:
        board = opening.to_board()
        assert board.is_valid()


def test_load_openings_from_file(tmp_path: Path) -> None:
    book = tmp_path / "openings.txt"
    book.write_text(
        "# Comment line\n"
        "e2e4 e7e5 g1f3\n"
        f"{chess.STARTING_FEN}\n",
        encoding="utf-8",
    )
    openings = load_openings(book)
    assert len(openings) == 2
    assert openings[0].to_board().fullmove_number == 2
    assert openings[1].to_board().fen() == chess.STARTING_FEN


def test_compute_elo_from_wdl_symmetry_and_ci() -> None:
    even = compute_elo_from_wdl(50, 0, 50)
    assert abs(even.elo) < 1e-9
    assert even.ci_low < 0.0 < even.ci_high

    stronger = compute_elo_from_wdl(75, 10, 15)
    assert stronger.elo > 100.0
    assert stronger.ci_low < stronger.elo < stronger.ci_high


def test_estimate_elo_ratings_multiplayer() -> None:
    matchups = (
        [("A", "B", 1.0)] * 15
        + [("A", "B", 0.0)] * 5
        + [("B", "C", 1.0)] * 15
        + [("B", "C", 0.0)] * 5
    )
    ratings = estimate_elo_ratings(matchups, anchor_player="B", anchor_elo=1500.0)
    assert abs(ratings["B"].elo - 1500.0) < 1e-6
    assert ratings["A"].elo > ratings["B"].elo > ratings["C"].elo
    assert ratings["A"].error_margin > 0.0


def test_match_runner_alternates_colors_and_logs(tmp_path: Path) -> None:
    p1 = RandomPlayer(name="RandA", seed=1)
    p2 = RandomPlayer(name="RandB", seed=2)
    config = MatchConfig(
        num_games=6,
        max_plies=40,
        log_dir=tmp_path,
        save_pgn=True,
    )
    result = MatchRunner(config).run(p1, p2)

    assert len(result.games) == 6
    assert result.games[0].white == "RandA"
    assert result.games[1].white == "RandB"
    assert result.games[0].opening == result.games[1].opening
    assert (tmp_path / "games.jsonl").exists()
    assert (tmp_path / "games.pgn").exists()
    assert "RandA vs RandB (6 games)" in result.summary()
