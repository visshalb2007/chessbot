"""Tests for Stage 8: Tactical suite evaluation and round-robin tournament."""

from __future__ import annotations

from chessbot.benchmark import BUILTIN_TACTICAL_SUITE, evaluate_tactical_suite, run_tournament
from chessbot.classical import ClassicalPlayer
from chessbot.match import MatchConfig
from chessbot.player import RandomPlayer, SearchLimit


def test_tactical_suite_and_tournament() -> None:
    classical = ClassicalPlayer(name="Classical-d2", default_limit=SearchLimit(depth=2))
    rand = RandomPlayer(name="Random", seed=123)

    tac = evaluate_tactical_suite(classical, BUILTIN_TACTICAL_SUITE, limit=SearchLimit(depth=2))
    assert tac.total == len(BUILTIN_TACTICAL_SUITE)
    assert tac.solved >= 2

    report = run_tournament(
        [classical, rand],
        match_config=MatchConfig(num_games=2, limit=SearchLimit(depth=2), max_plies=60),
        anchor_player="Random",
        anchor_elo=800.0,
    )
    md = report.to_markdown()
    assert "Classical-d2" in md
    assert "Random" in md
