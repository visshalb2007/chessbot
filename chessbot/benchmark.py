"""Stage 8: Formal benchmarking, tactical test suites, and leaderboard reporting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chess

from chessbot.elo import EloEstimate, estimate_elo_ratings
from chessbot.match import MatchConfig, MatchResult, MatchRunner
from chessbot.player import Player, SearchLimit


@dataclass(frozen=True)
class TacticalPosition:
    """A tactical test position with one or more accepted best moves (UCI)."""

    name: str
    fen: str
    best_moves: tuple[str, ...]


BUILTIN_TACTICAL_SUITE: tuple[TacticalPosition, ...] = (
    TacticalPosition(
        "Scholars-Mate-1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        ("h5f7",),
    ),
    TacticalPosition(
        "Back-Rank-Mate-1",
        "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
        ("a1a8",),
    ),
    TacticalPosition(
        "Knight-Fork-Q",
        "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        ("f3e5", "c4f7"),
    ),
    TacticalPosition(
        "Queen-Win-Tactic",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        ("f1b5", "f1c4", "d2d4"),
    ),
)


@dataclass(frozen=True)
class TacticalResult:
    """Results of running a tactical test suite on a Player."""

    player_name: str
    solved: int
    total: int
    avg_latency_ms: float

    @property
    def accuracy(self) -> float:
        return self.solved / max(self.total, 1)


def evaluate_tactical_suite(
    player: Player,
    suite: Sequence[TacticalPosition] = BUILTIN_TACTICAL_SUITE,
    limit: SearchLimit | None = None,
) -> TacticalResult:
    """Measure how many tactical positions a player solves and its average move latency."""
    solved = 0
    total_ms = 0.0
    for pos in suite:
        board = chess.Board(pos.fen)
        t0 = time.perf_counter()
        move = player.select_move(board, limit=limit)
        total_ms += (time.perf_counter() - t0) * 1000.0
        if move.uci() in pos.best_moves:
            solved += 1
    return TacticalResult(
        player_name=player.name,
        solved=solved,
        total=len(suite),
        avg_latency_ms=total_ms / max(len(suite), 1),
    )


@dataclass(frozen=True)
class TournamentReport:
    """Round-robin tournament results with Bradley-Terry Elo ratings."""

    ratings: dict[str, EloEstimate]
    matches: list[MatchResult]

    def to_markdown(self) -> str:
        lines = [
            "| Rank | Engine | Elo | 95% CI | Games | Score |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        sorted_players = sorted(
            self.ratings.items(),
            key=lambda kv: kv[1].elo,
            reverse=True,
        )
        for rank, (name, est) in enumerate(sorted_players, start=1):
            lines.append(
                f"| {rank} | {name} | {est.elo:.1f} | +/- {est.error_margin:.1f} | "
                f"{est.games} | {est.score:.1%} |"
            )
        return "\n".join(lines)


def run_tournament(
    players: Sequence[Player],
    match_config: MatchConfig | None = None,
    anchor_player: str | None = None,
    anchor_elo: float = 1500.0,
) -> TournamentReport:
    """Run a round-robin tournament among all players and compute Elo ratings."""
    cfg = match_config or MatchConfig(num_games=4)
    runner = MatchRunner(cfg)
    matches: list[MatchResult] = []
    matchups: list[tuple[str, str, float]] = []

    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            res = runner.run(players[i], players[j])
            matches.append(res)
            for g in res.games:
                if g.result == "1/2-1/2":
                    score_white = 0.5
                elif g.result == "1-0":
                    score_white = 1.0
                else:
                    score_white = 0.0
                matchups.append((g.white, g.black, score_white))

    ratings = estimate_elo_ratings(
        matchups,
        anchor_player=anchor_player,
        anchor_elo=anchor_elo,
    )
    return TournamentReport(ratings=ratings, matches=matches)
