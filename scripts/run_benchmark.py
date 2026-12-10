"""One-command benchmark script for Stage 8."""

from __future__ import annotations

import argparse
from pathlib import Path

from chessbot.benchmark import BUILTIN_TACTICAL_SUITE, evaluate_tactical_suite, run_tournament
from chessbot.classical import ClassicalPlayer
from chessbot.hybrid import HybridPlayer
from chessbot.match import MatchConfig
from chessbot.player import Player, RandomPlayer, SearchLimit, UCIPlayer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChessBot benchmark tournament.")
    parser.add_argument("--games", type=int, default=4, help="Games per pairing.")
    parser.add_argument("--depth", type=int, default=2, help="Search depth for internal engines.")
    parser.add_argument("--stockfish", type=str, default=None, help="Optional path to Stockfish binary.")
    parser.add_argument("--lc0", type=str, default=None, help="Optional path to lc0 binary.")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save Markdown report.")
    args = parser.parse_args()

    limit = SearchLimit(depth=args.depth)
    players: list[Player] = [
        RandomPlayer(name="Random", seed=42),
        ClassicalPlayer(name=f"Classical-d{args.depth}", default_limit=limit),
        HybridPlayer(name=f"Hybrid-d{args.depth}", default_limit=limit),
    ]
    if args.stockfish:
        players.append(UCIPlayer(args.stockfish, name="Stockfish", default_limit=SearchLimit(time_sec=0.05)))
    if args.lc0:
        players.append(UCIPlayer(args.lc0, name="Lc0", default_limit=SearchLimit(time_sec=0.05)))

    try:
        report = run_tournament(
            players,
            match_config=MatchConfig(num_games=args.games, limit=limit, max_plies=150),
            anchor_player="Random",
            anchor_elo=800.0,
        )
        md = "# ChessBot Benchmark Leaderboard\n\n" + report.to_markdown() + "\n\n## Tactical Suite\n"
        for p in players:
            tres = evaluate_tactical_suite(p, BUILTIN_TACTICAL_SUITE, limit=limit)
            md += f"- **{tres.player_name}**: {tres.solved}/{tres.total} ({tres.accuracy:.0%}), avg {tres.avg_latency_ms:.1f} ms/move\n"
        print(md)
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
    finally:
        for p in players:
            p.close()


if __name__ == "__main__":
    main()
