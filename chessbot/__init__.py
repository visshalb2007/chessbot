"""ChessBot: An intelligent chess bot, benchmarked against existing engines."""

from chessbot.classical import ClassicalPlayer
from chessbot.elo import EloEstimate, compute_elo_from_wdl, estimate_elo_ratings
from chessbot.match import GameRecord, MatchConfig, MatchResult, MatchRunner
from chessbot.openings import DEFAULT_OPENINGS, load_openings
from chessbot.player import Player, RandomPlayer, SearchLimit, UCIPlayer

__all__ = [
    "DEFAULT_OPENINGS",
    "EloEstimate",
    "GameRecord",
    "MatchConfig",
    "MatchResult",
    "MatchRunner",
    "Player",
    "RandomPlayer",
    "SearchLimit",
    "UCIPlayer",
    "compute_elo_from_wdl",
    "estimate_elo_ratings",
    "load_openings",
]
