"""Stage 7: Hybrid engine combining opening book, Syzygy tablebases, time management, and learned/classical search."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import chess
import chess.polyglot
import chess.syzygy

from chessbot.classical import ClassicalPlayer
from chessbot.eval import evaluate
from chessbot.match import MatchConfig, MatchResult, MatchRunner
from chessbot.player import Player, SearchLimit


def allocate_move_time(
    board: chess.Board,
    remaining_sec: float,
    increment_sec: float = 0.0,
    moves_to_go: int = 30,
) -> float:
    """Adaptive time management: spend more on critical/tactical positions."""
    base = remaining_sec / max(moves_to_go, 1) + 0.8 * increment_sec
    # Increase budget slightly when in check or when captures are available.
    tactical_factor = 1.0
    if board.is_check():
        tactical_factor += 0.35
    elif any(board.is_capture(m) for m in board.legal_moves):
        tactical_factor += 0.15
    return max(0.01, min(base * tactical_factor, remaining_sec * 0.25))


class HybridPlayer(Player):
    """Combines Polyglot opening book, Syzygy endgame tablebases, and alpha-beta search."""

    def __init__(
        self,
        name: str = "HybridBot",
        eval_fn: Callable[[chess.Board], int] = evaluate,
        default_limit: SearchLimit | None = None,
        book_path: str | Path | None = None,
        syzygy_path: str | Path | None = None,
    ) -> None:
        super().__init__(name)
        self._search = ClassicalPlayer(
            name=name,
            default_limit=default_limit or SearchLimit(depth=4),
            eval_fn=eval_fn,
        )
        self._book_reader = (
            chess.polyglot.open_reader(str(book_path))
            if book_path is not None and Path(book_path).exists()
            else None
        )
        self._syzygy = (
            chess.syzygy.open_tablebase(str(syzygy_path))
            if syzygy_path is not None and Path(syzygy_path).exists()
            else None
        )

    def new_game(self) -> None:
        self._search.new_game()

    def _probe_book(self, board: chess.Board) -> chess.Move | None:
        if self._book_reader is None:
            return None
        try:
            entry = self._book_reader.weighted_choice(board)
            return entry.move
        except IndexError:
            return None

    def _probe_syzygy(self, board: chess.Board) -> chess.Move | None:
        if self._syzygy is None or len(board.piece_map()) > 5:
            return None
        best_move: chess.Move | None = None
        best_wdl = -3
        for move in board.legal_moves:
            board.push(move)
            try:
                # Negate opponent's WDL.
                wdl = -self._syzygy.probe_wdl(board)
                if wdl > best_wdl:
                    best_wdl = wdl
                    best_move = move
            except KeyError:
                pass
            finally:
                board.pop()
        return best_move

    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        book_move = self._probe_book(board)
        if book_move is not None and book_move in board.legal_moves:
            return book_move

        tb_move = self._probe_syzygy(board)
        if tb_move is not None and tb_move in board.legal_moves:
            return tb_move

        return self._search.select_move(board, limit=limit)

    def close(self) -> None:
        if self._book_reader is not None:
            self._book_reader.close()
            self._book_reader = None
        if self._syzygy is not None:
            self._syzygy.close()
            self._syzygy = None


def run_ablation_study(
    variants: dict[str, Player],
    opponent: Player,
    match_config: MatchConfig | None = None,
) -> dict[str, MatchResult]:
    """Benchmark each engine variant against a fixed opponent to isolate component gains."""
    cfg = match_config or MatchConfig(num_games=10)
    runner = MatchRunner(cfg)
    return {name: runner.run(player, opponent) for name, player in variants.items()}
