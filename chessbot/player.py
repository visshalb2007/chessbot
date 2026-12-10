"""Common Player interface and built-in player implementations."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import chess
import chess.engine


@dataclass(frozen=True)
class SearchLimit:
    """Resource budget for a single move."""

    time_sec: float | None = None
    depth: int | None = None
    nodes: int | None = None

    def to_uci_limit(self) -> chess.engine.Limit:
        return chess.engine.Limit(
            time=self.time_sec,
            depth=self.depth,
            nodes=self.nodes,
        )


class Player(ABC):
    """Abstract interface for any chess engine or agent."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        """Choose a legal move for the given board position."""

    def new_game(self) -> None:
        """Notify the player that a new game is starting."""

    def close(self) -> None:
        """Release any underlying resources (subprocesses, GPU memory, etc.)."""

    def __enter__(self) -> Player:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class RandomPlayer(Player):
    """Uniformly random legal-move player for sanity checks and baseline testing."""

    def __init__(self, name: str = "RandomPlayer", seed: int | None = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available in the current position.")
        return self._rng.choice(legal_moves)


class UCIPlayer(Player):
    """Wrapper around any UCI-compatible chess engine (Stockfish, lc0, etc.)."""

    def __init__(
        self,
        command: str | list[str],
        name: str | None = None,
        options: dict[str, Any] | None = None,
        default_limit: SearchLimit | None = None,
    ) -> None:
        cmd_list = [command] if isinstance(command, str) else list(command)
        self._engine = chess.engine.SimpleEngine.popen_uci(cmd_list)
        resolved_name = name or self._engine.id.get("name", cmd_list[0])
        super().__init__(resolved_name)
        self._default_limit = default_limit or SearchLimit(time_sec=0.1)
        if options:
            self._engine.configure(options)

    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        effective_limit = (limit or self._default_limit).to_uci_limit()
        result = self._engine.play(board, effective_limit)
        if result.move is None:
            raise RuntimeError(f"UCI engine {self.name} returned no move.")
        return result.move

    def close(self) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None  # type: ignore[assignment]
