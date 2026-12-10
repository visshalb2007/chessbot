"""Opening book and opening suite utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess


@dataclass(frozen=True)
class Opening:
    """A starting position defined by an optional FEN and/or a sequence of UCI moves."""

    name: str
    moves: tuple[str, ...] = ()
    fen: str = chess.STARTING_FEN

    def to_board(self) -> chess.Board:
        """Return a Board positioned at the end of this opening."""
        board = chess.Board(self.fen)
        for uci in self.moves:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal opening move {uci!r} in opening {self.name!r}")
            board.push(move)
        return board


DEFAULT_OPENINGS: tuple[Opening, ...] = (
    Opening("Startpos", ()),
    Opening("Ruy Lopez", ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5")),
    Opening("Italian Game", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5")),
    Opening("Sicilian Najdorf", ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6")),
    Opening("Sicilian Dragon", ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6")),
    Opening("French Defense", ("e2e4", "e7e6", "d2d4", "d7d5")),
    Opening("Caro-Kann", ("e2e4", "c7c6", "d2d4", "d7d5")),
    Opening("Queen's Gambit Declined", ("d2d4", "d7d5", "c2c4", "e7e6")),
    Opening("Slav Defense", ("d2d4", "d7d5", "c2c4", "c7c6")),
    Opening("King's Indian Defense", ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7")),
    Opening("Nimzo-Indian Defense", ("d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4")),
    Opening("English Opening", ("c2c4", "e7e5", "b1c3", "g8f6")),
    Opening("Reti Opening", ("g1f3", "d7d5", "c2c4")),
    Opening("Scandinavian Defense", ("e2e4", "d7d5", "e4d5", "d8d5")),
    Opening("Pirc Defense", ("e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6")),
    Opening("Dutch Defense", ("d2d4", "f7f5", "g2g3", "g8f6")),
)


def load_openings(path: str | Path) -> list[Opening]:
    """Load openings from a text file (one FEN or space-separated UCI moves per line)."""
    file_path = Path(path)
    openings: list[Opening] = []
    for idx, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Heuristic: FENs contain '/' characters for ranks.
        if "/" in line:
            board = chess.Board(line)
            openings.append(Opening(name=f"FEN-{idx}", fen=board.fen()))
        else:
            moves = tuple(line.split())
            opening = Opening(name=f"Line-{idx}", moves=moves)
            opening.to_board()  # Validate moves eagerly.
            openings.append(opening)
    return openings
