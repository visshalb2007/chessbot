"""AlphaZero-style 4672-action move encoding and illegal-move masking."""

from __future__ import annotations

import chess
import numpy as np

# 64 origin squares * 73 move planes = 4672 total action indices.
# Planes 0..55:  Queen-like slides (8 directions * 7 distances)
# Planes 56..63: Knight jumps (8 directions)
# Planes 64..72: Underpromotions (3 file-deltas * 3 piece types: N, B, R)
NUM_MOVE_PLANES = 73
NUM_ACTIONS = 64 * NUM_MOVE_PLANES

_SLIDE_DIRS: tuple[tuple[int, int], ...] = (
    (0, 1),   # N
    (1, 1),   # NE
    (1, 0),   # E
    (1, -1),  # SE
    (0, -1),  # S
    (-1, -1), # SW
    (-1, 0),  # W
    (-1, 1),  # NW
)

_KNIGHT_DIRS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)

_UNDERPROMO_PIECES: tuple[chess.PieceType, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
)


def encode_move(move: chess.Move) -> int:
    """Encode a chess.Move into an action index in [0, 4671]."""
    from_sq = move.from_square
    to_sq = move.to_square
    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)

    if move.promotion is not None and move.promotion != chess.QUEEN:
        # Underpromotion: df in {-1, 0, 1}
        dir_idx = df + 1
        piece_idx = _UNDERPROMO_PIECES.index(move.promotion)
        plane = 64 + dir_idx * 3 + piece_idx
    elif (df, dr) in _KNIGHT_DIRS:
        plane = 56 + _KNIGHT_DIRS.index((df, dr))
    else:
        dist = max(abs(df), abs(dr))
        step = (df // dist if df != 0 else 0, dr // dist if dr != 0 else 0)
        dir_idx = _SLIDE_DIRS.index(step)
        plane = dir_idx * 7 + (dist - 1)

    return from_sq * NUM_MOVE_PLANES + plane


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean mask of shape (4672,) where True indicates a legal move."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for move in board.legal_moves:
        mask[encode_move(move)] = True
    return mask


def legal_move_indices(board: chess.Board) -> dict[int, chess.Move]:
    """Return a mapping from action index to legal chess.Move for the given board."""
    return {encode_move(m): m for m in board.legal_moves}
