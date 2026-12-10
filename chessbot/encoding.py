"""Board-to-tensor encodings for neural network evaluation and policy/value models."""

from __future__ import annotations

import chess
import numpy as np

NUM_PLANES = 18

_PIECE_TO_PLANE: dict[tuple[chess.PieceType, chess.Color], int] = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}


def encode_board_planes(board: chess.Board) -> np.ndarray:
    """Encode a chess.Board as an (18, 8, 8) float32 tensor.

    Planes:
      0..5:   White P, N, B, R, Q, K
      6..11:  Black P, N, B, R, Q, K
      12:     Side to move (1.0 if White, 0.0 if Black)
      13..16: Castling rights (WK, WQ, BK, BQ)
      17:     En passant square (1.0 at ep square, else 0.0)
    """
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)

    for sq, piece in board.piece_map().items():
        plane_idx = _PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        rank = chess.square_rank(sq)
        file = chess.square_file(sq)
        planes[plane_idx, rank, file] = 1.0

    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0

    if board.has_kingside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[16, :, :] = 1.0

    if board.ep_square is not None:
        planes[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0

    return planes


def encode_board_flat(board: chess.Board) -> np.ndarray:
    """Encode a chess.Board as a flat float32 feature vector (18 * 64 = 1152) for MLP/NNUE-style nets."""
    return encode_board_planes(board).reshape(-1)
