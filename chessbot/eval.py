"""Hand-written classical chess evaluation (centipawns, from side-to-move perspective)."""

from __future__ import annotations

import chess

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Piece-square tables from White's perspective (a1=0 .. h8=63).
# For Black, we mirror the square vertically (chess.square_mirror(sq)).
PAWN_PST: tuple[int, ...] = (
    0,  0,  0,  0,  0,  0,  0,  0,
    5, 10, 10,-20,-20, 10, 10,  5,
    5, -5,-10,  0,  0,-10, -5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5,  5, 10, 25, 25, 10,  5,  5,
   10, 10, 20, 30, 30, 20, 10, 10,
   50, 50, 50, 50, 50, 50, 50, 50,
    0,  0,  0,  0,  0,  0,  0,  0,
)

KNIGHT_PST: tuple[int, ...] = (
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
)

BISHOP_PST: tuple[int, ...] = (
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
)

ROOK_PST: tuple[int, ...] = (
     0,  0,  0,  5,  5,  0,  0,  0,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     5, 10, 10, 10, 10, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
)

QUEEN_PST: tuple[int, ...] = (
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -10,  5,  5,  5,  5,  5,  0,-10,
     0,  0,  5,  5,  5,  5,  0, -5,
    -5,  0,  5,  5,  5,  5,  0, -5,
   -10,  0,  5,  5,  5,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
)

KING_MG_PST: tuple[int, ...] = (
    20, 30, 10,  0,  0, 10, 30, 20,
    20, 20,  0,  0,  0,  0, 20, 20,
   -10,-20,-20,-20,-20,-20,-20,-10,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
)

KING_EG_PST: tuple[int, ...] = (
   -50,-30,-30,-30,-30,-30,-30,-50,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -50,-40,-30,-20,-20,-30,-40,-50,
)

_PSTS: dict[chess.PieceType, tuple[int, ...]] = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
}


def _pawn_structure_score(board: chess.Board, color: chess.Color) -> int:
    """Evaluate doubled, isolated, and passed pawns for one side."""
    pawns = board.pieces(chess.PAWN, color)
    opp_pawns = board.pieces(chess.PAWN, not color)
    score = 0

    file_counts = [0] * 8
    for sq in pawns:
        file_counts[chess.square_file(sq)] += 1

    # Doubled pawns penalty.
    for count in file_counts:
        if count > 1:
            score -= 15 * (count - 1)

    for sq in pawns:
        f = chess.square_file(sq)
        r = chess.square_rank(sq)

        # Isolated pawn penalty.
        has_neighbor = (f > 0 and file_counts[f - 1] > 0) or (f < 7 and file_counts[f + 1] > 0)
        if not has_neighbor:
            score -= 15

        # Passed pawn bonus.
        is_passed = True
        for opp_sq in opp_pawns:
            of = chess.square_file(opp_sq)
            if abs(of - f) <= 1:
                orank = chess.square_rank(opp_sq)
                if (color == chess.WHITE and orank > r) or (color == chess.BLACK and orank < r):
                    is_passed = False
                    break
        if is_passed:
            advance = r if color == chess.WHITE else (7 - r)
            score += 10 + 8 * advance

    return score


def _king_safety_score(board: chess.Board, color: chess.Color, is_endgame: bool) -> int:
    """Evaluate pawn shield in front of the king during middlegame."""
    if is_endgame:
        return 0
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    shield_rank = kr + 1 if color == chess.WHITE else kr - 1
    if not (0 <= shield_rank <= 7):
        return 0

    pawns = board.pieces(chess.PAWN, color)
    shield = 0
    for df in (-1, 0, 1):
        nf = kf + df
        if 0 <= nf <= 7:
            sq = chess.square(nf, shield_rank)
            if sq in pawns:
                shield += 12
    return shield


def _mobility_score(board: chess.Board, color: chess.Color) -> int:
    """Lightweight pseudo-mobility for knights and bishops."""
    score = 0
    for piece_type, weight in ((chess.KNIGHT, 4), (chess.BISHOP, 3)):
        for sq in board.pieces(piece_type, color):
            score += weight * len(board.attacks(sq))
    return score


def evaluate(board: chess.Board) -> int:
    """Return static evaluation in centipawns from the side-to-move's perspective."""
    if board.is_checkmate():
        return -30000
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    white_score = 0
    black_score = 0
    non_pawn_material = 0

    for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        val = PIECE_VALUES[piece_type]
        pst = _PSTS[piece_type]
        for sq in board.pieces(piece_type, chess.WHITE):
            white_score += val + pst[sq]
            if piece_type != chess.PAWN:
                non_pawn_material += val
        for sq in board.pieces(piece_type, chess.BLACK):
            black_score += val + pst[chess.square_mirror(sq)]
            if piece_type != chess.PAWN:
                non_pawn_material += val

    is_endgame = non_pawn_material <= 2600
    king_pst = KING_EG_PST if is_endgame else KING_MG_PST

    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    if wk is not None:
        white_score += king_pst[wk]
    if bk is not None:
        black_score += king_pst[chess.square_mirror(bk)]

    white_score += _pawn_structure_score(board, chess.WHITE)
    black_score += _pawn_structure_score(board, chess.BLACK)

    white_score += _king_safety_score(board, chess.WHITE, is_endgame)
    black_score += _king_safety_score(board, chess.BLACK, is_endgame)

    white_score += _mobility_score(board, chess.WHITE)
    black_score += _mobility_score(board, chess.BLACK)

    # Bishop pair bonus.
    if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
        white_score += 30
    if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
        black_score += 30

    diff = white_score - black_score
    return diff if board.turn == chess.WHITE else -diff
