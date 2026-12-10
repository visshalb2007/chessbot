"""Classical alpha-beta search engine (Stage 2 baseline)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable

import chess
import chess.polyglot

from chessbot.eval import PIECE_VALUES, evaluate
from chessbot.player import Player, SearchLimit

MATE_SCORE = 30000
INF = 100000


class _TTFlag(IntEnum):
    EXACT = 0
    LOWER = 1
    UPPER = 2


@dataclass
class _TTEntry:
    key: int
    depth: int
    flag: _TTFlag
    score: int
    best_move: chess.Move | None


class _SearchTimeout(Exception):
    """Raised when the time or node budget is exhausted."""


class ClassicalPlayer(Player):
    """Alpha-beta negamax engine with iterative deepening, TT, Q-search, NMP, and LMR."""

    def __init__(
        self,
        name: str = "ClassicalBot",
        default_limit: SearchLimit | None = None,
        eval_fn: Callable[[chess.Board], int] = evaluate,
        tt_size: int = 1 << 16,
    ) -> None:
        super().__init__(name)
        self._default_limit = default_limit or SearchLimit(depth=4)
        self._eval_fn = eval_fn
        self._tt_mask = tt_size - 1
        self._tt: list[_TTEntry | None] = [None] * tt_size
        self._killers: list[list[chess.Move | None]] = [[None, None] for _ in range(128)]
        self._history: dict[tuple[int, int], int] = {}
        self._nodes = 0
        self._node_limit: int | None = None
        self._deadline: float | None = None

    def new_game(self) -> None:
        self._tt = [None] * len(self._tt)
        self._killers = [[None, None] for _ in range(128)]
        self._history.clear()

    def _check_limits(self) -> None:
        self._nodes += 1
        if self._node_limit is not None and self._nodes >= self._node_limit:
            raise _SearchTimeout()
        if self._deadline is not None and (self._nodes & 1023) == 0:
            if time.perf_counter() >= self._deadline:
                raise _SearchTimeout()

    def _score_move(
        self,
        board: chess.Board,
        move: chess.Move,
        tt_move: chess.Move | None,
        ply: int,
    ) -> int:
        if move == tt_move:
            return 10_000_000
        if board.is_capture(move):
            victim = board.piece_type_at(move.to_square)
            attacker = board.piece_type_at(move.from_square)
            v_val = PIECE_VALUES.get(victim, 100) if victim else 100  # en passant
            a_val = PIECE_VALUES.get(attacker, 100) if attacker else 100
            return 1_000_000 + v_val * 10 - a_val
        if move.promotion is not None:
            return 900_000 + PIECE_VALUES.get(move.promotion, 0)
        if ply < len(self._killers):
            if move == self._killers[ply][0]:
                return 800_000
            if move == self._killers[ply][1]:
                return 700_000
        return self._history.get((move.from_square, move.to_square), 0)

    def _order_moves(
        self,
        board: chess.Board,
        moves: list[chess.Move],
        tt_move: chess.Move | None,
        ply: int,
    ) -> list[chess.Move]:
        return sorted(
            moves,
            key=lambda m: self._score_move(board, m, tt_move, ply),
            reverse=True,
        )

    def _quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int) -> int:
        self._check_limits()
        if board.is_repetition(2) or board.is_fifty_moves():
            return 0

        stand_pat = self._eval_fn(board)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        # Search captures and promotions.
        tactical_moves = [
            m for m in board.legal_moves
            if board.is_capture(m) or m.promotion is not None
        ]
        for move in self._order_moves(board, tactical_moves, None, ply):
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _has_non_pawn_material(self, board: chess.Board, color: chess.Color) -> bool:
        return bool(
            board.pieces(chess.KNIGHT, color)
            or board.pieces(chess.BISHOP, color)
            or board.pieces(chess.ROOK, color)
            or board.pieces(chess.QUEEN, color)
        )

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool = True,
    ) -> int:
        self._check_limits()

        if ply > 0 and (board.is_repetition(2) or board.is_fifty_moves() or board.is_insufficient_material()):
            return 0

        key = chess.polyglot.zobrist_hash(board)
        tt_entry = self._tt[key & self._tt_mask]
        tt_move: chess.Move | None = None
        if tt_entry is not None and tt_entry.key == key:
            tt_move = tt_entry.best_move
            if tt_entry.depth >= depth and ply > 0:
                if tt_entry.flag == _TTFlag.EXACT:
                    return tt_entry.score
                if tt_entry.flag == _TTFlag.LOWER:
                    alpha = max(alpha, tt_entry.score)
                elif tt_entry.flag == _TTFlag.UPPER:
                    beta = min(beta, tt_entry.score)
                if alpha >= beta:
                    return tt_entry.score

        in_check = board.is_check()
        if in_check:
            depth += 1

        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply)

        # Null-move pruning.
        if (
            allow_null
            and not in_check
            and depth >= 3
            and ply > 0
            and self._has_non_pawn_material(board, board.turn)
        ):
            board.push(chess.Move.null())
            r = 2 + (depth // 6)
            null_score = -self._negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, allow_null=False)
            board.pop()
            if null_score >= beta:
                return beta

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return -MATE_SCORE + ply if in_check else 0

        ordered = self._order_moves(board, legal_moves, tt_move, ply)
        orig_alpha = alpha
        best_score = -INF
        best_move = ordered[0]

        for idx, move in enumerate(ordered):
            is_quiet = not board.is_capture(move) and move.promotion is None
            board.push(move)

            # Late Move Reductions (LMR).
            if idx >= 3 and depth >= 3 and is_quiet and not in_check and not board.is_check():
                reduction = 1 if idx < 8 else 2
                score = -self._negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1)
                if score > alpha:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)

            board.pop()

            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if is_quiet and ply < len(self._killers):
                    if self._killers[ply][0] != move:
                        self._killers[ply][1] = self._killers[ply][0]
                        self._killers[ply][0] = move
                    hist_key = (move.from_square, move.to_square)
                    self._history[hist_key] = self._history.get(hist_key, 0) + depth * depth
                break

        flag = _TTFlag.EXACT
        if best_score <= orig_alpha:
            flag = _TTFlag.UPPER
        elif best_score >= beta:
            flag = _TTFlag.LOWER

        self._tt[key & self._tt_mask] = _TTEntry(
            key=key,
            depth=depth,
            flag=flag,
            score=best_score,
            best_move=best_move,
        )
        return best_score

    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available in the current position.")
        if len(legal_moves) == 1:
            return legal_moves[0]

        eff = limit or self._default_limit
        max_depth = eff.depth if eff.depth is not None else 64
        self._nodes = 0
        self._node_limit = eff.nodes
        self._deadline = (time.perf_counter() + eff.time_sec) if eff.time_sec is not None else None

        best_move = legal_moves[0]
        search_board = board.copy(stack=False)
        for depth in range(1, max_depth + 1):
            try:
                self._negamax(search_board, depth, -INF, INF, 0)
                key = chess.polyglot.zobrist_hash(search_board)
                entry = self._tt[key & self._tt_mask]
                if entry is not None and entry.key == key and entry.best_move in legal_moves:
                    best_move = entry.best_move
            except _SearchTimeout:
                break

        return best_move
