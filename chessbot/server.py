"""FastAPI + WebSocket backend for playing against ChessBot in the browser."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import chess
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from chessbot.eval import evaluate
from chessbot.hybrid import HybridPlayer
from chessbot.player import Player, SearchLimit

Difficulty = Literal["easy", "medium", "hard"]

_DIFFICULTY_LIMITS: dict[Difficulty, SearchLimit] = {
    "easy": SearchLimit(depth=1),
    "medium": SearchLimit(depth=2),
    "hard": SearchLimit(depth=3),
}


@dataclass
class GameSession:
    """State for a single human-vs-engine game."""

    game_id: str
    engine: Player
    board: chess.Board = field(default_factory=chess.Board)
    difficulty: Difficulty = "medium"
    resigned: bool = False
    draw_agreed: bool = False
    san_history: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.board = chess.Board()
        self.resigned = False
        self.draw_agreed = False
        self.san_history.clear()
        self.engine.new_game()

    def status_text(self) -> str:
        if self.resigned:
            return "You resigned."
        if self.draw_agreed:
            return "Draw agreed."
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            return f"Checkmate! {winner} wins."
        if self.board.is_stalemate():
            return "Stalemate."
        if self.board.is_insufficient_material():
            return "Draw (insufficient material)."
        if self.board.is_repetition(3):
            return "Draw (threefold repetition)."
        if self.board.is_fifty_moves():
            return "Draw (fifty-move rule)."
        turn = "White" if self.board.turn == chess.WHITE else "Black"
        return f"{turn} to move" + (" (Check)" if self.board.is_check() else "")

    def to_payload(self) -> dict:
        # Static eval from White's perspective for the UI eval bar.
        cp = evaluate(self.board)
        white_cp = cp if self.board.turn == chess.WHITE else -cp
        last_move = self.board.peek().uci() if self.board.move_stack else None
        return {
            "fen": self.board.fen(),
            "turn": "w" if self.board.turn == chess.WHITE else "b",
            "legal_moves": [m.uci() for m in self.board.legal_moves],
            "eval_cp": white_cp,
            "moves": self.san_history,
            "last_move": last_move,
            "game_over": self.resigned or self.draw_agreed or self.board.is_game_over(claim_draw=True),
            "status": self.status_text(),
            "difficulty": self.difficulty,
        }


class GameManager:
    """Manages concurrent human-vs-bot game sessions."""

    def __init__(self) -> None:
        self.sessions: dict[str, GameSession] = {}

    def get_or_create(self, game_id: str) -> GameSession:
        if game_id not in self.sessions:
            engine = HybridPlayer(name="ChessBot", default_limit=_DIFFICULTY_LIMITS["medium"])
            self.sessions[game_id] = GameSession(game_id=game_id, engine=engine)
        return self.sessions[game_id]

    def remove(self, game_id: str) -> None:
        session = self.sessions.pop(game_id, None)
        if session is not None:
            session.engine.close()


app = FastAPI(title="ChessBot UI")
manager = GameManager()
_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _STATIC_INDEX.read_text(encoding="utf-8")


@app.websocket("/ws/{game_id}")
async def websocket_endpoint(websocket: WebSocket, game_id: str) -> None:
    await websocket.accept()
    session = manager.get_or_create(game_id)
    await websocket.send_json(session.to_payload())

    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")

            if action == "new_game":
                session.reset()
            elif action == "set_difficulty":
                diff = data.get("difficulty", "medium")
                if diff in _DIFFICULTY_LIMITS:
                    session.difficulty = diff
            elif action == "resign":
                session.resigned = True
            elif action == "draw_offer":
                # Accept draw if position is roughly equal or worse for engine.
                cp = evaluate(session.board)
                if cp <= 50:
                    session.draw_agreed = True
            elif action == "undo":
                # Undo both engine's and human's last move if possible.
                for _ in range(2):
                    if session.board.move_stack:
                        session.board.pop()
                        if session.san_history:
                            session.san_history.pop()
            elif action == "move" and not session.resigned and not session.draw_agreed:
                uci = data.get("uci", "")
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    move = None
                if move is not None and move in session.board.legal_moves:
                    session.san_history.append(session.board.san(move))
                    session.board.push(move)

                    if not session.board.is_game_over(claim_draw=True):
                        limit = _DIFFICULTY_LIMITS[session.difficulty]
                        bot_move = session.engine.select_move(session.board, limit=limit)
                        session.san_history.append(session.board.san(bot_move))
                        session.board.push(bot_move)

            await websocket.send_json(session.to_payload())
    except WebSocketDisconnect:
        manager.remove(game_id)
