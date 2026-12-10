"""Tests for Stage 9: UCI protocol wrapper and FastAPI WebSocket server."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient

from chessbot.classical import ClassicalPlayer
from chessbot.player import SearchLimit
from chessbot.server import app
from chessbot.uci import run_uci_loop


def test_uci_loop_commands() -> None:
    player = ClassicalPlayer(name="TestBot", default_limit=SearchLimit(depth=1))
    stdin = io.StringIO("uci\nisready\nposition startpos moves e2e4\ngo depth 1\nquit\n")
    stdout = io.StringIO()
    run_uci_loop(player, stdin=stdin, stdout=stdout)
    out = stdout.getvalue()
    assert "id name TestBot" in out
    assert "uciok" in out
    assert "readyok" in out
    assert "bestmove " in out


def test_fastapi_index_and_websocket() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "ChessBot" in resp.text

    with client.websocket_connect("/ws/testgame") as ws:
        init_state = ws.receive_json()
        assert init_state["turn"] == "w"
        assert "e2e4" in init_state["legal_moves"]

        ws.send_json({"action": "set_difficulty", "difficulty": "easy"})
        diff_state = ws.receive_json()
        assert diff_state["difficulty"] == "easy"

        ws.send_json({"action": "move", "uci": "e2e4"})
        after_move = ws.receive_json()
        # Human played e4, bot replied, so it's White's turn again with 2 moves recorded.
        assert len(after_move["moves"]) == 2
        assert after_move["turn"] == "w"

        ws.send_json({"action": "undo"})
        after_undo = ws.receive_json()
        assert len(after_undo["moves"]) == 0
