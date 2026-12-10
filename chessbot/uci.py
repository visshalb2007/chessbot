"""UCI (Universal Chess Interface) protocol wrapper for any Player."""

from __future__ import annotations

import sys
from typing import TextIO

import chess

from chessbot.player import Player, SearchLimit


def parse_position_command(tokens: list[str]) -> chess.Board:
    """Parse a UCI 'position' command into a chess.Board."""
    if len(tokens) < 2:
        return chess.Board()

    idx = 1
    if tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif tokens[idx] == "fen":
        idx += 1
        fen_parts: list[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_parts.append(tokens[idx])
            idx += 1
        board = chess.Board(" ".join(fen_parts))
    else:
        board = chess.Board()

    if idx < len(tokens) and tokens[idx] == "moves":
        for uci in tokens[idx + 1 :]:
            board.push_uci(uci)

    return board


def parse_go_command(tokens: list[str]) -> SearchLimit:
    """Parse a UCI 'go' command into a SearchLimit."""
    depth: int | None = None
    nodes: int | None = None
    time_sec: float | None = None

    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == "depth" and i + 1 < len(tokens):
            depth = int(tokens[i + 1])
            i += 2
        elif tok == "nodes" and i + 1 < len(tokens):
            nodes = int(tokens[i + 1])
            i += 2
        elif tok == "movetime" and i + 1 < len(tokens):
            time_sec = int(tokens[i + 1]) / 1000.0
            i += 2
        else:
            i += 1

    return SearchLimit(time_sec=time_sec, depth=depth, nodes=nodes)


def run_uci_loop(
    player: Player,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """Run the blocking UCI stdio loop for the given Player."""
    board = chess.Board()

    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            stdout.write(f"id name {player.name}\n")
            stdout.write("id author ChessBot\n")
            stdout.write("uciok\n")
            stdout.flush()
        elif cmd == "isready":
            stdout.write("readyok\n")
            stdout.flush()
        elif cmd == "ucinewgame":
            player.new_game()
            board = chess.Board()
        elif cmd == "position":
            board = parse_position_command(tokens)
        elif cmd == "go":
            limit = parse_go_command(tokens)
            move = player.select_move(board, limit=limit)
            stdout.write(f"bestmove {move.uci()}\n")
            stdout.flush()
        elif cmd == "quit":
            break
