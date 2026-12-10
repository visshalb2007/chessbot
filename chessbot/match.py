"""Engine-vs-engine match runner with alternating colors, opening book, and logging."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import chess
import chess.pgn

from chessbot.elo import EloEstimate, compute_elo_from_wdl
from chessbot.openings import DEFAULT_OPENINGS, Opening
from chessbot.player import Player, SearchLimit


@dataclass(frozen=True)
class MatchConfig:
    """Configuration for an engine-vs-engine match."""

    num_games: int = 20
    limit: SearchLimit = SearchLimit(time_sec=0.05)
    openings: Sequence[Opening] = DEFAULT_OPENINGS
    alternate_colors: bool = True
    max_plies: int = 400
    log_dir: Path | None = None
    save_pgn: bool = False


@dataclass(frozen=True)
class GameRecord:
    """Result metadata for a single completed game."""

    game_index: int
    white: str
    black: str
    opening: str
    result: str
    termination: str
    plies: int
    duration_sec: float


@dataclass(frozen=True)
class MatchResult:
    """Aggregated match statistics and Elo estimate from player_a's perspective."""

    player_a: str
    player_b: str
    wins_a: int
    draws: int
    losses_a: int
    elo_diff: EloEstimate
    games: list[GameRecord]

    def summary(self) -> str:
        total = self.wins_a + self.draws + self.losses_a
        return (
            f"{self.player_a} vs {self.player_b} ({total} games): "
            f"+{self.wins_a} ={self.draws} -{self.losses_a} | "
            f"Score: {self.elo_diff.score:.1%} | "
            f"Elo diff: {self.elo_diff.elo:+.1f} +/- {self.elo_diff.error_margin:.1f} "
            f"(95% CI: [{self.elo_diff.ci_low:+.1f}, {self.elo_diff.ci_high:+.1f}])"
        )


class MatchRunner:
    """Runs automated matches between two Player instances."""

    def __init__(self, config: MatchConfig | None = None) -> None:
        self.config = config or MatchConfig()
        if not self.config.openings:
            raise ValueError("MatchConfig.openings must not be empty.")

    def play_game(
        self,
        white: Player,
        black: Player,
        opening: Opening,
        game_index: int = 0,
    ) -> tuple[GameRecord, chess.pgn.Game]:
        """Play a single game from the given opening and return (record, pgn_game)."""
        board = opening.to_board()
        white.new_game()
        black.new_game()

        pgn_game = chess.pgn.Game()
        pgn_game.headers["Event"] = "ChessBot Match"
        pgn_game.headers["Round"] = str(game_index + 1)
        pgn_game.headers["White"] = white.name
        pgn_game.headers["Black"] = black.name
        pgn_game.headers["Opening"] = opening.name
        if opening.fen != chess.STARTING_FEN:
            pgn_game.setup(opening.fen)

        node: chess.pgn.GameNode = pgn_game
        for uci in opening.moves:
            node = node.add_variation(chess.Move.from_uci(uci))

        start_time = time.perf_counter()
        plies = 0
        termination = "normal"

        while not board.is_game_over(claim_draw=True):
            if plies >= self.config.max_plies:
                termination = "max_plies"
                break

            active_player = white if board.turn == chess.WHITE else black
            move = active_player.select_move(board, self.config.limit)
            if move not in board.legal_moves:
                raise ValueError(
                    f"Player {active_player.name} returned illegal move {move.uci()} "
                    f"in position {board.fen()}"
                )
            board.push(move)
            node = node.add_variation(move)
            plies += 1

        duration = time.perf_counter() - start_time
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            termination = outcome.termination.name.lower()
        else:
            result = "1/2-1/2"

        pgn_game.headers["Result"] = result
        record = GameRecord(
            game_index=game_index,
            white=white.name,
            black=black.name,
            opening=opening.name,
            result=result,
            termination=termination,
            plies=plies,
            duration_sec=round(duration, 4),
        )
        return record, pgn_game

    def run(self, player_a: Player, player_b: Player) -> MatchResult:
        """Play num_games between player_a and player_b and return MatchResult."""
        log_dir = self.config.log_dir
        jsonl_file = None
        pgn_file = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            jsonl_file = (log_dir / "games.jsonl").open("a", encoding="utf-8")
            if self.config.save_pgn:
                pgn_file = (log_dir / "games.pgn").open("a", encoding="utf-8")

        wins_a = 0
        draws = 0
        losses_a = 0
        records: list[GameRecord] = []

        try:
            openings = self.config.openings
            for idx in range(self.config.num_games):
                # Pair games on the same opening when alternating colors.
                opening_idx = (idx // 2) % len(openings) if self.config.alternate_colors else idx % len(openings)
                opening = openings[opening_idx]
                a_is_white = (idx % 2 == 0) if self.config.alternate_colors else True

                white, black = (player_a, player_b) if a_is_white else (player_b, player_a)
                record, pgn_game = self.play_game(white, black, opening, game_index=idx)
                records.append(record)

                if record.result == "1/2-1/2":
                    draws += 1
                elif (record.result == "1-0" and a_is_white) or (record.result == "0-1" and not a_is_white):
                    wins_a += 1
                else:
                    losses_a += 1

                if jsonl_file is not None:
                    jsonl_file.write(json.dumps(asdict(record)) + "\n")
                if pgn_file is not None:
                    print(pgn_game, file=pgn_file, end="\n\n")
        finally:
            if jsonl_file is not None:
                jsonl_file.close()
            if pgn_file is not None:
                pgn_file.close()

        elo_diff = compute_elo_from_wdl(wins_a, draws, losses_a)
        return MatchResult(
            player_a=player_a.name,
            player_b=player_b.name,
            wins_a=wins_a,
            draws=draws,
            losses_a=losses_a,
            elo_diff=elo_diff,
            games=records,
        )
