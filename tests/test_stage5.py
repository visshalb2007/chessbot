"""Tests for Stage 5: PUCT MCTS with batched inference and head-to-head comparison."""

from __future__ import annotations

import chess

from chessbot.classical import ClassicalPlayer
from chessbot.match import MatchConfig, MatchRunner
from chessbot.mcts import MCTSPlayer
from chessbot.player import SearchLimit
from chessbot.policy_value_net import PolicyValueResNet


def test_mcts_search_with_policy_distribution() -> None:
    model = PolicyValueResNet(num_blocks=1, channels=16)
    mcts = MCTSPlayer(
        model,
        num_simulations=16,
        batch_size=4,
        dirichlet_eps=0.25,
        device="cpu",
    )
    board = chess.Board()
    move, dist = mcts.search_with_policy(board)
    assert move in board.legal_moves
    assert abs(sum(dist.values()) - 1.0) < 1e-5
    assert all(m in board.legal_moves for m in dist)


def test_mcts_finds_mate_in_one() -> None:
    # Scholar's mate: Qxf7#
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    model = PolicyValueResNet(num_blocks=1, channels=16)
    mcts = MCTSPlayer(model, num_simulations=200, batch_size=1, device="cpu")
    move = mcts.select_move(board)
    assert move == chess.Move.from_uci("h5f7")


def test_mcts_vs_classical_match() -> None:
    model = PolicyValueResNet(num_blocks=1, channels=16)
    mcts = MCTSPlayer(model, name="MCTS-16", num_simulations=16, batch_size=4, device="cpu")
    classical = ClassicalPlayer(name="Classical-d1", default_limit=SearchLimit(depth=1))
    config = MatchConfig(num_games=2, limit=SearchLimit(depth=1, nodes=16), max_plies=40)
    result = MatchRunner(config).run(mcts, classical)
    assert len(result.games) == 2
