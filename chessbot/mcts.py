"""PUCT-based Monte Carlo Tree Search with batched neural-network inference."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chessbot.encoding import encode_board_planes
from chessbot.move_encoding import legal_move_indices
from chessbot.player import Player, SearchLimit
from chessbot.policy_value_net import PolicyValueResNet


@dataclass
class MCTSNode:
    """A node in the MCTS search tree."""

    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[chess.Move, MCTSNode] = field(default_factory=dict)
    is_expanded: bool = False

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTSPlayer(Player):
    """PUCT MCTS player guided by a PolicyValueResNet."""

    def __init__(
        self,
        model: PolicyValueResNet,
        name: str = "MCTSBot",
        c_puct: float = 1.5,
        num_simulations: int = 100,
        batch_size: int = 8,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.0,
        temperature: float = 0.0,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(name)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.batch_size = max(1, batch_size)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.temperature = temperature

    def _terminal_value(self, board: chess.Board) -> float | None:
        """Return value from side-to-move perspective if terminal, else None."""
        if board.is_checkmate():
            return -1.0
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_repetition(3)
            or board.is_fifty_moves()
        ):
            return 0.0
        return None

    @torch.inference_mode()
    def _evaluate_batch(
        self,
        boards: list[chess.Board],
    ) -> list[tuple[dict[chess.Move, float], float]]:
        """Run batched policy+value inference for a list of non-terminal boards."""
        if not boards:
            return []
        stacked = np.stack([encode_board_planes(b) for b in boards], axis=0)
        tensor = torch.from_numpy(stacked).to(self.device)
        logits_batch, values_batch = self.model(tensor)
        logits_batch = logits_batch.cpu()
        values_batch = values_batch.cpu()

        results: list[tuple[dict[chess.Move, float], float]] = []
        for i, board in enumerate(boards):
            idx_to_move = legal_move_indices(board)
            legal_indices = list(idx_to_move.keys())
            legal_logits = logits_batch[i, legal_indices]
            probs = F.softmax(legal_logits, dim=0).numpy()
            priors = {
                idx_to_move[idx]: float(p)
                for idx, p in zip(legal_indices, probs)
            }
            results.append((priors, float(values_batch[i].item())))
        return results

    def _select_child(self, node: MCTSNode) -> tuple[chess.Move, MCTSNode]:
        sqrt_n = math.sqrt(max(node.visit_count, 1))
        best_score = -float("inf")
        best_move = None
        best_child = None

        for move, child in node.children.items():
            # Child value is from opponent's perspective, so negate it.
            q = -child.q_value
            u = self.c_puct * child.prior * sqrt_n / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _expand_node(self, node: MCTSNode, priors: dict[chess.Move, float]) -> None:
        for move, prior in priors.items():
            node.children[move] = MCTSNode(prior=prior)
        node.is_expanded = True

    def _backpropagate(self, path: list[MCTSNode], leaf_value: float) -> None:
        val = leaf_value
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += val
            val = -val

    def search_with_policy(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> tuple[chess.Move, dict[chess.Move, float]]:
        """Run MCTS and return (selected_move, visit_distribution)."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available in the current position.")
        if len(legal_moves) == 1:
            return legal_moves[0], {legal_moves[0]: 1.0}

        root = MCTSNode()
        priors, root_val = self._evaluate_batch([board])[0]
        if self.dirichlet_eps > 0.0 and len(priors) > 1:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(priors))
            for (m, p), n in zip(list(priors.items()), noise):
                priors[m] = (1.0 - self.dirichlet_eps) * p + self.dirichlet_eps * float(n)
        self._expand_node(root, priors)
        root.visit_count = 1
        root.value_sum = root_val

        max_sims = (
            limit.nodes
            if (limit is not None and limit.nodes is not None)
            else self.num_simulations
        )
        deadline = (
            time.perf_counter() + limit.time_sec
            if (limit is not None and limit.time_sec is not None)
            else None
        )

        sims_done = 0
        while sims_done < max_sims:
            if deadline is not None and time.perf_counter() >= deadline:
                break

            wave_size = min(self.batch_size, max_sims - sims_done)
            pending_evals: list[tuple[list[MCTSNode], chess.Board]] = []

            for _ in range(wave_size):
                sim_board = board.copy(stack=False)
                node = root
                path = [root]

                while node.is_expanded and node.children:
                    move, child = self._select_child(node)
                    sim_board.push(move)
                    path.append(child)
                    node = child

                term_val = self._terminal_value(sim_board)
                if term_val is not None:
                    self._backpropagate(path, term_val)
                else:
                    # Apply virtual loss so parallel leaves in the batch diversify.
                    for n_in_path in path:
                        n_in_path.visit_count += 1
                        n_in_path.value_sum -= 1.0
                    pending_evals.append((path, sim_board))

            if pending_evals:
                eval_results = self._evaluate_batch([b for _, b in pending_evals])
                for (path, _), (leaf_priors, leaf_val) in zip(pending_evals, eval_results):
                    # Undo virtual loss before normal backpropagation.
                    for n_in_path in path:
                        n_in_path.visit_count -= 1
                        n_in_path.value_sum += 1.0
                    leaf_node = path[-1]
                    if not leaf_node.is_expanded:
                        self._expand_node(leaf_node, leaf_priors)
                    self._backpropagate(path, leaf_val)

            sims_done += wave_size

        total_visits = sum(c.visit_count for c in root.children.values())
        if total_visits == 0:
            uniform = 1.0 / len(legal_moves)
            return legal_moves[0], {m: uniform for m in legal_moves}

        visit_dist = {
            m: c.visit_count / total_visits for m, c in root.children.items()
        }

        if self.temperature <= 0.0:
            best_move = max(root.children.items(), key=lambda kv: kv[1].visit_count)[0]
        else:
            moves = list(visit_dist.keys())
            weights = np.array([visit_dist[m] ** (1.0 / self.temperature) for m in moves])
            weights /= weights.sum()
            best_move = moves[int(np.random.choice(len(moves), p=weights))]

        return best_move, visit_dist

    def select_move(
        self,
        board: chess.Board,
        limit: SearchLimit | None = None,
    ) -> chess.Move:
        move, _ = self.search_with_policy(board, limit=limit)
        return move
