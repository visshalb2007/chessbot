# ChessBot — An Intelligent Chess Bot, Benchmarked Against Existing Engines

A modular, 10-stage chess engine project built from first principles: measurement harness, classical alpha-beta search, supervised value networks (NNUE-style MLP & CNN), dual-head policy/value ResNet, batched PUCT MCTS, self-play reinforcement learning, hybrid book/Syzygy search, formal benchmarking, and a live FastAPI + WebSocket board UI.

---

## Quickstart

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full test suite (all 25 tests across Stages 1-9)
python -m pytest -v

# 3. Play against the bot in your browser
uvicorn chessbot.server:app --reload
# Open http://127.0.0.1:8000

# 4. Run the one-command benchmark tournament
python scripts/run_benchmark.py --games 10 --depth 2
# Optional: include external UCI engines
python scripts/run_benchmark.py --games 20 --depth 3 --stockfish path/to/stockfish.exe
```

---

## Architecture & Stage Map

| Stage | Description | Key Files |
|---|---|---|
| **1. Measurement Harness** | `Player` interface, `UCIPlayer`, `RandomPlayer`, opening suites, match runner, Elo + 95% CI | `chessbot/player.py`, `chessbot/openings.py`, `chessbot/match.py`, `chessbot/elo.py` |
| **2. Classical Search** | Alpha-beta negamax, iterative deepening, quiescence search, Zobrist TT, NMP, LMR, PST + pawn/king eval | `chessbot/classical.py`, `chessbot/eval.py` |
| **3. Learned Evaluation** | `18x8x8` board tensor encoding, `NNUEValueNet` & `CNNValueNet`, `LearnedEvaluator` | `chessbot/encoding.py`, `chessbot/value_net.py`, `chessbot/train_value.py` |
| **4. Policy & Value Net** | AlphaZero 4,672-action move encoding, `PolicyValueResNet`, `PolicyPlayer`, game-split top-1/top-3 eval | `chessbot/move_encoding.py`, `chessbot/policy_value_net.py`, `chessbot/train_policy_value.py` |
| **5. MCTS Integration** | Batched PUCT MCTS with virtual loss, Dirichlet root noise, terminal handling | `chessbot/mcts.py` |
| **6. Self-Play RL** | Replay buffer, temperature schedule, candidate-vs-incumbent gating, reference Elo tracking | `chessbot/self_play.py` |
| **7. Hybridization** | Polyglot opening book, Syzygy endgame tablebases, adaptive time management, ablation runner | `chessbot/hybrid.py` |
| **8. Benchmarking** | Tactical test suites, round-robin Bradley-Terry tournament, Markdown leaderboard | `chessbot/benchmark.py`, `scripts/run_benchmark.py` |
| **9. Human Play** | UCI protocol wrapper, FastAPI + WebSocket server, interactive HTML/JS board UI | `chessbot/uci.py`, `chessbot/server.py`, `chessbot/static/index.html` |

---

## Honest Limitations

- **Python search speed vs. C++ engines:** `ClassicalPlayer` and `MCTSPlayer` are implemented in Python + `python-chess`. Even with PyTorch CUDA inference, node throughput is orders of magnitude lower than Stockfish (C++ bitboards + SIMD NNUE) or Leela Chess Zero (C++ + TensorRT/CUDA).
- **Compute-bound self-play:** Stage 6 provides the complete self-play, replay buffer, and gating pipeline, but reaching grandmaster-level play from self-play requires thousands of GPU-hours. Starting from supervised weights (Stage 4) is essential for practical training budgets.
- **Fair benchmarking:** All comparisons should use fixed opening suites, alternating colors, and honest reporting of Elo with 95% confidence intervals rather than cherry-picked games.

---

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
