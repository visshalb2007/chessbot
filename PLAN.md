# Stage-by-Stage Plan: An Intelligent Chess Bot, Benchmarked Against Existing Engines

**Goal:** A bot that plays against human players through a board UI, built on its own learned intelligence and measured honestly against Stockfish, Leela Chess Zero, and other known engines.

---

## Stage 1: Foundations and measurement harness
Build the testing infrastructure before the bot itself, so every later stage can be measured.
- Rules, board state, and move generation via `python-chess`.
- A common `Player` interface so any engine (yours, Stockfish, lc0) is swappable.
- A match runner that plays engine vs. engine with alternating colors, a fixed opening book, and result logging.
- An Elo estimation module with confidence intervals (for example, a BayesElo or Ordo-style calculation).

**Exit criterion:** two engines can play hundreds of games automatically and produce an Elo difference with error bars.

## Stage 2: Classical search engine (the baseline)
- Alpha-beta search with iterative deepening, quiescence search, and a transposition table.
- Move ordering (captures, killer moves, history heuristic), plus null-move pruning and late move reductions.
- A hand-written evaluation (material, piece-square tables, king safety, pawn structure, mobility).

**Exit criterion:** a stable engine whose Elo you have measured. This is your "before" number.

## Stage 3: Learned evaluation (supervised)
- Data: large Lichess game databases, plus positions labeled by Stockfish at fixed depth.
- Encode positions as multi-plane tensors (pieces, side to move, castling, en passant).
- Train a value network to predict evaluation or win probability, then plug it into your search in place of the hand-written evaluation.
- Compare an NNUE-style efficient network against a CNN, since search speed matters as much as accuracy.

**Exit criterion:** the learned-eval engine beats the Stage 2 engine by a statistically significant margin.

## Stage 4: Policy and value network
- Add a policy head that scores candidate moves (AlphaZero-style move encoding with illegal-move masking).
- Use a residual network with two heads, trained on strong-engine games and high-rated human games.
- Evaluate move-prediction accuracy (top-1, top-3) on held-out games, split by game rather than by position.

**Exit criterion:** the raw policy network alone plays at a solid amateur level, and its move ordering measurably speeds up search.

## Stage 5: Monte Carlo Tree Search integration
- PUCT-based MCTS guided by the policy priors and value estimates.
- Batched GPU inference, root noise for exploration, correct terminal handling.
- Build and compare two search styles: alpha-beta with the learned eval, and MCTS with the policy/value net.

**Exit criterion:** a head-to-head comparison showing which search paradigm gets more strength per unit of compute.

## Stage 6: Reinforcement learning through self-play
- Loop: self-play with the current best net, store (position, search visit distribution, result), train a candidate, and promote it only if it beats the incumbent in a gating match.
- Start from the supervised network rather than random weights, so learning begins from competent play.
- Add curriculum and diversity: varied openings, temperature schedules, and a replay buffer spanning several generations.
- Test regularly against the fixed Stage 2 and Stage 3 engines to catch regressions and cycles.

**Exit criterion:** a clear Elo-versus-generation curve that rises and then plateaus.

## Stage 7: Hybridization and refinement
- Combine strengths: search from Stage 2 with the networks from Stages 4 and 6, and tune the balance of depth and network quality.
- Add an opening book, endgame tablebase probing (Syzygy), and time management that spends more on critical positions.
- Ablation studies that isolate what each component contributes (value net, policy net, MCTS, tablebases).

**Exit criterion:** the strongest configuration, with documented evidence of what contributed to it.

## Stage 8: Benchmarking against existing engines
Run this as a formal evaluation, not a few demo games.
- **Opponents:** Stockfish at several fixed levels (`UCI_Elo`, node limits, and full strength), Leela Chess Zero with a standard pretrained network, plus a classic open-source engine such as Fruit or a small Rust/C++ engine for mid-range reference.
- **Fairness:** identical hardware, identical time controls or node budgets, the same opening suite, and alternating colors.
- **Volume:** enough games for tight confidence intervals, with draws counted properly.
- **Metrics:** Elo with error bars, win/draw/loss rates, tactical test-suite scores (for example, Lichess puzzles and the Win At Chess or Bratko-Kopec suites), average centipawn loss against a Stockfish reference, nodes per second, and move latency.
- **Reporting:** a leaderboard of every engine plus a breakdown by game phase (opening, middlegame, endgame).

**Exit criterion:** a reproducible benchmark report showing where your bot ranks and why.

## Stage 9: Play against humans
- **Backend:** FastAPI with WebSockets, one engine instance per game, a game manager for concurrent sessions, and clock handling.
- **Frontend:** an interactive board with move highlights, legal-move hints, an evaluation bar, move list, resign, draw offer, undo, and a difficulty selector (limiting your engine's search or sampling from the policy to produce weaker, human-like play).
- **Live play:** wrap the engine in the UCI protocol and deploy it as a Lichess bot, so real players rate it through rated games. This gives you an independent, public strength measurement.

**Exit criterion:** people can play it in the browser and on Lichess, and the public rating can be compared against your internal benchmark.

## Stage 10: Analysis and documentation
- Write up the architecture, training curves, ablations, and benchmark results.
- Include an honest limitations section (compute-bound strength, where it loses to Stockfish and lc0, and why).
- Package it reproducibly: a README, pinned dependencies, a one-command benchmark script, and saved model checkpoints.

---

## What keeps this credible
- **Measure everything against fixed references,** never only against itself.
- **Report honestly.** If Stockfish with NNUE outperforms it, say so and show the gap. The value is in the learned components and the rigorous comparison.
- **Keep ablations.** Showing what each learned component adds is stronger evidence of intelligence than a single Elo number.
