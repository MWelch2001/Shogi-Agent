# Shogi AI: From Heuristics to Neural Networks

A tiered ablation study of Shogi-playing agents, built in Python under consumer-hardware constraints (a single RTX 2060 with 6 GB VRAM). This was my final-year project for a BSc Computer Science (Games Technology) at Nottingham Trent University.

**The question:** when you can't afford AlphaZero-scale self-play, which parts of a modern game-AI pipeline are actually worth building?

## The agents

Each tier changes one thing from the tier before, so every benchmark isolates one design decision.

| Tier | Agent | What changes |
|------|-------|--------------|
| T0 | Random baseline | Picks uniformly random legal moves |
| T1 | MCTS | UCT search with capture-biased rollouts |
| T2 | MCTS + handcrafted evaluation | Material (including pieces in hand) replaces the fixed 0.5 leaf value |
| T3 | MCTS + search refinements | Dynamic UCT and iterative deepening |
| T4 | MCTS + CNN evaluation | CNN value network trained on ~10,000 YaneuraOu self-play games, blended with material |

## Results

25 games per matchup direction, played from both colours. Games are capped at 300 moves, with a material tiebreaker. Win rates are for the higher tier.

| Matchup | Win rate (higher tier) | Avg material | Avg game length (moves) | Result |
|---------|------------------------|--------------|-------------------------|--------|
| T1 vs T0 | 100% | +136.8 | 168.3 | Confirmed |
| T2 vs T1 | 96% | +133.4 | 296.3 | Confirmed |
| T3 vs T2 | ~76% | +43.8 | 234.6 | Confirmed |
| T4 vs T3 | ~4% | −103.4 | 134.4 | **Not supported** |

T2, T3 and T4 also beat T0 in 100% of games.

### What the results show

- **Structured search alone** beats random play in every game.
- **Handcrafted evaluation gave the biggest single improvement** (96% over pure MCTS).
- **Search refinements helped, but less** (about 76% over T2). T3 also converted far more games to checkmate than T2 did.
- **The neural network lost to the handcrafted agent.** I hypothesised that T4 would beat T3 and the data did not support this. T4 won 2 of 50 games, and both wins were checkmates while behind on material.

### Why the CNN underperformed

- **Limited training data.** Validation loss plateaued at about 0.32, only slightly better than a trivial predictor that outputs 0.5 for every position (roughly 0.35–0.40 on these labels).
- **Label/search mismatch.** The training labels came from alpha-beta engine games (YaneuraOu), but T4 uses MCTS at 120 iterations. Its search cannot reach the depth those labels assume.
- **T4 is not broken.** It beat the random baseline in every game, so the failure is specific to competing against a strong handcrafted agent.

## Benchmark configuration

| Parameter | Value |
|-----------|-------|
| `rollout_depth` (T1–T3) | 5 |
| `max_moves` | 300 |
| `positional_gradient` | 0 (disabled for all benchmarks) |
| `t4_value_alpha` | 0.5 |
| `t4_mat_scale` | 200.0 |
| `t4_rollout_depth` | 0 |

Iteration counts are set per matchup in `config.json` (25 for T1–T3, higher for T4 to account for caching). All parameters live in `config.json`, so runs are reproducible.

## Project structure

| File | Purpose |
|------|---------|
| `MCTS_Base.py` | Shared MCTS base class and piece value table |
| `MCTS_T1.py`, `MCTS_T2.py`, `MCTS_T3.py`, `MCTS_T4.py` | Tier implementations |
| `kif_to_jsonl.py` | Converts YaneuraOu KIF game records to JSONL training data |
| `split_jsonl.py` | Deterministic game-level train/validation split |
| `Train.py` | Trains the CNN evaluation network |
| `Benchmark.py` | Automated head-to-head matchups |
| `Game.py` | GUI for watching or playing games |
| `config.json` | All agent and benchmark parameters |

## Built with

- Python
- [python-shogi](https://github.com/gunyarakun/python-shogi) for rules and legal move generation
- PyTorch for the CNN
- [YaneuraOu](https://github.com/yaneurao/YaneuraOu) for generating self-play training data

## Running it

```bash
# Run the configured benchmark matchups
python Benchmark.py

# Launch the GUI
python Game.py
```

## Limitations and future work

- 25 games per direction is a small sample, so treat the smaller gaps (T3 vs T2) with some caution.
- The most direct next step is a larger self-play dataset (100,000+ games) to test whether T4 improves with more data.
- Further work could compare binary, discounted and engine-score labels, and compare MCTS against alpha-beta with the same handcrafted evaluation.

## Author

Max Welch ([LinkedIn](https://linkedin.com/in/max-welch2001))
