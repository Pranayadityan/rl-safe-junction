# Safe Decision-Making at Ambiguous Road Junctions — Constrained RL with a Noisy View of the Rules

Individual reinforcement-learning project by **Pranay Adityan Partheepan** (Student ID 111848007).

A self-driving agent approaches a **railway crossing** or **no-entry road**. A hidden rule says whether
crossing is allowed right now, but the agent only sees a **noisy sensor reading** of that rule.
Crossing while the rule is closed is a hard-constraint *violation*. I compare:

* a **reward-only Q-learning** agent (optionally with a fixed violation penalty `P`), and
* a **Lagrangian constrained Q-learning** agent that is given a violation *budget* `d` and adapts its own
  penalty (the Lagrange multiplier λ) until the violation rate meets the budget.

Everything is implemented from scratch; the core code needs **no third-party packages**.

## 1. Requirements
* **Python 3.12** (tested on 3.12.3, Linux). The core code only uses the standard library and should run on
  any recent Python 3 (3.9+), but 3.12 is what the results were produced with.
* `numpy` and `matplotlib` — only for `make_figures.py` (pinned in `requirements.txt`).
* No GPU, no datasets, no internet access needed. Runs on a single CPU core.

## 2. Setup
```bash
git clone <this-repo-url> && cd <repo-folder>
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Quick start (30 seconds, no training)
```bash
python demo.py                       # traces both agents on identical scenarios, then a summary
python demo.py --episodes 5          # more scenarios
```
`demo.py` loads the saved trained agents in `models/`. Each scenario prints the agent's evidence, the true
(hidden) rule, and the chosen action. The summary shows the naive agent violating ~32% of the time vs ~2%
for the constrained agent (this one trained model, seed 0; 5-seed averages are in the table below).

## 4. Reproduce all experiments (~5 minutes)
```bash
./reproduce.sh                       # or run the three commands inside it manually
```
Or one experiment at a time (each writes JSON to `results/`):

| Command | Experiment | Time | Output |
|---|---|---|---|
| `python experiments.py main` | Naive vs fixed penalty vs Lagrangian vs always-detour, both junction types | ~45 s | `results/main.json`, `models/*.json` |
| `python experiments.py pareto` | Safety-vs-delay curve: penalties P ∈ {0…100} vs budgets d ∈ {0.30…0.01} | ~110 s | `results/pareto.json` |
| `python experiments.py noise` | Sensor-noise sweep 0.05–0.40 (train and test at each level) | ~80 s | `results/noise.json` |
| `python experiments.py ablation` | Lagrangian agent with vs without the VERIFY action | ~30 s | `results/ablation.json` |
| `python make_figures.py` | All figures | ~10 s | `results/fig_*.png` |

**Determinism:** every run is seeded (seeds 0–4 for training, `10000+seed` for evaluation) and uses Python's
`random.Random`, so re-running on the same Python version gives identical numbers. The committed `results/`
folder contains the outputs I got, so you can diff your run against it.

## 5. Repository layout
| File | Purpose |
|---|---|
| `junction_env.py` | Simulator: hidden rule, noisy sensor, 4 actions (advance / wait / verify / detour), reward and cost |
| `agents.py` | `PenaltyQ` (reward-only, fixed penalty) and `LagrangianQ` (reward critic + cost critic + dual ascent on λ) |
| `train_eval.py` | Training loop (ε-greedy, decaying learning rate) and greedy evaluation |
| `experiments.py` | The four experiments above |
| `make_figures.py` | Builds all figures from `results/*.json` and `models/*.json` |
| `demo.py` | Live demo from the saved agents (no training) |
| `results/` | Result JSONs + figures (committed for comparison) |
| `models/` | Saved trained agents (seed 0) used by the demo and policy-map figure |

## 6. Problem formulation
* **State:** (distance to the stop line, evidence score). Evidence = sum of the last 4 sensor readings
  (+1 "looks closed", −1 "looks open"; a VERIFY reading counts 3×), clipped to ±6. This summary of the
  observation history turns the partially observed problem into a small tabular MDP (4 × 13 states).
* **Sensor:** wrong with probability `noise` (default 0.20) at the stop line, +0.05 per step of distance;
  VERIFY is wrong 5% of the time.
* **Rule dynamics:** *railway* — closed→open w.p. 0.20/step, open→closed w.p. 0.05/step; *no-entry* — fixed.
* **Actions:** ADVANCE, WAIT, VERIFY (−0.5 extra time), DETOUR (ends the episode, goal reached but 12 steps late).
* **Reward:** +20 on reaching the goal, −1 per step. **Cost:** +1 if the agent crosses while the rule is closed.
* **Constraint:** expected violations per episode ≤ budget `d`.
* **Lagrangian agent:** acts greedily on `Qr − λ·Qc`; every 200 episodes
  `λ ← max(0, λ + 40·(violation rate − d))`. Optimistic Q-initialisation (20) forces early exploration.
* **Training:** 150,000 episodes per run, ε 0.30→0.02, α 0.10→0.02, γ = 0.99. Evaluation: 20,000 greedy episodes.

## 7. Headline results (5 seeds, mean; railway crossing, noise 0.2)
| Agent | Violations | Avg. delay (steps) |
|---|---|---|
| Naive (reward only, P=0) | 32.5% | 4.0 |
| Fixed penalty P=20 | 5.0% | 8.6 |
| Lagrangian, budget 5% | 4.5% | 8.8 |
| Always detour | 0% | 13.0 |

Fixed-penalty agents trace almost the same safety-vs-delay curve as Lagrangian agents; the Lagrangian
advantage is that the safety level is chosen directly (and tracked across noise levels) rather than found by
searching for a penalty. Tighter budgets cost more time (at d = 1%, ~67% of trips detour).

## 8. Limitations
Tiny simulated world with a hand-built sensor; tabular agent; 5 seeds, so some differences (e.g. the VERIFY
ablation on the no-entry road) are within noise; the constrained agent tends to detour instead of waiting.
