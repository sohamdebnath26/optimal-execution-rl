# Optimal trade execution with reinforcement learning

Splitting a large order over time so that it costs as little as possible. The agent decides, every 30
seconds, how much of the remaining order to trade, and is measured against the schedules desks
actually use: TWAP, VWAP and Almgren-Chriss.

Everything runs on a limit order book engine written in C++ and driven from Python. On held-out
market seeds the learned policy cuts expected implementation shortfall by **31% against TWAP**
(6.22 → 4.31 bps, 95% CI [−2.93, −0.90], Wilcoxon p = 2.7e−05, n = 1000), reproduced on a second
training seed (3.94 bps). Full tables: **[RESULTS.md](RESULTS.md)**.

<p align="center"><img src="results/is_comparison.png" width="820"></p>

## The problem

Selling 50,000 shares at once walks down the order book and moves the price against you. Selling
slowly reduces that cost but leaves you exposed to the price drifting away while you wait. The cost
of getting this wrong is measured in **implementation shortfall**: the gap between the mid-price when
you decided to trade and the price you actually achieved, in basis points (1 bp = 0.01%). On a
$10M order, 2 bps is $2,000 — per order.

## What is here

| | |
|---|---|
| `src/lob.hpp` | Price–time priority limit order book, integer ticks, O(1) best-price tracking |
| `src/sim.hpp` | Market simulator: Hawkes order flow, transient impact, intraday seasonality |
| `src/env.hpp` | Execution environment and a thread-parallel vectorised wrapper |
| `oer/core.py` | Scenario generation, TWAP / VWAP / Almgren-Chriss schedules |
| `oer/ppo.py` | PPO with GAE, written in numpy with hand-derived gradients (no torch) |
| `oer/lobster.py` | Replay of real LOBSTER-format message files through the same book |
| `scripts/` | `train.py`, `evaluate.py`, `make_report.py` |

```bash
pip install pybind11 numpy scipy matplotlib
python setup.py build_ext --inplace
python -m pytest -q tests                     # 8 tests: book correctness, determinism, replay round-trip
PYTHONPATH=. python scripts/train.py --name full --iters 800     # ~12 min on one CPU core
PYTHONPATH=. python scripts/evaluate.py && python scripts/make_report.py
```

## How the market is modelled

Market orders arrive as a **Hawkes process** (each trade briefly raises the chance of another, which
is what makes real order flow arrive in bursts). Limit orders are placed at a geometrically decaying
depth and cancelled at a constant per-order rate. Volume follows a U-shaped intraday profile, heavy
at the open and into the close.

Prices form from two parts:

- an **exogenous random walk**, the price risk the agent cannot control;
- **transient impact** from aggressive volume, decaying through three exponential components
  (half-lives 10 s / 80 s / 640 s) — an approximation to a power-law propagator.

Quotes left on the wrong side of the resulting efficient price are lifted or hit, which is how a
price move propagates into the book. This is the mechanism that makes the trade-off real: trading
fast concentrates impact, trading slowly lets it decay but leaves you exposed to the random walk.
The calibration lands at a 1.5-tick spread and ~24 bps of volatility per 30-minute window.

Three regimes are defined — calm, normal, and a **volatile regime held out of training entirely** and
used only as a stress test.

## The agent

PPO with a clipped objective and GAE, two hidden layers of 64 units, seven actions ranging from
trading nothing this step to five times the remaining-TWAP slice. Reward is the negative
implementation shortfall of each slice, so the agent optimises expected cost directly. The policy is
initialised near TWAP, so it has to *earn* any improvement over the benchmark.

It sees 14 features in four groups: order size and time remaining, order book state (spread, queue
imbalance, available liquidity), recent returns, volatility and signed order flow, and the intraday
volume profile.

## What the results say

**It works in-distribution, and the edge is timing, not scheduling.** Almgren-Chriss tuning picked
kappa·T = 0 — in this market the best *fixed* schedule is essentially uniform, so the agent cannot
win by front-loading. It wins by choosing *when* to trade within the window.

**The ablations show where the edge comes from.** Removing the momentum and order-flow features
destroys it (6.69 bps, statistically indistinguishable from TWAP); removing order book features
costs about half of it (5.21 bps). Removing the seasonality features changes nothing (4.05 bps) —
those features are not earning their place.

**It does not reliably generalise to the regime it never saw.** In the volatile stress test one
training seed improves significantly and the other does not (p = 0.59). The honest reading is that
the in-distribution result does not transfer, and this is the first thing to fix.

**On large orders the edge shrinks** to about 8% and is only marginally significant.

## Limitations

These are real and worth stating plainly.

1. **Impact scales linearly with order size (measured exponent 0.98), not as the square root that is
   observed in real markets.** This is a property of the model, not a bug in the measurement: a
   linear propagator with linear injection obeys superposition, so metaorder impact is exactly linear
   whatever the decay kernel. Reproducing the square-root law needs a nonlinear or latent-liquidity
   mechanism. The practical consequence is that the simulator likely **overstates the cost of large
   orders**, so the large-order results deserve more scepticism than the in-distribution ones.
2. **The results are from a synthetic market.** The engine replays real LOBSTER-format data
   (`oer/lobster.py`, round-trip tested), but the numbers here come from the simulator, and no claim
   is made that they transfer to a real venue.
3. **The agent only sends market orders.** Real execution uses limit orders and queue position;
   partial cancellations in the replay path lose queue priority.
4. **Volatility is exogenous**, so the agent cannot learn that its own trading changes the volatility
   regime.
5. **Price risk is symmetric by construction**, so about half the measured variance is unavoidable.

## Reproducibility

Market seeds are partitioned so that no test seed is ever trained, validated or tuned on: training
0–51k, validation 5e8, Almgren-Chriss tuning 7e8, impact curve 4e9, and the three test sets at 1e9,
2e9 and 3e9. Baseline kappa is tuned on training-range seeds only. Comparisons are paired on
identical market seeds, with bootstrap confidence intervals and Wilcoxon signed-rank tests.
`RESULTS.md` is generated from `results/metrics.json`, so no number in it is typed by hand.

## CV bullets

> **Optimal trade execution with reinforcement learning** — C++ / Python
> - Built a price–time priority limit order book and Hawkes-process market simulator in C++
>   (5.2M events/sec, 73 hours of simulated market time per wall-clock second) with pybind11 bindings
>   and a thread-parallel vectorised RL environment.
> - Trained a PPO agent (implemented from scratch in numpy, with hand-derived gradients) that cut
>   expected implementation shortfall **31% versus TWAP** (6.22 → 4.31 bps, Wilcoxon p = 2.7e−05)
>   over 1,000 held-out episodes, reproduced across training seeds.
> - Established significance with paired common-random-number comparisons, bootstrap confidence
>   intervals and feature ablations, isolating order-flow and momentum features as the source of the
>   edge; documented that the result does not transfer to an unseen volatile regime.
> - Diagnosed and corrected two failure modes in the market model — per-trade square-root impact that
>   made order splitting self-defeating, and a self-excitation cascade producing 30% price moves —
>   by moving to a multi-timescale transient-impact propagator.
