# Results

All numbers are produced by `python scripts/evaluate.py` and read directly from `results/metrics.json`.
Cost is **implementation shortfall in basis points** (arrival mid vs achieved price, positive = cost).
Every test set uses market seeds disjoint from training, validation and baseline tuning.

## In-distribution (calm + normal regimes, same distribution as training)

| strategy | mean | median | std | p95 | CVaR95 |
|---|---|---|---|---|---|
| TWAP | **6.22** | 6.00 | 15.59 | 32.09 | 39.78 |
| VWAP | **6.64** | 7.18 | 15.05 | 31.34 | 37.68 |
| AC (kT=0) | **6.25** | 5.96 | 15.49 | 31.65 | 38.59 |
| PPO[full] | **4.31** | 3.74 | 15.84 | 31.02 | 40.02 |
| PPO[full_seed1] | **3.94** | 2.83 | 16.66 | 33.38 | 41.90 |
| PPO[no_book] | **5.21** | 4.38 | 17.44 | 35.15 | 44.75 |
| PPO[no_momentum] | **6.69** | 6.08 | 15.79 | 33.40 | 40.67 |
| PPO[no_seasonal] | **4.05** | 3.44 | 17.06 | 33.66 | 41.99 |

n = 1000 episodes.

Paired comparison (same market seeds; negative = the agent is cheaper):

| agent | vs | diff (bps) | 95% CI | relative | win rate | Wilcoxon p |
|---|---|---|---|---|---|---|
| PPO[full] | TWAP | -1.92 | [-2.93, -0.90] | -30.8% | 0.58 | 2.7e-05 |
| PPO[full] | VWAP | -2.33 | [-3.30, -1.33] | -35.1% | 0.58 | 5.1e-07 |
| PPO[full] | AC (kT=0) | -1.94 | [-2.91, -0.88] | -31.1% | 0.56 | 3.6e-05 |
| PPO[full_seed1] | TWAP | -2.28 | [-3.37, -1.17] | -36.6% | 0.55 | 1.5e-05 |
| PPO[full_seed1] | VWAP | -2.70 | [-3.71, -1.70] | -40.6% | 0.59 | 1.4e-08 |
| PPO[full_seed1] | AC (kT=0) | -2.31 | [-3.39, -1.26] | -36.9% | 0.57 | 8.9e-06 |
| PPO[no_book] | TWAP | -1.01 | [-2.08, +0.08] | -16.2% | 0.53 | 0.065 |
| PPO[no_book] | VWAP | -1.43 | [-2.44, -0.36] | -21.5% | 0.53 | 0.013 |
| PPO[no_book] | AC (kT=0) | -1.04 | [-2.10, +0.03] | -16.6% | 0.52 | 0.069 |
| PPO[no_momentum] | TWAP | +0.47 | [-0.55, +1.43] | +7.5% | 0.50 | 0.57 |
| PPO[no_momentum] | VWAP | +0.05 | [-0.92, +1.02] | +0.8% | 0.50 | 0.91 |
| PPO[no_momentum] | AC (kT=0) | +0.44 | [-0.56, +1.46] | +7.1% | 0.49 | 0.5 |
| PPO[no_seasonal] | TWAP | -2.17 | [-3.20, -1.10] | -34.9% | 0.57 | 5.1e-06 |
| PPO[no_seasonal] | VWAP | -2.59 | [-3.65, -1.52] | -39.0% | 0.57 | 1.2e-07 |
| PPO[no_seasonal] | AC (kT=0) | -2.20 | [-3.26, -1.15] | -35.2% | 0.56 | 3.8e-06 |

## Volatile stress regime (never seen in training)

| strategy | mean | median | std | p95 | CVaR95 |
|---|---|---|---|---|---|
| TWAP | **16.65** | 13.43 | 108.15 | 62.41 | 137.16 |
| VWAP | **15.43** | 13.05 | 109.85 | 61.05 | 138.30 |
| AC (kT=0) | **15.92** | 13.01 | 109.43 | 60.74 | 137.77 |
| PPO[full] | **14.94** | 10.92 | 64.44 | 68.22 | 114.73 |
| PPO[full_seed1] | **12.35** | 10.03 | 70.04 | 62.14 | 114.64 |
| PPO[no_book] | **13.87** | 9.45 | 101.02 | 57.57 | 128.81 |
| PPO[no_momentum] | **35.89** | 38.41 | 44.70 | 87.60 | 106.38 |
| PPO[no_seasonal] | **17.92** | 18.13 | 46.68 | 71.11 | 99.56 |

n = 1000 episodes.

Paired comparison (same market seeds; negative = the agent is cheaper):

| agent | vs | diff (bps) | 95% CI | relative | win rate | Wilcoxon p |
|---|---|---|---|---|---|---|
| PPO[full] | TWAP | -1.72 | [-5.85, +1.23] | -10.3% | 0.52 | 0.59 |
| PPO[full] | VWAP | -0.50 | [-4.59, +2.55] | -3.2% | 0.50 | 0.72 |
| PPO[full] | AC (kT=0) | -0.98 | [-5.09, +2.12] | -6.2% | 0.50 | 0.83 |
| PPO[full_seed1] | TWAP | -4.31 | [-8.02, -1.48] | -25.9% | 0.53 | 0.003 |
| PPO[full_seed1] | VWAP | -3.08 | [-6.51, -0.19] | -20.0% | 0.52 | 0.077 |
| PPO[full_seed1] | AC (kT=0) | -3.57 | [-7.38, -0.81] | -22.4% | 0.54 | 0.014 |
| PPO[no_book] | TWAP | -2.78 | [-4.77, -0.81] | -16.7% | 0.53 | 0.0092 |
| PPO[no_book] | VWAP | -1.56 | [-3.55, +0.40] | -10.1% | 0.50 | 0.14 |
| PPO[no_book] | AC (kT=0) | -2.05 | [-3.98, -0.04] | -12.9% | 0.52 | 0.064 |
| PPO[no_momentum] | TWAP | +19.23 | [+12.69, +23.62] | +115.5% | 0.28 | 8.4e-55 |
| PPO[no_momentum] | VWAP | +20.46 | [+14.02, +25.08] | +132.6% | 0.29 | 2.4e-58 |
| PPO[no_momentum] | AC (kT=0) | +19.97 | [+13.38, +24.36] | +125.5% | 0.27 | 1.4e-58 |
| PPO[no_seasonal] | TWAP | +1.27 | [-4.60, +5.11] | +7.6% | 0.45 | 0.00064 |
| PPO[no_seasonal] | VWAP | +2.49 | [-3.28, +6.39] | +16.1% | 0.43 | 1.1e-05 |
| PPO[no_seasonal] | AC (kT=0) | +2.00 | [-3.63, +5.99] | +12.6% | 0.43 | 8.9e-05 |

## Large orders (8-15% of expected 30-min volume)

| strategy | mean | median | std | p95 | CVaR95 |
|---|---|---|---|---|---|
| TWAP | **18.01** | 17.63 | 14.95 | 43.20 | 50.94 |
| VWAP | **17.81** | 17.66 | 15.37 | 45.06 | 52.78 |
| AC (kT=0) | **18.33** | 17.70 | 14.52 | 44.23 | 51.10 |
| PPO[full] | **16.55** | 15.54 | 14.76 | 42.25 | 50.43 |
| PPO[full_seed1] | **17.38** | 16.83 | 14.04 | 41.09 | 46.22 |
| PPO[no_book] | **21.44** | 21.09 | 16.33 | 47.16 | 54.45 |
| PPO[no_momentum] | **19.66** | 18.36 | 14.40 | 45.69 | 53.07 |
| PPO[no_seasonal] | **15.96** | 16.16 | 14.08 | 38.87 | 45.92 |

n = 500 episodes.

Paired comparison (same market seeds; negative = the agent is cheaper):

| agent | vs | diff (bps) | 95% CI | relative | win rate | Wilcoxon p |
|---|---|---|---|---|---|---|
| PPO[full] | TWAP | -1.46 | [-2.83, -0.05] | -8.1% | 0.52 | 0.036 |
| PPO[full] | VWAP | -1.26 | [-2.68, +0.19] | -7.1% | 0.54 | 0.051 |
| PPO[full] | AC (kT=0) | -1.79 | [-3.11, -0.49] | -9.7% | 0.53 | 0.015 |
| PPO[full_seed1] | TWAP | -0.63 | [-1.90, +0.63] | -3.5% | 0.51 | 0.46 |
| PPO[full_seed1] | VWAP | -0.43 | [-1.80, +0.89] | -2.4% | 0.53 | 0.53 |
| PPO[full_seed1] | AC (kT=0) | -0.95 | [-2.24, +0.30] | -5.2% | 0.51 | 0.27 |
| PPO[no_book] | TWAP | +3.43 | [+1.98, +4.90] | +19.0% | 0.42 | 5.1e-06 |
| PPO[no_book] | VWAP | +3.63 | [+2.16, +5.03] | +20.4% | 0.41 | 9.5e-07 |
| PPO[no_book] | AC (kT=0) | +3.11 | [+1.68, +4.60] | +17.0% | 0.42 | 3.3e-05 |
| PPO[no_momentum] | TWAP | +1.65 | [+0.29, +3.01] | +9.1% | 0.48 | 0.037 |
| PPO[no_momentum] | VWAP | +1.85 | [+0.51, +3.16] | +10.4% | 0.46 | 0.019 |
| PPO[no_momentum] | AC (kT=0) | +1.33 | [-0.01, +2.61] | +7.2% | 0.47 | 0.06 |
| PPO[no_seasonal] | TWAP | -2.06 | [-3.33, -0.75] | -11.4% | 0.58 | 0.00036 |
| PPO[no_seasonal] | VWAP | -1.85 | [-3.17, -0.45] | -10.4% | 0.56 | 0.0066 |
| PPO[no_seasonal] | AC (kT=0) | -2.38 | [-3.68, -1.11] | -13.0% | 0.57 | 0.00015 |

## Market impact of the simulator

Measured with common random numbers: the same market seeds are executed with a negligible order and
that cost subtracted, so exogenous price drift cancels.

| participation | impact (bps) | standard error |
|---|---|---|
| 0.5% | 0.95 | 0.62 |
| 1.0% | 1.18 | 0.64 |
| 2.0% | 3.11 | 0.64 |
| 4.0% | 7.08 | 0.62 |
| 8.0% | 11.89 | 0.63 |
| 16.0% | 23.20 | 0.62 |

Fitted exponent: **0.98** (impact ~ participation^d). See Limitations in the README.

## Engine throughput

- 5.21 M order-book events/second, single thread
- 14879 execution-environment steps/second
- ~73 hours of simulated market time per wall-clock second

Almgren-Chriss tuning selected kappa*T = 0 on training-range seeds: {'0.0': 6.22, '1': 6.61, '2': 6.52, '3': 7.33, '4': 7.95, '5': 8.8, '6': 8.3, '8': 10.14}.
