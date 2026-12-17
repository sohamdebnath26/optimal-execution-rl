"""Scenario generation, execution schedules (baselines) and strategy runner on top of the C++ VecEnv."""
import numpy as np
from . import _oer

T_STEPS, DT = 60, 30.0              # 60 decision steps x 30 s = 30-minute execution window
DAY = 23400.0
ACTION_MULTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0])   # x TWAP slice of the remaining inventory
OBS_DIM = _oer.OBS_DIM
OBS_NAMES = ["time_left", "inventory_left", "spread", "imb_L1", "imb_L5", "liquidity_ratio", "ret_1s", "ret_10s",
             "ret_60s", "vol_60s", "flow_10s", "participation", "season_now", "season_ahead"]

FEATURE_GROUPS = {
    "base": [0, 1, 11],                       # time, inventory, order size
    "book": [2, 3, 4, 5],                     # spread, queue imbalance, liquidity
    "momentum": [6, 7, 8, 9, 10],             # recent returns, volatility, signed flow
    "seasonal": [12, 13],                     # known intraday volume profile
}


def make_scenarios(n, seed0, regimes=(0, 1), part_range=(0.01, 0.08), rng_seed=0):
    """Reproducible execution scenarios. `seed0` selects the market random seeds (disjoint train/test ranges)."""
    rng = np.random.default_rng(rng_seed)
    lo, hi = np.log(part_range[0]), np.log(part_range[1])
    return dict(
        seeds=(seed0 + np.arange(n)).astype(np.uint64),
        regimes=rng.choice(np.array(regimes), size=n).astype(np.int32),
        parts=np.exp(rng.uniform(lo, hi, n)),
        sells=rng.integers(0, 2, n).astype(np.int32),
        day_starts=rng.uniform(300.0, DAY - T_STEPS * DT - 1, n),
    )


def new_env(n, nthreads=2):
    return _oer.VecEnv(n, T_STEPS, DT, 300.0, nthreads)


def reset(env, sc, lo, hi):
    env.reset(sc["seeds"][lo:hi], sc["regimes"][lo:hi], sc["parts"][lo:hi], sc["sells"][lo:hi], sc["day_starts"][lo:hi])


# ---------------------------------------------------------------- baseline schedules
def volume_weights(day_start):
    """Expected per-step volume share from the known intraday seasonality (what a VWAP schedule trades to)."""
    w = np.array([sum(_oer.season(day_start + k * DT + j + 0.5) for j in range(int(DT))) for k in range(T_STEPS)])
    return w / w.sum()


def ac_weights(kappa_T):
    """Almgren-Chriss optimal-liquidation trajectory x_k ~ sinh(kappa (T-t_k)) / sinh(kappa T); returns per-step trade shares."""
    t = np.arange(T_STEPS + 1) / T_STEPS
    if kappa_T < 1e-9:
        x = 1 - t
    else:
        x = np.sinh(kappa_T * (1 - t)) / np.sinh(kappa_T)
    w = x[:-1] - x[1:]
    return w / w.sum()


def schedule_shares(weights, rem, k):
    """Adaptive form of a static schedule: trade this step's share of what is left of the schedule."""
    return np.round(rem * weights[k] / weights[k:].sum()).astype(np.int64)


def run_schedule(sc, kind="twap", kappa_T=0.0, batch=250, nthreads=2):
    """Execute every scenario with a baseline; returns per-episode implementation shortfall (bps, positive = cost)."""
    n = len(sc["seeds"]); out = np.zeros(n)
    for lo in range(0, n, batch):
        hi = min(n, lo + batch); env = new_env(hi - lo, nthreads); reset(env, sc, lo, hi)
        if kind == "vwap":
            W = np.stack([volume_weights(d) for d in sc["day_starts"][lo:hi]])
        else:
            W = np.tile(ac_weights(kappa_T) if kind == "ac" else np.full(T_STEPS, 1.0 / T_STEPS), (hi - lo, 1))
        for k in range(T_STEPS):
            rem = env.remaining()
            tgt = np.round(rem * W[:, k] / W[:, k:].sum(1)).astype(np.int64)
            env.step(tgt)
        out[lo:hi] = env.is_bps()
    return out


def summarize(x):
    x = np.asarray(x)
    return dict(mean=float(x.mean()), std=float(x.std()), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), cvar95=float(x[x >= np.percentile(x, 95)].mean()), n=int(len(x)))
