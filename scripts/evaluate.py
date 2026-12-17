"""Held-out evaluation: baselines vs PPO, paired statistics, ablations, impact curve, throughput. Writes results/metrics.json + plots."""
import glob, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from oer import _oer, core, ppo

os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(0)
T = core.T_STEPS


def execute(sc, actor, batch=100):
    """Run scenarios with actor(env, k, state) -> shares. Returns IS bps [n] and executed-fraction trajectory [n, T]."""
    n = len(sc["seeds"]); is_bps = np.zeros(n); traj = np.zeros((n, T))
    for lo in range(0, n, batch):
        hi = min(n, lo + batch); env = core.new_env(hi - lo); core.reset(env, sc, lo, hi)
        Q = env.quantity().astype(float); state = actor.start(sc, lo, hi) if hasattr(actor, "start") else None
        for k in range(T):
            env.step(actor(env, k, state))
            traj[lo:hi, k] = 1 - env.remaining() / Q
        is_bps[lo:hi] = env.is_bps()
    return is_bps, traj


class Sched:
    def __init__(self, kind, kappa=0.0): self.kind, self.kappa = kind, kappa
    def start(self, sc, lo, hi):
        if self.kind == "vwap": return np.stack([core.volume_weights(d) for d in sc["day_starts"][lo:hi]])
        w = core.ac_weights(self.kappa) if self.kind == "ac" else np.full(T, 1.0 / T)
        return np.tile(w, (hi - lo, 1))
    def __call__(self, env, k, W):
        return np.round(env.remaining() * W[:, k] / W[:, k:].sum(1)).astype(np.int64)


class Policy:
    def __init__(self, agent): self.agent = agent
    def __call__(self, env, k, _):
        a, _, _ = self.agent.act(env.obs(), greedy=True)
        return ppo.to_shares(env, a)


def boot_ci(d, n=4000):
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b):
    """cost(a) - cost(b) per scenario; negative = a is cheaper."""
    d = a - b
    lo, hi = boot_ci(d)
    return dict(mean_diff_bps=float(d.mean()), ci95=[lo, hi], win_rate=float((d < 0).mean()),
                wilcoxon_p=float(stats.wilcoxon(d).pvalue), rel_pct=float(100 * d.mean() / b.mean()))


# ------------------------------------------------------------------ 1. tune Almgren-Chriss on *training-range* seeds
t0 = time.time()
tune = core.make_scenarios(400, 7 * 10**8, regimes=(0, 1), rng_seed=555)
grid = [0.0, 1, 2, 3, 4, 5, 6, 8]
tune_res = {k: float(core.run_schedule(tune, "ac", kappa_T=k, batch=100).mean()) for k in grid}
kappa = min(tune_res, key=tune_res.get)
print("AC kappa*T tuning (train-range seeds):", {k: round(v, 2) for k, v in tune_res.items()}, "-> best", kappa)

# ------------------------------------------------------------------ 2. held-out test sets (seeds never used in training / validation / tuning)
TESTS = {
    "in_distribution": core.make_scenarios(1000, 10**9, regimes=(0, 1), rng_seed=2024),
    "volatile_stress": core.make_scenarios(1000, 2 * 10**9, regimes=(2,), rng_seed=2025),
    "large_orders": core.make_scenarios(500, 3 * 10**9, regimes=(0, 1), part_range=(0.08, 0.15), rng_seed=2026),
}
strategies = {"TWAP": Sched("twap"), "VWAP": Sched("vwap"), f"AC (kT={kappa:g})": Sched("ac", kappa)}
policies = {os.path.basename(p)[:-4]: Policy(ppo.Agent.load(p)) for p in sorted(glob.glob("results/policies/*.npz"))}

out = dict(ac_tuning=tune_res, ac_kappaT=kappa, tests={}, notional_per_order_usd="~$1M-$10M (Q = 1-15% of expected 30-min volume at $100)")
raw, trajs = {}, {}
for tname, sc in TESTS.items():
    r = {}
    for name, act in {**strategies, **{f"PPO[{k}]": v for k, v in policies.items()}}.items():
        x, tj = execute(sc, act); raw[(tname, name)] = x; trajs[(tname, name)] = tj
        r[name] = core.summarize(x)
    ref_best = min((n for n in strategies), key=lambda n: r[n]["mean"])
    out["tests"][tname] = dict(summary=r, best_baseline=ref_best, paired={})
    for pn in [n for n in r if n.startswith("PPO[")]:
        out["tests"][tname]["paired"][pn] = {b: paired(raw[(tname, pn)], raw[(tname, b)]) for b in strategies}
    print(f"\n== {tname} (n={len(sc['seeds'])}) ==")
    for n, s in r.items(): print(f"  {n:22s} mean {s['mean']:6.2f}  std {s['std']:5.2f}  p95 {s['p95']:6.2f}  cvar95 {s['cvar95']:6.2f}")

# ------------------------------------------------------------------ 3. impact curve, paired against a near-zero order
# Common random numbers: the same market seeds are executed with a negligible order, and that cost is
# subtracted. Exogenous price drift cancels, leaving the agent's own impact (SE ~0.6 bps instead of ~15).
NIMP = 600
base = core.make_scenarios(NIMP, 4 * 10**9, regimes=(0, 1), part_range=(0.0005, 0.0005001), rng_seed=9)
b0 = core.run_schedule(base, "twap", batch=150)
parts = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]; imp, imp_se = [], []
for p in parts:
    sc = core.make_scenarios(NIMP, 4 * 10**9, regimes=(0, 1), part_range=(p, p * 1.0001), rng_seed=9)
    d = core.run_schedule(sc, "twap", batch=150) - b0
    imp.append(float(d.mean())); imp_se.append(float(d.std() / np.sqrt(len(d))))
slope = float(np.polyfit(np.log(parts), np.log(imp), 1)[0])
out["impact"] = dict(participation=parts, paired_impact_bps=imp, se_bps=imp_se, fitted_exponent=slope,
                     note="paired against a 0.05% participation order using common random numbers")
print("\nimpact exponent (paired impact ~ participation^d):", round(slope, 3), [round(v, 2) for v in imp])

# ------------------------------------------------------------------ 4. throughput
s = _oer.MarketSim(); s.reset(1, 1, 3000.0, 300.0); t1 = time.time(); s.advance_to(300 + 3600 * 3); dt = time.time() - t1
ev_s = s.n_events / dt
env = core.new_env(200, nthreads=2); core.reset(env, core.make_scenarios(200, 6 * 10**9), 0, 200)
t1 = time.time(); steps = 0
for k in range(T): env.step(env.remaining() // (T - k)); steps += 200
out["throughput"] = dict(events_per_sec_single_thread=ev_s, env_steps_per_sec_2_threads=steps / (time.time() - t1),
                         simulated_hours_per_sec=3 * 3600 / (3600 * dt) if dt else None)
print("throughput:", {k: round(v, 1) for k, v in out["throughput"].items()})
out["runtime_seconds"] = time.time() - t0
json.dump(out, open("results/metrics.json", "w"), indent=1)

# ------------------------------------------------------------------ 5. plots
main = "PPO[full]" if "full" in policies else None
fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
for a, (tname, sc) in zip(ax, TESTS.items()):
    names = list(strategies) + ([main] if main else [])
    means = [raw[(tname, n)].mean() for n in names]; cis = [boot_ci(raw[(tname, n)]) for n in names]
    err = np.array([[m - c[0], c[1] - m] for m, c in zip(means, cis)]).T
    a.bar(range(len(names)), means, yerr=err, capsize=4, color=["#9aa5b1"] * len(strategies) + ["#d1495b"])
    a.set_xticks(range(len(names))); a.set_xticklabels([n.replace("PPO[full]", "RL agent") for n in names], rotation=20, fontsize=8)
    a.set_title(tname.replace("_", " ")); a.set_ylabel("implementation shortfall (bps), lower = better")
plt.tight_layout(); plt.savefig("results/is_comparison.png", dpi=140); plt.close()

if main:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    tn = "in_distribution"
    for n, c in [("TWAP", "#9aa5b1"), ("VWAP", "#4a6fa5"), (list(strategies)[2], "#2a9d8f"), (main, "#d1495b")]:
        ax[0].plot(np.arange(1, T + 1) * core.DT / 60, trajs[(tn, n)].mean(0), label=n.replace(main, "RL agent"), color=c)
    ax[0].set_xlabel("minutes"); ax[0].set_ylabel("fraction of order executed"); ax[0].legend(fontsize=8); ax[0].set_title("average execution trajectory")
    ax[1].hist([raw[(tn, "TWAP")], raw[(tn, main)]], bins=40, label=["TWAP", "RL agent"], color=["#9aa5b1", "#d1495b"], alpha=0.8)
    ax[1].set_xlabel("implementation shortfall (bps)"); ax[1].legend(); ax[1].set_title("cost distribution (held-out seeds)")
    plt.tight_layout(); plt.savefig("results/trajectory_and_distribution.png", dpi=140); plt.close()
    if os.path.exists("results/train_full.json"):
        h = np.array(json.load(open("results/train_full.json"))["val_curve"])
        plt.figure(figsize=(5.5, 3.6)); plt.plot(h[:, 0], h[:, 1]); plt.xlabel("PPO iteration"); plt.ylabel("validation IS (bps)")
        plt.title("learning curve (validation seeds)"); plt.tight_layout(); plt.savefig("results/learning_curve.png", dpi=140); plt.close()

plt.figure(figsize=(5, 3.6)); plt.loglog(parts, imp, "o-"); plt.xlabel("participation (order / expected volume)"); plt.ylabel("TWAP cost (bps)")
plt.ylabel("impact vs negligible order (bps)"); plt.title(f"simulated market impact, exponent {slope:.2f}"); plt.tight_layout(); plt.savefig("results/impact_curve.png", dpi=140); plt.close()
print("saved results")
