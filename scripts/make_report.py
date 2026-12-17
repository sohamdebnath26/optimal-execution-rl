"""Generate RESULTS.md directly from results/metrics.json so no number is transcribed by hand."""
import json
m = json.load(open("results/metrics.json"))
L = []
A = L.append
A("# Results\n")
A("All numbers are produced by `python scripts/evaluate.py` and read directly from `results/metrics.json`.")
A("Cost is **implementation shortfall in basis points** (arrival mid vs achieved price, positive = cost).")
A("Every test set uses market seeds disjoint from training, validation and baseline tuning.\n")
NICE = {"in_distribution": "In-distribution (calm + normal regimes, same distribution as training)",
        "volatile_stress": "Volatile stress regime (never seen in training)",
        "large_orders": "Large orders (8-15% of expected 30-min volume)"}
for t, d in m["tests"].items():
    A(f"## {NICE.get(t, t)}\n")
    A("| strategy | mean | median | std | p95 | CVaR95 |")
    A("|---|---|---|---|---|---|")
    for n, s in d["summary"].items():
        A(f"| {n} | **{s['mean']:.2f}** | {s['median']:.2f} | {s['std']:.2f} | {s['p95']:.2f} | {s['cvar95']:.2f} |")
    A(f"\nn = {list(d['summary'].values())[0]['n']} episodes.\n")
    A("Paired comparison (same market seeds; negative = the agent is cheaper):\n")
    A("| agent | vs | diff (bps) | 95% CI | relative | win rate | Wilcoxon p |")
    A("|---|---|---|---|---|---|---|")
    for pn, cmp in d["paired"].items():
        for b, v in cmp.items():
            A(f"| {pn} | {b} | {v['mean_diff_bps']:+.2f} | [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | "
              f"{v['rel_pct']:+.1f}% | {v['win_rate']:.2f} | {v['wilcoxon_p']:.2g} |")
    A("")
A("## Market impact of the simulator\n")
im = m["impact"]
A("Measured with common random numbers: the same market seeds are executed with a negligible order and")
A("that cost subtracted, so exogenous price drift cancels.\n")
A("| participation | impact (bps) | standard error |")
A("|---|---|---|")
for p, v, se in zip(im["participation"], im["paired_impact_bps"], im["se_bps"]):
    A(f"| {p*100:.1f}% | {v:.2f} | {se:.2f} |")
A(f"\nFitted exponent: **{im['fitted_exponent']:.2f}** (impact ~ participation^d). See Limitations in the README.\n")
A("## Engine throughput\n")
th = m["throughput"]
A(f"- {th['events_per_sec_single_thread']/1e6:.2f} M order-book events/second, single thread")
A(f"- {th['env_steps_per_sec_2_threads']:.0f} execution-environment steps/second")
A(f"- ~{th['simulated_hours_per_sec']:.0f} hours of simulated market time per wall-clock second\n")
A(f"Almgren-Chriss tuning selected kappa*T = {m['ac_kappaT']:g} on training-range seeds: "
  f"{ {k: round(v,2) for k,v in m['ac_tuning'].items()} }.\n")
open("RESULTS.md", "w").write("\n".join(L))
print("wrote RESULTS.md")
