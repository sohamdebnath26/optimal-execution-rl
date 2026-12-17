import argparse, json, os, time
import numpy as np
from oer import core, ppo

p = argparse.ArgumentParser()
p.add_argument("--name", default="full")
p.add_argument("--groups", default="base,book,momentum,seasonal")
p.add_argument("--iters", type=int, default=600)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--nthreads", type=int, default=2)
a = p.parse_args()
feat = sorted(i for g in a.groups.split(",") for i in core.FEATURE_GROUPS[g])
os.makedirs("results/policies", exist_ok=True)
agent = ppo.Agent(feat, seed=a.seed)
val = core.make_scenarios(400, 5 * 10**8, regimes=(0, 1), rng_seed=777)   # validation seeds (model selection only)
t0 = time.time()
hist = ppo.train(agent, iters=a.iters, seed=a.seed, val_sc=val, nthreads=a.nthreads)
agent.save(f"results/policies/{a.name}.npz")
json.dump(dict(name=a.name, groups=a.groups, features=[core.OBS_NAMES[i] for i in feat], iters=a.iters, seed=a.seed,
               train_seconds=time.time() - t0, val_curve=hist), open(f"results/train_{a.name}.json", "w"), indent=1)
print("done", a.name, round(time.time() - t0, 1), "s")
