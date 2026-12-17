"""Minimal PPO (clipped objective, GAE) in pure numpy with manual backprop; no deep-learning framework needed."""
import numpy as np
from . import core


class MLP:
    def __init__(self, sizes, rng, last_scale=0.01):
        self.W, self.b = [], []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            gain = last_scale if i == len(sizes) - 2 else np.sqrt(2.0)
            self.W.append(rng.normal(0, 1, (a, c)) * gain / np.sqrt(a))
            self.b.append(np.zeros(c))

    def params(self):
        return self.W + self.b

    def forward(self, x):
        self.acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            self.acts.append(x)
        return x

    def backward(self, dout):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        dz = dout
        for i in reversed(range(len(self.W))):
            gW[i] = self.acts[i].T @ dz
            gb[i] = dz.sum(0)
            if i > 0:
                dz = (dz @ self.W[i].T) * (1 - self.acts[i] ** 2)
        return gW + gb


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads, max_norm=0.5):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        scale = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            g = g * scale
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            p -= self.lr * (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)


class RunningNorm:
    def __init__(self, d):
        self.mean, self.var, self.n = np.zeros(d), np.ones(d), 1e-4

    def update(self, x):
        bm, bv, bn = x.mean(0), x.var(0), len(x)
        d = bm - self.mean; tot = self.n + bn
        self.mean = self.mean + d * bn / tot
        self.var = (self.var * self.n + bv * bn + d ** 2 * self.n * bn / tot) / tot
        self.n = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5, 5)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Agent:
    def __init__(self, feat_idx, seed=0, hidden=64):
        rng = np.random.default_rng(seed)
        self.feat = np.array(feat_idx)
        d = len(feat_idx)
        self.pi = MLP([d, hidden, hidden, len(core.ACTION_MULTS)], rng, 0.01)
        self.vf = MLP([d, hidden, hidden, 1], rng, 1.0)
        self.pi.b[-1][2] = 1.5  # start near TWAP (multiplier 1.0): the agent must *improve* on the benchmark
        self.norm = RunningNorm(d)

    def features(self, obs):
        return self.norm(obs[:, self.feat].astype(np.float64))

    def act(self, obs, rng=None, greedy=False):
        x = self.features(obs)
        p = softmax(self.pi.forward(x))
        if greedy:
            return p.argmax(1), x, p
        a = (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)
        return a, x, p

    def save(self, path):
        np.savez(path, feat=self.feat, mean=self.norm.mean, var=self.norm.var,
                 **{f"pi_W{i}": w for i, w in enumerate(self.pi.W)}, **{f"pi_b{i}": b for i, b in enumerate(self.pi.b)})

    @staticmethod
    def load(path):
        z = np.load(path)
        a = Agent(z["feat"].tolist())
        a.norm.mean, a.norm.var = z["mean"], z["var"]
        for i in range(len(a.pi.W)):
            a.pi.W[i], a.pi.b[i] = z[f"pi_W{i}"], z[f"pi_b{i}"]
        return a


def to_shares(env, a):
    k = env.step_index()
    left = np.maximum(core.T_STEPS - k, 1)
    return np.round(core.ACTION_MULTS[a] * env.remaining() / left).astype(np.int64)


def rollout(env, agent, rng, greedy=False):
    N = env.step_index().shape[0]; T = core.T_STEPS
    X, A, LP, R = [], [], [], np.zeros((T, N))
    for k in range(T):
        a, x, p = agent.act(env.obs(), rng, greedy)
        X.append(x); A.append(a); LP.append(np.log(p[np.arange(N), a] + 1e-12))
        R[k] = env.step(to_shares(env, a))
    return np.stack(X), np.stack(A), np.stack(LP), R


def evaluate(agent, sc, batch=100, nthreads=1):
    """Deterministic (greedy) policy evaluation; returns implementation shortfall in bps per scenario."""
    n = len(sc["seeds"]); out = np.zeros(n)
    for lo in range(0, n, batch):
        hi = min(n, lo + batch); env = core.new_env(hi - lo, nthreads); core.reset(env, sc, lo, hi)
        for k in range(core.T_STEPS):
            a, _, _ = agent.act(env.obs(), greedy=True)
            env.step(to_shares(env, a))
        out[lo:hi] = env.is_bps()
    return out


def train(agent, iters=600, n_env=64, seed=0, lr=5e-4, clip=0.2, ent=0.01, epochs=6, minibatches=8,
          lam=0.95, rscale=0.2, val_sc=None, log=print, train_regimes=(0, 1), train_seed0=0, nthreads=2):
    rng = np.random.default_rng(seed)
    opt_pi, opt_vf = Adam(agent.pi.params(), lr), Adam(agent.vf.params(), lr)
    T = core.T_STEPS; env = core.new_env(n_env, nthreads)
    best, best_state, hist = 1e9, None, []
    for it in range(iters):
        frac = 1 - it / iters
        opt_pi.lr = opt_vf.lr = lr * (0.1 + 0.9 * frac)
        sc = core.make_scenarios(n_env, train_seed0 + it * n_env, regimes=train_regimes, rng_seed=seed * 100003 + it)
        core.reset(env, sc, 0, n_env)
        # update observation statistics from a short pre-pass of the first step only (cheap), then freeze for the rollout
        if it < 5:
            agent.norm.update(env.obs().astype(np.float64)[:, agent.feat])
        X, A, LP, R = rollout(env, agent, rng)
        R = R * rscale
        V = agent.vf.forward(X.reshape(T * n_env, -1)).reshape(T, n_env)
        adv = np.zeros((T, n_env)); last = np.zeros(n_env)
        for k in reversed(range(T)):
            nxt = V[k + 1] if k + 1 < T else 0.0
            delta = R[k] + nxt - V[k]
            last = delta + lam * last
            adv[k] = last
        ret = adv + V
        Xf, Af, LPf, advf, retf = (z.reshape(T * n_env, *z.shape[2:]) for z in (X, A, LP, adv, ret))
        advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        M = len(Xf); mb = M // minibatches
        for _ in range(epochs):
            perm = rng.permutation(M)
            for j in range(minibatches):
                idx = perm[j * mb:(j + 1) * mb]; x, a, olp, ad, rt = Xf[idx], Af[idx], LPf[idx], advf[idx], retf[idx]
                n = len(idx)
                p = softmax(agent.pi.forward(x)); lp = np.log(p[np.arange(n), a] + 1e-12)
                ratio = np.exp(lp - olp)
                unclipped_active = (ratio * ad <= np.clip(ratio, 1 - clip, 1 + clip) * ad)
                onehot = np.zeros_like(p); onehot[np.arange(n), a] = 1
                g_pg = -(ad * ratio * unclipped_active)[:, None] * (onehot - p)
                H = -(p * np.log(p + 1e-12)).sum(1, keepdims=True)
                g_ent = ent * p * (np.log(p + 1e-12) + H)
                opt_pi.step(agent.pi.backward((g_pg + g_ent) / n))
                v = agent.vf.forward(x)[:, 0]
                opt_vf.step(agent.vf.backward(((v - rt) / n)[:, None]), max_norm=1.0)
        if val_sc is not None and (it % 25 == 24 or it == iters - 1):
            v = evaluate(agent, val_sc, nthreads=nthreads).mean()
            hist.append((it + 1, float(v), float(-R.sum(0).mean() / rscale)))
            if v < best:
                best = v
                best_state = ([w.copy() for w in agent.pi.W], [b.copy() for b in agent.pi.b], agent.norm.mean.copy(), agent.norm.var.copy())
            log(f"iter {it+1:4d}  train IS {-R.sum(0).mean()/rscale:6.2f} bps | val IS {v:6.2f} (best {best:6.2f})  ent {float(H.mean()):.2f}")
    if best_state is not None:
        agent.pi.W, agent.pi.b, agent.norm.mean, agent.norm.var = best_state
    return hist
