"""
P2 — MAB Tasks 3 (epsilon-greedy) + 4 (UCB), ZG512 Lab Assignment 1.
Group 10, G = 10.

Runs all 5 P2 configurations (+ a uniform-random baseline for context) for
50,000 rounds each, 5 independent seeds per configuration (seeds 10..14),
on the real fraud dataset. Saves one CSV per config + summary + plots.

Spec followed (DRL_Lab_Assignment_1_Prayogshala.pdf):
- L = (G mod 3) + 3 = 4 amount clusters, quantile-based discretization.
- Arm index = cluster * M + category index; empty arms removed.
- mu_k = fraud / total per arm (hidden from policies; env/eval only).
- CardFraud: reset(), step(action); sample one transaction uniformly WITH
  REPLACEMENT from the chosen arm; reward = fraud label (1/0).
- Q(k) <- Q(k) + (R - Q(k)) / N(k), N(k) including the current pull;
  estimates start at 0, ties broken randomly, fresh estimates each run.
- eps-greedy: eps in {0.01, 0.05, 0.10}; pull each arm once initially.
- UCB: A_t = argmax_k [Q_t(k) + c*sqrt(ln t / N_t(k))], pre-selection
  counts/estimates, t = 1-indexed round number; pull each arm once
  initially; c = 2 and c = 1.0 (see note below).
- Pseudo-regret per round = mu* - mu_{A_t}; cumulative regret = its sum.
- % optimal pulls counts pulls of arms tied at mu* (here only arm 2).

Choice of second UCB constant (decided BEFORE running, from the data-prep
findings): c = 1.0. It halves the exploration bonus relative to the
textbook c = 2, to test whether less exploration does better when most
arms have mu = 0 (34 of 55 valid arms) and rewards are rare (0.39%
overall fraud rate) — exploration pulls are then mostly wasted reward.
"""
import os
import random
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
G = 10
L = (G % 3) + 3            # 4 amount clusters
N_ROUNDS = 50_000
SEEDS = [10, 11, 12, 13, 14]
RESULTS_DIR = os.path.join(HERE, "p2_results")
PLOTS_DIR = os.path.join(HERE, "p2_plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

random.seed(G)
np.random.seed(G)


# ---------------------------------------------------------------- data prep
def load_and_prepare():
    """Load combined CSV, drop personal-info columns, build arms.

    Returns (processed_df, arm_ids, arm_labels, mu, cat_names, cluster_edges).
    arm_ids: sorted valid arm_index values. arm_labels: list of np.uint8
    fraud-label arrays aligned with arm_ids. mu: np.array aligned likewise.
    """
    df = pd.read_csv(os.environ.get("FRAUD_CSV", os.path.join(HERE, "..", "..", "data", "fraudDataset.csv")),
                     index_col=0)
    # Drop personal information before processing (spec section 1).
    keep = ["amt", "category", "is_fraud"]
    df = df[keep].copy()

    # Quantile-based discretization of amt into L clusters.
    df["amount_cluster"] = pd.qcut(df["amt"], q=L, labels=False,
                                   duplicates="drop")
    edges = np.quantile(df["amt"], np.linspace(0, 1, L + 1))

    cats = sorted(df["category"].unique())
    M = len(cats)
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    df["cat_idx"] = df["category"].map(cat_to_idx)
    df["arm_index"] = df["amount_cluster"] * M + df["cat_idx"]

    grouped = df.groupby("arm_index")["is_fraud"]
    counts = grouped.size()
    frauds = grouped.sum()
    arm_ids = np.array(sorted(counts.index))          # empty arms dropped
    mu = (frauds.loc[arm_ids] / counts.loc[arm_ids]).to_numpy(dtype=float)
    arm_labels = [
        df.loc[df["arm_index"] == a, "is_fraud"].to_numpy(dtype=np.uint8)
        for a in arm_ids
    ]
    return df, arm_ids, arm_labels, mu, cats, edges, counts, frauds


# ------------------------------------------------------------- environment
class CardFraud:
    """Stationary bandit env. Sampling with replacement from an arm's
    transaction labels; reward = fraud label (1 fraud, 0 legitimate).
    Owns the estimates Q and counts N, as in the assignment spec."""

    def __init__(self, arm_labels, rng):
        self.arm_labels = arm_labels
        self.K = len(arm_labels)
        self.rng = rng
        self.Q = np.zeros(self.K)
        self.N = np.zeros(self.K, dtype=np.int64)

    def reset(self):
        self.Q = np.zeros(self.K)
        self.N = np.zeros(self.K, dtype=np.int64)
        return None

    def step(self, action):
        labels = self.arm_labels[action]
        r = int(labels[self.rng.integers(len(labels))])
        self.N[action] += 1
        self.Q[action] += (r - self.Q[action]) / self.N[action]
        return r


def argmax_random_tie(values, rng):
    """argmax with ties broken uniformly at random (spec requirement)."""
    m = np.max(values)
    cands = np.flatnonzero(values == m)
    return int(cands[0]) if len(cands) == 1 else int(rng.choice(cands))


# ------------------------------------------------------------- policies
def run_epsilon_greedy(env, eps, n_rounds, rng):
    """Pull each arm once (in arm order), then eps-greedy for the rest."""
    env.reset()
    K = env.K
    actions = np.empty(n_rounds, dtype=np.int64)
    rewards = np.empty(n_rounds, dtype=np.int64)
    for a in range(K):
        actions[a] = a
        rewards[a] = env.step(a)
    for t in range(K, n_rounds):
        if rng.random() < eps:
            a = int(rng.integers(K))
        else:
            a = argmax_random_tie(env.Q, rng)
        actions[t] = a
        rewards[t] = env.step(a)
    return actions, rewards


def run_ucb(env, c, n_rounds, rng):
    """Pull each arm once, then UCB with pre-selection Q/N.

    t = 1-indexed round number of the pull being chosen, so at loop index
    i (i pulls made so far) the bonus uses ln(i + 1).
    """
    env.reset()
    K = env.K
    actions = np.empty(n_rounds, dtype=np.int64)
    rewards = np.empty(n_rounds, dtype=np.int64)
    for a in range(K):
        actions[a] = a
        rewards[a] = env.step(a)
    logt = np.log(np.arange(1, n_rounds + 1, dtype=float))
    for t in range(K, n_rounds):
        bonus = c * np.sqrt(logt[t] / env.N)
        a = argmax_random_tie(env.Q + bonus, rng)
        actions[t] = a
        rewards[t] = env.step(a)
    return actions, rewards


def run_random(env, n_rounds, rng):
    """Uniform-random arm each round (baseline, Task 2 context)."""
    env.reset()
    K = env.K
    actions = rng.integers(0, K, size=n_rounds)
    rewards = np.empty(n_rounds, dtype=np.int64)
    for t in range(n_rounds):
        rewards[t] = env.step(int(actions[t]))
    return actions, rewards


# ------------------------------------------------------------------ driver
def run_config(name, run_fn, mu, mu_star, optimal_pos, arm_ids):
    """Run one config over all seeds; save per-config CSV; return summary."""
    frames, finals = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        env = CardFraud(arm_labels_global, rng)
        actions, rewards = run_fn(env, rng)
        regrets = mu_star - mu[actions]
        cum_r = np.cumsum(rewards)
        cum_reg = np.cumsum(regrets)
        is_opt = np.isin(actions, optimal_pos)
        finals.append({
            "seed": seed,
            "final_reward": int(cum_r[-1]),
            "final_regret": float(cum_reg[-1]),
            "pct_optimal": float(100.0 * is_opt.mean()),
        })
        frames.append(pd.DataFrame({
            "step": np.arange(1, N_ROUNDS + 1),
            "seed": seed,
            "action": arm_ids[actions],
            "reward": rewards,
            "cumulative_reward": cum_r,
            "cumulative_regret": cum_reg,
        }))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(os.path.join(RESULTS_DIR, f"{name}.csv"), index=False)
    f = pd.DataFrame(finals)
    return {
        "config": name,
        "mean_final_reward": f["final_reward"].mean(),
        "std_final_reward": f["final_reward"].std(ddof=1),
        "mean_final_regret": f["final_regret"].mean(),
        "std_final_regret": f["final_regret"].std(ddof=1),
        "mean_pct_optimal": f["pct_optimal"].mean(),
        "std_pct_optimal": f["pct_optimal"].std(ddof=1),
        "per_seed": f,
    }


if __name__ == "__main__":
    t0 = time.time()
    (df, arm_ids, arm_labels_global, mu, cats, edges,
     counts, frauds) = load_and_prepare()
    M = len(cats)
    K = len(arm_ids)
    mu_star = float(mu.max())
    optimal_pos = np.flatnonzero(mu == mu_star)
    print(f"G={G} L={L} M={M} possible arms={L*M} valid arms K={K}")
    print(f"empty arms: {sorted(set(range(L*M)) - set(arm_ids.tolist()))}")
    print(f"cluster edges: {edges}")
    print(f"mu*={mu_star} optimal arm_index={arm_ids[optimal_pos].tolist()}")

    configs = [
        ("eps_greedy_0.01", lambda env, rng: run_epsilon_greedy(env, 0.01, N_ROUNDS, rng)),
        ("eps_greedy_0.05", lambda env, rng: run_epsilon_greedy(env, 0.05, N_ROUNDS, rng)),
        ("eps_greedy_0.10", lambda env, rng: run_epsilon_greedy(env, 0.10, N_ROUNDS, rng)),
        ("ucb_c2.0", lambda env, rng: run_ucb(env, 2.0, N_ROUNDS, rng)),
        ("ucb_c1.0", lambda env, rng: run_ucb(env, 1.0, N_ROUNDS, rng)),
        ("random_baseline", lambda env, rng: run_random(env, N_ROUNDS, rng)),
    ]
    summaries, per_seed_frames = [], []
    for name, fn in configs:
        s = run_config(name, fn, mu, mu_star, optimal_pos, arm_ids)
        summaries.append({k: v for k, v in s.items() if k != "per_seed"})
        ps = s["per_seed"].copy()
        ps.insert(0, "config", name)
        per_seed_frames.append(ps)
        print(f"{name:18s} reward {s['mean_final_reward']:9.1f} ± {s['std_final_reward']:6.1f}  "
              f"regret {s['mean_final_regret']:9.1f} ± {s['std_final_regret']:6.1f}  "
              f"%opt {s['mean_pct_optimal']:6.2f}%")
    summary = pd.DataFrame(summaries)
    summary.to_csv(os.path.join(RESULTS_DIR, "summary_results.csv"), index=False)
    pd.concat(per_seed_frames, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "per_seed_results.csv"), index=False)
    print(f"total runtime: {time.time() - t0:.1f}s")
    print("saved p2_results/*.csv + summary_results.csv")
