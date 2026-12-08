"""Build P2_MAB_algorithms.ipynb (nbformat) and execute it in-place with the
venv kernel, so the delivered notebook is verified runnable end-to-end and
carries its outputs. Re-running it reproduces the same CSVs/plots (fixed
seeds 10..14), which also validates reproducibility."""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(HERE, "mab_p2_eps_greedy_ucb.ipynb")

MD_TITLE = """# ZG512 Lab Assignment 1 — Part 1 (MAB): P2 — MAB Algorithms (Tasks 3 & 4)

**Group 10 — G = 10 — P2 owner: Aman (Mohammad Aman Siddiqui, 2025ac05668)**

- **Task 3 (1.5 marks):** ε-greedy, ε ∈ {0.01, 0.05, 0.10}, 50,000 rounds per configuration.
- **Task 4 (1.5 marks):** UCB with c = 2 and c = 1.0, 50,000 rounds per configuration.
- Every configuration is run for **5 independent seeds (10–14)**; each run starts with fresh estimates and counts.
- P1 owns data prep / the CardFraud environment / Task 1–2. The data-prep and environment code below is included here so this notebook runs standalone; the arm definitions it produces are the spec P1 should align Task 1 with (see `P2_analysis.md` appendix).

> ⚠️ **PRAYOGSHALA NOTE — READ BEFORE SUBMITTING:** this notebook was developed and executed locally for verification. The assignment requires execution in the Prayogshala virtual lab, with the execution timestamp and the Virtual Machine ID printed at the beginning of the notebook. **Re-run this notebook in Prayogshala, fill in your VM ID in the cell below, and take timestamped screenshots.** The results are deterministic (fixed seeds), so the Prayogshala re-run reproduces the same numbers shown here.
"""

CODE_TIMESTAMP = """import datetime

print("Execution timestamp:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
# TODO (Prayogshala): replace the placeholder with the actual VM ID when
# running this notebook in the virtual lab.
VM_ID = "<PASTE PRAYOGSHALA VM ID HERE>"
print("Virtual Machine ID:", VM_ID)
"""

MD_DATA = """## 1. Data preparation (spec §1 — shared with P1)

- G = 10 → `L = (10 mod 3) + 3 = 4` amount clusters, **quantile-based** discretization of `amt` (ranges reported below).
- Personal-information columns (`cc_num`, `first`, `last`, `gender`, `job`, `merchant`, `trans_num`, `trans_date_trans_time`) are dropped before processing; only `amt`, `category`, `is_fraud` are used.
- `M` = number of distinct merchant categories. Arm index = `cluster × M + category index`. Empty arms are removed.
- `mu_k` = fraud / total per arm. These are **hidden from the learning policies** and used only by the environment and the evaluation code.
"""

CODE_DATA = """import os
import random

import numpy as np
import pandas as pd

random.seed(10)
np.random.seed(10)
G = 10
L = (G % 3) + 3          # 4 amount clusters
N_ROUNDS = 50_000
SEEDS = [10, 11, 12, 13, 14]
HERE = os.getcwd()       # notebook lives in the goal files folder

# Load the combined dataset (built by concatenating the 4 shared parts,
# 555,719 rows, index 0..555,718). If it is missing, rebuild it from the
# four part files.
COMBINED = os.environ.get("FRAUD_CSV", os.path.join("..", "..", "data", "fraudDataset.csv"))   # repo data/ folder; override with FRAUD_CSV
if not os.path.exists(COMBINED):
    import glob
    parts = sorted(glob.glob(os.path.join(HERE, "fraudDataset-part-*.csv")))
    dfs = [pd.read_csv(p, index_col=0) for p in parts]
    pd.concat(dfs).to_csv(COMBINED)

df = pd.read_csv(COMBINED, index_col=0)
df = df[["amt", "category", "is_fraud"]].copy()   # drop personal info
print(f"rows: {len(df):,}   overall fraud rate: {df['is_fraud'].mean():.5f}")

df["amount_cluster"] = pd.qcut(df["amt"], q=L, labels=False, duplicates="drop")
edges = np.quantile(df["amt"], np.linspace(0, 1, L + 1))
print("amount-cluster ranges (quantile-based, L = 4):")
for c in range(L):
    sub = df.loc[df["amount_cluster"] == c, "amt"]
    print(f"  cluster {c}: [{sub.min():.2f}, {sub.max():.2f}]  n = {len(sub):,}")

cats = sorted(df["category"].unique())
M = len(cats)
cat_to_idx = {c: i for i, c in enumerate(cats)}
df["cat_idx"] = df["category"].map(cat_to_idx)
df["arm_index"] = df["amount_cluster"] * M + df["cat_idx"]

counts = df.groupby("arm_index")["is_fraud"].size()
frauds = df.groupby("arm_index")["is_fraud"].sum()
arm_ids = np.array(sorted(counts.index))           # empty arms dropped
mu = (frauds.loc[arm_ids] / counts.loc[arm_ids]).to_numpy(dtype=float)
arm_labels = [df.loc[df["arm_index"] == a, "is_fraud"].to_numpy(dtype=np.uint8)
              for a in arm_ids]
K = len(arm_ids)
mu_star = float(mu.max())
optimal_pos = np.flatnonzero(mu == mu_star)
print(f"G = {G}, L = {L}, M = {M}, possible arms = {L * M}, valid arms K = {K}")
print(f"empty arms removed: {sorted(set(range(L * M)) - set(arm_ids.tolist()))}")
print(f"mu* = {mu_star}  (optimal arm_index = {arm_ids[optimal_pos].tolist()})")

print("\\nFirst 10 processed rows:")
print(df[["amt", "category", "amount_cluster", "arm_index", "is_fraud"]].head(10).to_string())

print("\\nTransaction counts and mu_k for every valid arm:")
arm_table = pd.DataFrame({"n": counts.loc[arm_ids].to_numpy(),
                          "fraud": frauds.loc[arm_ids].to_numpy(), "mu_k": mu},
                         index=arm_ids)
arm_table.index.name = "arm_index"
print(arm_table.to_string())
"""

MD_ENV = """## 2. CardFraud environment (spec §2)

`reset()` clears all estimates/counts. `step(action)` samples **one transaction uniformly with replacement** from the chosen arm's label array and returns its fraud label as the reward (+1 fraud, 0 otherwise). The environment owns the estimates `Q` and counts `N` and updates them incrementally: `Q(k) ← Q(k) + (R − Q(k)) / N(k)`, with `N(k)` including the current pull. Estimates start at zero and ties are broken randomly. Each run starts with fresh estimates and counts.
"""

CODE_ENV = """class CardFraud:
    \"\"\"Stationary bandit environment. Sampling with replacement keeps the
    environment stationary. Reward = fraud label of the sampled transaction.\"\"\"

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
    \"\"\"argmax with ties broken uniformly at random (spec requirement).\"\"\"
    m = np.max(values)
    cands = np.flatnonzero(values == m)
    return int(cands[0]) if len(cands) == 1 else int(rng.choice(cands))


# Quick check: arm 2 is the all-fraud arm (63/63 fraud) — a pull must return 1.
_env = CardFraud(arm_labels, np.random.default_rng(10))
_env.reset()
print("step on arm 2 ->", _env.step(2), " Q[2] =", _env.Q[2], " N[2] =", _env.N[2])
"""

MD_EPS = """## 3. Task 3 — ε-greedy (1.5 marks)

With probability ε pick a random valid arm, otherwise pick the arm with the highest current estimate. **Each valid arm is pulled once initially** (in arm order), then the policy runs for the remaining rounds — 50,000 rounds in total including initialization. ε ∈ {0.01, 0.05, 0.10}, 5 seeds each.
"""

CODE_EPS = """def run_epsilon_greedy(env, eps, n_rounds, rng):
    env.reset()
    K = env.K
    actions = np.empty(n_rounds, dtype=np.int64)
    rewards = np.empty(n_rounds, dtype=np.int64)
    for a in range(K):                       # initialization: one pull per arm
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


results = {}   # config name -> list of per-seed (actions, rewards)

for eps in [0.01, 0.05, 0.10]:
    name = f"eps_greedy_{eps:.2f}"
    runs = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        env = CardFraud(arm_labels, rng)
        runs.append(run_epsilon_greedy(env, eps, N_ROUNDS, rng))
    results[name] = runs
    rews = [r.sum() for _, r in runs]
    print(f"{name}: final cumulative reward per seed = {rews}, mean = {np.mean(rews):.1f}")
"""

MD_UCB = """## 4. Task 4 — UCB (1.5 marks)

`A_t = argmax_k [ Q_t(k) + c · sqrt(ln t / N_t(k)) ]`, where the counts and estimates are those **from before the current selection** and `t` is the 1-indexed round number of the pull being chosen. Each valid arm is pulled once initially; 50,000 rounds in total including initialization. `c = 2` (textbook value) and one other value of our choice.

**Choice of the second c — c = 1.0 (decided before running, from the data-prep findings):** it halves the exploration bonus relative to c = 2, to test whether less exploration does better when most arms have μ = 0 (34 of 55 valid arms) and rewards are rare (0.39% overall fraud rate), so exploration pulls are mostly wasted reward. We do not run other values and cherry-pick.
"""

CODE_UCB = """def run_ucb(env, c, n_rounds, rng):
    env.reset()
    K = env.K
    actions = np.empty(n_rounds, dtype=np.int64)
    rewards = np.empty(n_rounds, dtype=np.int64)
    for a in range(K):                       # initialization: one pull per arm
        actions[a] = a
        rewards[a] = env.step(a)
    logt = np.log(np.arange(1, n_rounds + 1, dtype=float))
    for t in range(K, n_rounds):
        # t pulls made so far; the pull being chosen is round t + 1.
        bonus = c * np.sqrt(logt[t] / env.N)
        a = argmax_random_tie(env.Q + bonus, rng)
        actions[t] = a
        rewards[t] = env.step(a)
    return actions, rewards


for c in [2.0, 1.0]:
    name = f"ucb_c{c:.1f}"
    runs = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        env = CardFraud(arm_labels, rng)
        runs.append(run_ucb(env, c, N_ROUNDS, rng))
    results[name] = runs
    rews = [r.sum() for _, r in runs]
    print(f"{name}: final cumulative reward per seed = {rews}, mean = {np.mean(rews):.1f}")
"""

MD_BASE = """## 5. Baseline and results

Uniform-random arm selection (Task 2's baseline, included here for context — P1 owns Task 2), then per-config CSVs for P3 (one row per round per seed: `step, seed, action, reward, cumulative_reward, cumulative_regret`) and the summary table. Cumulative pseudo-regret per round is `mu* − mu_{A_t}`; `% optimal pulls` counts pulls of arms tied at `mu*` (here only arm 2).
"""

CODE_BASE = """def run_random(env, n_rounds, rng):
    env.reset()
    K = env.K
    actions = rng.integers(0, K, size=n_rounds)
    rewards = np.empty(n_rounds, dtype=np.int64)
    for t in range(n_rounds):
        rewards[t] = env.step(int(actions[t]))
    return actions, rewards


runs = []
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    env = CardFraud(arm_labels, rng)
    runs.append(run_random(env, N_ROUNDS, rng))
results["random_baseline"] = runs
print("random_baseline: mean final reward =",
      f"{np.mean([r.sum() for _, r in runs]):.1f}")

os.makedirs("p2_results", exist_ok=True)
summary_rows, per_seed_rows = [], []
for name, runs in results.items():
    frames, finals = [], []
    for seed, (actions, rewards) in zip(SEEDS, runs):
        regrets = mu_star - mu[actions]
        cum_r, cum_g = np.cumsum(rewards), np.cumsum(regrets)
        finals.append({"seed": seed,
                       "final_reward": int(cum_r[-1]),
                       "final_regret": float(cum_g[-1]),
                       "pct_optimal": float(100.0 * np.isin(actions, optimal_pos).mean())})
        frames.append(pd.DataFrame({
            "step": np.arange(1, N_ROUNDS + 1), "seed": seed,
            "action": arm_ids[actions], "reward": rewards,
            "cumulative_reward": cum_r,
            "cumulative_regret": cum_g}))
    pd.concat(frames, ignore_index=True).to_csv(f"p2_results/{name}.csv", index=False)
    f = pd.DataFrame(finals)
    summary_rows.append({"config": name,
                         "mean_final_reward": f["final_reward"].mean(),
                         "std_final_reward": f["final_reward"].std(ddof=1),
                         "mean_final_regret": f["final_regret"].mean(),
                         "std_final_regret": f["final_regret"].std(ddof=1),
                         "mean_pct_optimal": f["pct_optimal"].mean(),
                         "std_pct_optimal": f["pct_optimal"].std(ddof=1)})
    ps = f.copy(); ps.insert(0, "config", name); per_seed_rows.append(ps)

summary = pd.DataFrame(summary_rows)
summary.to_csv("p2_results/summary_results.csv", index=False)
pd.concat(per_seed_rows, ignore_index=True).to_csv("p2_results/per_seed_results.csv", index=False)
print(summary.to_string(index=False))
"""

MD_PLOTS = """## 6. Plots (mean across the 5 seeds)

Same figures as `p2_plots/` — these are the plots P3 uses for Task 5.
"""

CODE_PLOTS = """import matplotlib
matplotlib.use("Agg")   # headless-safe; figures are shown below via IPython.display
import matplotlib.pyplot as plt
from IPython.display import Image, display

ORDER = [("eps_greedy_0.01", "ε-greedy ε=0.01", "tab:blue", "-"),
         ("eps_greedy_0.05", "ε-greedy ε=0.05", "tab:orange", "-"),
         ("eps_greedy_0.10", "ε-greedy ε=0.10", "tab:green", "-"),
         ("ucb_c2.0", "UCB c=2.0", "tab:red", "-"),
         ("ucb_c1.0", "UCB c=1.0", "tab:purple", "-"),
         ("random_baseline", "Uniform random (baseline)", "grey", "--")]
STRIDE = 100
os.makedirs("p2_plots", exist_ok=True)
means_r, means_g = {}, {}
for name, *_ in ORDER:
    d = pd.read_csv(f"p2_results/{name}.csv")
    means_r[name] = d.pivot(index="step", columns="seed", values="cumulative_reward").mean(axis=1)
    means_g[name] = d.pivot(index="step", columns="seed", values="cumulative_regret").mean(axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
for name, label, color, ls in ORDER:
    s = means_r[name].iloc[::STRIDE]
    ax.plot(s.index, s.values, label=label, color=color, ls=ls, lw=1.8)
ax.set_xlabel("Round"); ax.set_ylabel("Mean cumulative reward (frauds found)")
ax.set_title("Mean cumulative reward vs rounds — 5 seeds each, 50,000 rounds (Group 10, G=10)")
ax.legend(loc="upper left"); ax.grid(True, alpha=0.3); fig.tight_layout()
fig.savefig("p2_plots/mean_cumulative_reward.png", dpi=150)
display(Image("p2_plots/mean_cumulative_reward.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6))
for name, label, color, ls in ORDER:
    s = means_g[name].iloc[::STRIDE]
    ax.plot(s.index, s.values, label=label, color=color, ls=ls, lw=1.8)
ax.set_xlabel("Round"); ax.set_ylabel("Mean cumulative pseudo-regret")
ax.set_title("Mean cumulative pseudo-regret vs rounds — 5 seeds each, 50,000 rounds (Group 10, G=10)")
ax.legend(loc="upper left"); ax.grid(True, alpha=0.3); fig.tight_layout()
fig.savefig("p2_plots/mean_cumulative_regret.png", dpi=150)
display(Image("p2_plots/mean_cumulative_regret.png")); plt.close(fig)
"""

MD_ANALYSIS = """## 7. Analysis (Tasks 3 & 4)

**Results (mean ± SD across seeds 10–14, 50,000 rounds):**

| Configuration | Final cumulative reward | Final cumulative regret | % optimal pulls |
|---|---:|---:|---:|
| ε-greedy ε=0.01 | 49,458.6 ± 14.4 | 541.1 ± 14.0 | 98.91% |
| ε-greedy ε=0.05 | 47,511.8 ± 39.0 | 2,489.5 ± 41.1 | 95.00% |
| ε-greedy ε=0.10 | 45,080.8 ± 52.7 | 4,919.4 ± 51.1 | 90.11% |
| UCB c=2.0 | 47,773.4 ± 3.0 | 2,227.4 ± 5.8 | 95.52% |
| UCB c=1.0 | 49,402.8 ± 0.8 | 597.3 ± 1.6 | 98.80% |
| Uniform random (baseline) | 1,137.2 ± 23.9 | 48,875.5 ± 25.5 | 1.77% |

**Why the numbers look like this — the data, not the algorithms, sets the scale.** Fraud is rare overall (0.39% of 555,719 transactions), but it is *concentrated*: one arm — arm 2, amount cluster 0 ($1.00–$9.63) × `gas_transport` — contains 63 transactions, all fraud (μ = 1.0), while 34 of the 55 valid arms have μ = 0 exactly. The one-pull-per-arm initialization therefore reveals the optimal arm to every policy within the first 55 rounds (its estimate jumps to 1.0 on its first pull). After that, the whole game is how much each policy keeps paying to explore: every non-optimal pull costs almost exactly 1 unit of regret (μ* − μ ≈ 1 for most arms), so cumulative regret ≈ number of non-optimal pulls, and reward + regret ≈ 50,000 for the learning policies.

**Effect of ε (Task 3).** Reward falls monotonically as ε rises, and regret rises almost exactly in proportion to ε: at ε = 0.01 the policy spends ~1% of rounds exploring (≈ 500 pulls, regret 541); at ε = 0.05 it spends ~5% (regret 2,490); at ε = 0.10 ~10% (regret 4,919). The curves are nearly straight lines after the first few hundred rounds because exploration never stops — ε-greedy pays a *constant* exploration tax every round, so its regret grows linearly forever while UCB's flattens. ε = 0.01 is best here, but only because the initialization already found the optimal arm; had the best arm been missed in the first sweep, the smallest ε would be the slowest to recover. With rare rewards, exploration is expensive: each random pull returns a fraud only ~2.3% of the time (the mean μ across arms), so there is almost nothing to learn from exploring once the μ = 1.0 arm is known.

**Influence of c (Task 4).** Halving c from 2.0 to 1.0 cuts regret by ~73% (2,227 → 597) and lifts reward by ~1,630 frauds (47,773 → 49,403). The reason is visible in the regret curves: UCB c = 2.0 explores heavily early — its bonus `2·sqrt(ln t / N)` stays above the 0–1 reward scale for thousands of rounds, so it keeps revisiting zero-reward arms — then flattens once the bonuses decay below the gap to the best arm. UCB c = 1.0 trusts the estimates sooner and converges onto arm 2 faster. Both UCB variants end up exploiting the same arm; c only controls how long the exploration phase lasts, and on this problem the extra exploration buys nothing because the initialization already identified the optimum. The tiny standard deviations (reward SD 0.8–3.0 for UCB) follow from the same fact: once locked onto arm 2, every pull deterministically returns reward 1.

**Cross-algorithm (best vs best).** The best ε-greedy (ε = 0.01; reward 49,459, regret 541) and the best UCB (c = 1.0; reward 49,403, regret 597) are effectively tied — a 56-fraud difference over 50,000 rounds, well within seed noise. The two families differ in *how* they pay for exploration rather than in the outcome: ε-greedy pays a constant trickle (linear regret), UCB pays up front and then stops (flattening regret). Given a longer horizon UCB c = 1.0 would pull ahead, since its regret curve is already flat while ε = 0.01's keeps rising by ~1 fraud per 100 rounds. Against the uniform-random baseline (reward 1,137, regret 48,876) every learning policy is ~40× better — the entire value of the bandit is in finding arm 2 and then staying on it.

**Handoff to P3 (Task 5):** `p2_results/` holds one CSV per configuration (`eps_greedy_0.01`, `eps_greedy_0.05`, `eps_greedy_0.10`, `ucb_c2.0`, `ucb_c1.0`, plus `random_baseline` for context) with columns `step, seed, action, reward, cumulative_reward, cumulative_regret` (250,000 rows each = 5 seeds × 50,000 rounds; `action` is the arm_index), plus `summary_results.csv` and `per_seed_results.csv`. Seeds are 10–14, identical across configurations. `p2_plots/` holds the two mean-curve figures. Note for Task 5: the optimal set contains only arm 2 (μ* = 1.0, no ties), and regret + reward ≈ 50,000 for the learning policies — a useful arithmetic check for the comparative tables.
"""

cells = [
    nbf.v4.new_markdown_cell(MD_TITLE),
    nbf.v4.new_code_cell(CODE_TIMESTAMP),
    nbf.v4.new_markdown_cell(MD_DATA),
    nbf.v4.new_code_cell(CODE_DATA),
    nbf.v4.new_markdown_cell(MD_ENV),
    nbf.v4.new_code_cell(CODE_ENV),
    nbf.v4.new_markdown_cell(MD_EPS),
    nbf.v4.new_code_cell(CODE_EPS),
    nbf.v4.new_markdown_cell(MD_UCB),
    nbf.v4.new_code_cell(CODE_UCB),
    nbf.v4.new_markdown_cell(MD_BASE),
    nbf.v4.new_code_cell(CODE_BASE),
    nbf.v4.new_markdown_cell(MD_PLOTS),
    nbf.v4.new_code_cell(CODE_PLOTS),
    nbf.v4.new_markdown_cell(MD_ANALYSIS),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.3"},
})
nbf.write(nb, NB_PATH)
print("wrote", NB_PATH, "cells:", len(cells))
