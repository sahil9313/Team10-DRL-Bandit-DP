# ZG512 Lab Assignment 1 — P2: MAB Algorithms (Tasks 3 & 4) — Analysis

**Group 10 — G = 10 — P2 owner: Aman (Mohammad Aman Siddiqui, 2025ac05668)**
**MAB Tasks 3 (ε-greedy, 1.5 marks) + Task 4 (UCB, 1.5 marks)**
**Built 2026-12-05. A1 closes Sat 12 Dec 2026. Companion files: `P2_MAB_algorithms.ipynb` (executed, 0 errors), `p2_run_experiments.py`, `p2_results/`, `p2_plots/`, `fraud_dataset_combined.csv`.**

---

## 1. Method and parameters

**Data.** The four shared parts were concatenated into `fraud_dataset_combined.csv`: **555,719 rows**, index 0–555,718 continuous, no missing values. Personal-information columns (`cc_num`, `first`, `last`, `gender`, `job`, `merchant`, `trans_num`, `trans_date_trans_time`) were dropped before processing; only `amt`, `category`, `is_fraud` were used. Overall fraud rate: **0.386%** (2,145 frauds).

**Arm construction (spec §1).** `G = 10` → `L = (10 mod 3) + 3 = 4` amount clusters, **quantile-based** discretization of `amt` (chosen over K-means because it guarantees near-equal cluster sizes; ranges below). `M = 14` distinct merchant categories (alphabetical index 0–13: entertainment, food_dining, gas_transport, grocery_net, grocery_pos, health_fitness, home, kids_pets, misc_net, misc_pos, personal_care, shopping_net, shopping_pos, travel). Arm index = `cluster × M + category index`; empty arms removed. `μ_k` = fraud / total per arm, hidden from the policies and used only by the environment and evaluation code.

| Amount cluster | amt range (USD) | n |
|---|---|---:|
| 0 | [1.00, 9.63] | 139,027 |
| 1 | (9.63, 47.29] | 138,836 |
| 2 | (47.29, 83.01] | 138,952 |
| 3 | (83.01, 22,768.11] | 138,904 |

Possible arms `L × M = 56`; **valid arms K = 55** (arm 4 — cluster 0 × `grocery_pos` — is empty: no in-store grocery transaction under $9.64). `μ* = 1.0`, optimal set = **{arm 2} only** (no ties).

**Environment (spec §2).** `CardFraud` with `reset()` / `step(action)`. Each round samples one transaction **uniformly with replacement** from the chosen arm's label array and returns its fraud label (+1 fraud, 0 otherwise). The environment owns the estimates `Q` and counts `N`, updated incrementally `Q(k) ← Q(k) + (R − Q(k)) / N(k)` with `N(k)` including the current pull. Estimates start at zero, ties are broken randomly, and each run starts with fresh estimates and counts. Precomputed per-arm label arrays make sampling O(1); the full run (30 × 50,000 rounds) took ~30 s locally.

**Policies.**
- **Task 3 — ε-greedy:** ε ∈ {0.01, 0.05, 0.10}. Each valid arm pulled once initially (in arm order), then with probability ε a uniform-random arm, else the argmax-`Q` arm. 50,000 rounds including initialization.
- **Task 4 — UCB:** `A_t = argmax_k [Q_t(k) + c·sqrt(ln t / N_t(k))]`, counts/estimates from *before* the current selection, `t` = 1-indexed round number of the pull being chosen. Each valid arm pulled once initially. `c = 2` and **`c = 1.0`**. The second value was chosen **before running**, from the data-prep findings: it halves the exploration bonus relative to the textbook c = 2, to test whether less exploration does better when most arms have μ = 0 (34 of 55) and rewards are rare — exploration pulls are then mostly wasted reward. No other c value was run; nothing was cherry-picked.

**Runs and seeds.** 5 independent seeds per configuration: **10, 11, 12, 13, 14** (derived from G = 10), identical across configurations. Data-prep seeds are `random.seed(10)` / `numpy.random.seed(10)` per spec. Per run: cumulative reward = Σ observed rewards; cumulative pseudo-regret = Σ (μ\* − μ_At); % optimal pulls = share of pulls on arms tied at μ\* (only arm 2). A uniform-random baseline (Task 2's strategy, included for context; P1 owns Task 2) was run on the same seeds.

---

## 2. Results

Mean ± SD across the 5 seeds, 50,000 rounds per run:

| Configuration | Final cumulative reward | Final cumulative regret | % optimal pulls |
|---|---:|---:|---:|
| ε-greedy ε = 0.01 | **49,458.6 ± 14.4** | **541.1 ± 14.0** | 98.91% |
| ε-greedy ε = 0.05 | 47,511.8 ± 39.0 | 2,489.5 ± 41.1 | 95.00% |
| ε-greedy ε = 0.10 | 45,080.8 ± 52.7 | 4,919.4 ± 51.1 | 90.11% |
| UCB c = 2.0 | 47,773.4 ± 3.0 | 2,227.4 ± 5.8 | 95.52% |
| UCB c = 1.0 | 49,402.8 ± 0.8 | 597.3 ± 1.6 | 98.80% |
| Uniform random (baseline) | 1,137.2 ± 23.9 | 48,875.5 ± 25.5 | 1.77% |

Per-seed values (`p2_results/per_seed_results.csv`):

| Configuration | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Seed 14 |
|---|---:|---:|---:|---:|---:|
| ε = 0.01 reward | 49,473 | 49,466 | 49,467 | 49,439 | 49,448 |
| ε = 0.05 reward | 47,539 | 47,490 | 47,566 | 47,473 | 47,491 |
| ε = 0.10 reward | 45,123 | 45,101 | 45,129 | 45,010 | 45,041 |
| UCB c = 2.0 reward | 47,772 | 47,778 | 47,773 | 47,774 | 47,770 |
| UCB c = 1.0 reward | 49,403 | 49,403 | 49,404 | 49,402 | 49,402 |
| Random reward | 1,176 | 1,127 | 1,119 | 1,120 | 1,144 |

(Final-regret per seed is in `per_seed_results.csv`; e.g. ε = 0.01 regret ranges 526.1–560.0, UCB c = 1.0 regret 595.0–599.0.)

**Sanity checks passed.** All learning policies beat random by ~40× (1,137 vs 45,081–49,459). Rewards are far below 50,000, as required for rare fraud. Random's 1.77% optimal pulls matches the chance rate 1/55 = 1.82%. Reward + regret ≈ 50,000 for every learning policy (49,999.7 / 50,001.3 / 50,000.2 / 50,000.8 / 50,000.1) — the expected identity, since μ\* = 1.0 makes each non-optimal pull cost almost exactly 1 unit of regret. (Random sums to 50,012.7; the +12.7 is sampling noise between realized rewards and expected arm means.)

---

## 3. Analysis — effect of ε (Task 3)

Reward falls monotonically as ε rises, and regret rises almost exactly in proportion to ε. The numbers decompose cleanly: each ε-greedy run pays (a) a one-off initialization cost — 55 pulls, one per arm, of which 54 are non-optimal at mean regret ≈ 0.98, i.e. ≈ 54 regret — plus (b) an exploration tax of ε × 49,945 remaining rounds × (1 − 0.023) ≈ ε × 48,800, where 0.023 is the mean μ across arms. Predicted regret: ε = 0.01 → ≈ 542 (observed 541.1); ε = 0.05 → ≈ 2,494 (observed 2,489.5); ε = 0.10 → ≈ 4,933 (observed 4,919.4). The agreement confirms the mechanism: **ε-greedy pays a constant exploration tax every round**, so its regret curves are nearly straight lines that never flatten, and doubling ε roughly doubles the regret.

ε = 0.01 is best here — but only because the one-pull-per-arm initialization already found the optimal arm (see §5). Had the best arm been missed in the first sweep, the smallest ε would be the slowest to recover. With rare rewards, exploration is expensive: a random exploratory pull returns a fraud only ~2.3% of the time (the mean μ across arms), so once the μ = 1.0 arm is known there is almost nothing left to learn from exploring.

## 4. Analysis — influence of c (Task 4)

Halving c from 2.0 to 1.0 cuts regret by ~73% (2,227.4 → 597.3) and lifts reward by ~1,630 frauds (47,773.4 → 49,402.8). The regret curves show why: UCB c = 2.0 explores heavily early — its bonus `2·sqrt(ln t / N)` stays above the 0–1 reward scale for thousands of rounds, so it keeps revisiting zero-reward arms — then flattens once the bonuses decay below the gap to the best arm. UCB c = 1.0 trusts the estimates sooner and converges onto arm 2 faster. Both variants end up exploiting the same arm; **c controls how long the exploration phase lasts, not where it ends**, and on this problem the extra exploration buys nothing because initialization already identified the optimum. The tiny standard deviations (UCB reward SD 0.8–3.0) follow from the same fact: once locked onto arm 2, every pull deterministically returns reward 1, so runs differ only in how many exploratory pulls they made.

## 5. Cross-algorithm — best ε-greedy vs best UCB

The best ε-greedy (ε = 0.01; reward 49,458.6, regret 541.1) and the best UCB (c = 1.0; reward 49,402.8, regret 597.3) are effectively tied — a 56-fraud difference over 50,000 rounds, within seed noise (SDs 14.4 and 0.8). The two families differ in *how* they pay for exploration rather than in the outcome: ε-greedy pays a constant trickle (linearly rising regret), UCB pays up front and then stops (flattening regret). Over a longer horizon UCB c = 1.0 would pull ahead, since its regret curve is already flat while ε = 0.01's keeps rising by ~1 fraud per 100 rounds. Against the uniform-random baseline (reward 1,137.2, regret 48,875.5) every learning policy is ~40× better — the entire value of the bandit here is in finding arm 2 and then staying on it.

## 6. Why the numbers look like this — the data sets the scale

Fraud is rare overall (0.39%) but *concentrated*: arm 2 — amount cluster 0 ($1.00–$9.63) × `gas_transport` — contains 63 transactions, **all fraud (μ = 1.0)**, while 34 of the 55 valid arms have μ = 0 exactly. The next-highest arms are far behind: arm 3 (cluster 0 × `grocery_net`, μ = 0.066), arm 53 (cluster 3 × `shopping_net`, μ = 0.049), arm 50 (cluster 3 × `misc_net`, μ = 0.037), arm 27 (cluster 1 × `travel`, μ = 0.022). Because the initialization pulls every arm once, every policy's estimate of arm 2 jumps to 1.0 within the first 55 rounds, and from then on the experiment measures only how much each policy keeps paying to explore. That is also why Greedy (P1's Task 2) is expected to be near-optimal on this dataset: after initialization it never leaves arm 2.

---

## 7. Handoff note for P3 (Task 5)

- `p2_results/` holds one CSV per configuration — `eps_greedy_0.01.csv`, `eps_greedy_0.05.csv`, `eps_greedy_0.10.csv`, `ucb_c2.0.csv`, `ucb_c1.0.csv`, plus `random_baseline.csv` (context only) — each 250,000 rows (5 seeds × 50,000 rounds) with columns `step, seed, action, reward, cumulative_reward, cumulative_regret`. `step` is the 1-indexed round; `action` is the **arm_index** (not the 0–54 position); `seed` ∈ {10, 11, 12, 13, 14}, identical across configurations.
- `p2_results/summary_results.csv` (one row per config: mean/std final reward, mean/std final regret, mean/std % optimal pulls) and `p2_results/per_seed_results.csv` (all 30 runs).
- `p2_plots/mean_cumulative_reward.png` and `p2_plots/mean_cumulative_regret.png` — mean curves across the 5 seeds, all configurations on one figure each (plotted every 100th round). Reuse them directly in Task 5, or rebuild from the CSVs.
- Notes for the Task 5 tables: the optimal set contains **only arm 2 (μ\* = 1.0, no ties)**; regret + reward ≈ 50,000 for the learning policies (arithmetic check); the uniform-random baseline's expected reward is 50,000 × mean(μ) ≈ 1,149, matching the observed 1,137.2.
- The Task 5 discussion points on nonstationarity (spec) are P3's to write; no nonstationary implementation is required.

## 8. Handoff note for P1 (Task 1)

The arm definitions above (§1 and the appendix) are the spec P1 should align Task 1 with: G = 10, L = 4 quantile clusters with the ranges in §1, M = 14 categories in alphabetical index order, 55 valid arms (arm 4 empty), μ\* = 1.0 at arm 2. The `CardFraud` environment in the notebook (§2) is the same interface P2 ran against; if P1's environment differs (e.g. K-means clusters instead of quantile), the arm table and all P2 numbers change and must be re-run — flag it before the MAB PDF is assembled.

---

## Appendix — environment specification (for P1 to align with; not P1's work)

- G = 10; `random.seed(10)`, `numpy.random.seed(10)`; L = (10 mod 3) + 3 = **4**; M = **14**; possible arms 56; **valid arms K = 55** (arm 4 empty).
- Amount-cluster ranges (quantile-based): cluster 0 [$1.00, $9.63], cluster 1 ($9.63, $47.29], cluster 2 ($47.29, $83.01], cluster 3 ($83.01, $22,768.11]. Quantile edges: [1.00, 9.63, 47.29, 83.01, 22768.11].
- Category index (alphabetical): 0 entertainment, 1 food_dining, 2 gas_transport, 3 grocery_net, 4 grocery_pos, 5 health_fitness, 6 home, 7 kids_pets, 8 misc_net, 9 misc_pos, 10 personal_care, 11 shopping_net, 12 shopping_pos, 13 travel.
- First 10 processed rows (amt, category, amount_cluster, arm_index, is_fraud):

| # | amt | category | amount_cluster | arm_index | is_fraud |
|---:|---:|---|---:|---:|---:|
| 0 | 2.86 | personal_care | 0 | 10 | 0 |
| 1 | 29.84 | personal_care | 1 | 24 | 0 |
| 2 | 41.28 | health_fitness | 1 | 19 | 0 |
| 3 | 60.05 | misc_pos | 2 | 37 | 0 |
| 4 | 3.19 | travel | 0 | 13 | 0 |
| 5 | 19.55 | kids_pets | 1 | 21 | 0 |
| 6 | 133.93 | health_fitness | 3 | 47 | 0 |
| 7 | 10.37 | personal_care | 1 | 24 | 0 |
| 8 | 4.37 | shopping_pos | 0 | 12 | 0 |
| 9 | 66.54 | food_dining | 2 | 29 | 0 |

- Transaction counts and μ_k for every valid arm (arm_index, n, fraud, μ_k):

| arm | n | fraud | μ_k | arm | n | fraud | μ_k |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6,523 | 0 | 0.000000 | 28 | 10,664 | 0 | 0.000000 |
| 1 | 8,717 | 0 | 0.000000 | 29 | 10,997 | 0 | 0.000000 |
| **2** | **63** | **63** | **1.000000** | 30 | 41,747 | 0 | 0.000000 |
| 3 | 182 | 12 | 0.065934 | 31 | 9,275 | 0 | 0.000000 |
| 5 | 5,483 | 0 | 0.000000 | 32 | 10,762 | 0 | 0.000000 |
| 6 | 6,042 | 0 | 0.000000 | 33 | 10,539 | 0 | 0.000000 |
| 7 | 5,252 | 1 | 0.000190 | 34 | 14,384 | 0 | 0.000000 |
| 8 | 13,300 | 0 | 0.000000 | 35 | 13,410 | 0 | 0.000000 |
| 9 | 15,762 | 36 | 0.002284 | 36 | 2,186 | 0 | 0.000000 |
| 10 | 8,507 | 0 | 0.000000 | 37 | 2,437 | 16 | 0.006565 |
| 11 | 23,947 | 0 | 0.000000 | 38 | 8,616 | 12 | 0.001393 |
| 12 | 31,029 | 0 | 0.000000 | 39 | 2,248 | 0 | 0.000000 |
| 13 | 14,220 | 23 | 0.001617 | 40 | 1,615 | 0 | 0.000000 |
| 14 | 12,633 | 0 | 0.000000 | 41 | 72 | 0 | 0.000000 |
| 15 | 12,437 | 0 | 0.000000 | 42 | 10,284 | 59 | 0.005737 |
| 16 | 8,414 | 91 | 0.010815 | 43 | 7,117 | 54 | 0.007587 |
| 17 | 7,836 | 29 | 0.003701 | 44 | 6,146 | 0 | 0.000000 |
| 18 | 2,736 | 0 | 0.000000 | 45 | 2,133 | 0 | 0.000000 |
| 19 | 14,134 | 52 | 0.003679 | 46 | 39,055 | 485 | 0.012418 |
| 20 | 19,793 | 0 | 0.000000 | 47 | 6,518 | 0 | 0.000000 |
| 21 | 19,285 | 64 | 0.003319 | 48 | 12,126 | 67 | 0.005525 |
| 22 | 4,706 | 0 | 0.000000 | 49 | 10,745 | 0 | 0.000000 |
| 23 | 9,809 | 3 | 0.000306 | 50 | 7,175 | 267 | 0.037213 |
| 24 | 15,569 | 58 | 0.003725 | 51 | 6,566 | 17 | 0.002589 |
| 25 | 5,343 | 0 | 0.000000 | 52 | 6,635 | 0 | 0.000000 |
| 26 | 5,367 | 0 | 0.000000 | 53 | 10,241 | 506 | 0.049409 |
| 27 | 774 | 17 | 0.021964 | 54 | 11,780 | 213 | 0.018081 |
| | | | | 55 | 2,383 | 0 | 0.000000 |

(Arm 4 is empty and removed. μ_k values are exact fractions fraud/n, shown to 6 decimals.)

---

## Reproducibility

- All numbers come from the real dataset (`fraud_dataset_combined.csv`, 555,719 rows) via `p2_run_experiments.py` (30 s runtime) and the executed notebook `P2_MAB_algorithms.ipynb` (15 cells, 0 errors). Re-running either reproduces `summary_results.csv` bit-identically (verified by diff).
- **Prayogshala:** this work was executed locally for verification. Aman must re-run `P2_MAB_algorithms.ipynb` in the Prayogshala virtual lab, fill in the VM ID in the timestamp cell, and take timestamped screenshots for the "Team 10 – MAB" PDF. The notebook is written for that: it prints the timestamp and a VM ID placeholder at the top and loads the combined CSV from its own folder.
