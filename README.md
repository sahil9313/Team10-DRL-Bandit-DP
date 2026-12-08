# Team 10 – DRL Lab Assignment 1 (Bandit + DP)

Group number **G = 10**. Part 1: credit-card fraud investigation as a Multi-Armed Bandit.
Part 2: 12-month inventory control as a finite-horizon MDP solved with Value and Policy Iteration.

## Layout

```
data/                          datasets (git-ignored, see data/README.md)
mab/
  p2_algorithms/               P2 – MAB Task 3 (ε-greedy) + Task 4 (UCB)
    mab_p2_eps_greedy_ucb.ipynb
    run_experiments.py         same experiments as a plain script
    build_notebook.py          regenerates the notebook
    analysis.md                written analysis
    p2_results/  p2_plots/     generated CSVs and figures
  p3_evaluation/               P3 – MAB Task 5 (also holds Task 1 data prep + Task 2 Random/Greedy)
    mab_p3_evaluation.ipynb
dp/
  p4_foundation/               P4 – DP config, Task 1 (environment), Task 2A (Value Iteration)
    dp_p4_config_env_value_iteration.ipynb
  p5_algorithms/               P5 – Task 2B (Policy Iteration), Task 4 (comparison + 5× penalty)
    dp_p5_policy_iteration_comparison.ipynb
    archive/                   earlier P5 draft (placeholder data, not used in the report)
  p3_evaluation/               P3 – DP Task 3 (heatmaps, simulated paths, cost report)
    dp_p3_evaluation.ipynb
scripts/run_all.sh             re-executes notebooks in place
```

| Component | Tasks | Owner |
|---|---|---|
| P1 | MAB Task 1, Task 2 | ________ |
| P2 | MAB Task 3, Task 4 | Aman |
| P3 | MAB Task 5, DP Task 3 | ________ |
| P4 | DP config, Task 1, Task 2A | ________ |
| P5 | DP Task 2B, Task 4 | ________ |

## Running

```bash
python3 -m pip install -r requirements.txt
# put fraudDataset.csv and InventoryDataset.csv in data/
scripts/run_all.sh            # all notebooks   (or: mab | dp | <notebook path>)
VM_ID="<vm id>" scripts/run_all.sh   # in Prayogshala, to print the VM ID at the top
```

Notebooks are executed in place from their own folder. Every notebook reads its data from
`data/` unless `FRAUD_CSV` / `INVENTORY_CSV` point elsewhere.

## Reproducibility

`random.seed(10)` and `numpy.random.seed(10)` everywhere; MAB runs use seeds 10–14;
DP simulations use fixed seeds printed in each notebook.
