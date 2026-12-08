#!/usr/bin/env bash
# Re-execute the assignment notebooks in place (outputs are overwritten).
#   scripts/run_all.sh            # everything
#   scripts/run_all.sh mab        # MAB part only
#   scripts/run_all.sh dp         # DP part only
#   scripts/run_all.sh dp/p5_algorithms/dp_p5_policy_iteration_comparison.ipynb   # one notebook
# Optional: VM_ID="<prayogshala vm id>" scripts/run_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FRAUD_CSV="${FRAUD_CSV:-$ROOT/data/fraudDataset.csv}"
export INVENTORY_CSV="${INVENTORY_CSV:-$ROOT/data/InventoryDataset.csv}"

MAB=(mab/p2_algorithms/mab_p2_eps_greedy_ucb.ipynb
     mab/p3_evaluation/mab_p3_evaluation.ipynb)
DP=(dp/p4_foundation/dp_p4_config_env_value_iteration.ipynb
    dp/p5_algorithms/dp_p5_policy_iteration_comparison.ipynb
    dp/p3_evaluation/dp_p3_evaluation.ipynb)

case "${1:-all}" in
  all) NOTEBOOKS=("${MAB[@]}" "${DP[@]}") ;;
  mab) NOTEBOOKS=("${MAB[@]}") ;;
  dp)  NOTEBOOKS=("${DP[@]}") ;;
  *)   NOTEBOOKS=("$@") ;;
esac

for f in "$FRAUD_CSV" "$INVENTORY_CSV"; do
  [[ -f "$f" ]] || { echo "missing dataset: $f (see data/README.md)"; exit 1; }
done

cd "$ROOT"
for nb in "${NOTEBOOKS[@]}"; do
  echo "==> $nb"
  start=$(date +%s)
  # --inplace keeps the file name; cwd is the notebook's own folder
  python3 -m jupyter nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.timeout=-1 "$nb"
  echo "    done in $(( $(date +%s) - start ))s"
done
echo "All done."
