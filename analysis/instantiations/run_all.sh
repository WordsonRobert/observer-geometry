#!/usr/bin/env bash
# analysis/instantiations -- one command, resumable.
#
#   bash run_all.sh            # everything (~1.5-3 h, mostly unattended)
#   bash run_all.sh deciding   # distortion (s01) and model behaviour (s02) first (~30-45 min),
#                              #   plus what they need
#
# Environment variables (all optional):
#   OG_REPO     path to the repository                 (default: two levels above this folder)
#   OG_OUT      where results are written              (default: <OG_REPO>/results/instantiations)
#   PYTHON      python executable                      (default: python)
#   OG_WORKERS  parallel BFS processes                 (default: min(8, cores - 1))
#   OG_FORCE=1  recompute steps whose outputs already exist
#
# Every step logs to logs/NN_<name>.log; a failing step is recorded in logs/STATUS and the
# run continues with the next step. Re-running skips finished work.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python}"
export OG_REPO="${OG_REPO:-$(cd "$HERE/../.." && pwd)}"
export OG_OUT="${OG_OUT:-$OG_REPO/results/instantiations}"
export PYTHONWARNINGS="ignore"
mkdir -p logs "$OG_OUT/arrays"
MODE="${1:-all}"

run() {   # run <tag> <script> [args...]
  local tag="$1"; shift
  local log="logs/${tag}.log"
  echo "== [$(date +%H:%M:%S)] ${tag}: $*" | tee -a logs/STATUS
  local t0=$SECONDS
  "$PY" -u "$@" >"$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "   ok ($(( (SECONDS - t0) / 60 )) min)" | tee -a logs/STATUS
  else
    echo "   FAILED (exit $rc) -- see $log; continuing" | tee -a logs/STATUS
    tail -5 "$log" | sed 's/^/     | /'
  fi
}

echo "#### run started $(date)  mode=$MODE  repo=$OG_REPO" | tee -a logs/STATUS
"$PY" env_check.py 2>&1 | tee logs/00_env.log
if [ "${PIPESTATUS[0]}" != "0" ]; then
  echo "Environment check failed -- fix the items above, then re-run." | tee -a logs/STATUS
  exit 1
fi

# ---- distortion and model behaviour first
run 01_exact_small        s00_exact.py          --datasets cora,citeseer
run 02_distortion         s01_distortion.py
run 03_graph_metric_small s04_graph_metric.py   --datasets cora,citeseer
run 04_model_behaviour    s02_model_behaviour.py --datasets cora,citeseer

if [ "$MODE" != "deciding" ]; then
  run 05_exact_large        s00_exact.py          --datasets go_dag,string_ppi,obgn_arxiv
  run 06_graph_metric_mid   s04_graph_metric.py   --datasets go_dag,string_ppi
  run 07_robustness         s05_robustness.py
  run 08_shallow_embeddings s06_shallow_embeddings.py --datasets cora,citeseer,go_dag
  run 09_graph_metric_arxiv s04_graph_metric.py   --datasets obgn_arxiv
  run 10_random_null        s07_random_null.py
  run 11_tables_exact       s03_tables.py
fi
run 12_corr_profiles      s08_corr_profiles.py
run 99_summary s99_summary.py
echo "#### run finished $(date)" | tee -a logs/STATUS
echo "Results: $OG_OUT/SUMMARY.md (all numbers in $OG_OUT/*.json)"
touch logs/DONE
