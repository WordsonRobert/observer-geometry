#!/usr/bin/env bash
# Second batch of analyses (t01-t05). Needs the first batch (run_all.sh) to have
# finished, since it reuses its outputs (exact Phi, Phi_G, GCN outcomes, random null, s06 embeddings).
#
#   bash run_batch2.sh          (~45-90 min, GPU for t02 and t04)
# Same environment variables as run_all.sh (OG_REPO, PYTHON, OG_WORKERS, OG_FORCE).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python}"
export OG_REPO="${OG_REPO:-$(cd "$HERE/../.." && pwd)}"
export OG_OUT="${OG_OUT:-$OG_REPO/results/instantiations}"
export PYTHONWARNINGS="ignore"
mkdir -p logs "$OG_OUT/arrays"

run() {
  local tag="$1"; shift
  local log="logs/${tag}.log"
  echo "== [$(date +%H:%M:%S)] ${tag}: $*" | tee -a logs/STATUS2
  local t0=$SECONDS
  "$PY" -u "$@" >"$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "   ok ($(( (SECONDS - t0) / 60 )) min)" | tee -a logs/STATUS2
  else
    echo "   FAILED (exit $rc) -- see $log; continuing" | tee -a logs/STATUS2
    tail -5 "$log" | sed 's/^/     | /'
  fi
}

echo "#### batch 2 started $(date)  repo=$OG_REPO" | tee -a logs/STATUS2
"$PY" env_check.py > logs/b2_00_env.log 2>&1 || { echo "Environment check failed -- see logs/b2_00_env.log" | tee -a logs/STATUS2; exit 1; }
for f in "$OG_OUT/s02_model_behaviour_cora.json" "$OG_OUT/s04_graph_metric_cora.json" "$OG_OUT/s07_random_null_cora.json"; do
  [ -f "$f" ] || { echo "Missing $f -- run 'bash run_all.sh' first." | tee -a logs/STATUS2; exit 1; }
done

run b2_01_oversquashing  t01_oversquashing.py           # CPU, ~3 min
run b2_02_rewiring       t02_rewiring.py                # GPU, ~10-20 min
run b2_03_inference      t03_inference.py               # CPU, ~5 min
run b2_04_embeddings     t04_embeddings.py              # GPU, ~25-40 min
run b2_05_partitions     t05_partitions.py              # CPU, ~15-25 min (arXiv Louvain x5)
run b2_99_summary        t99_summary2.py
echo "#### batch 2 finished $(date)" | tee -a logs/STATUS2
echo "Results: $OG_OUT/SUMMARY2.md"
touch logs/DONE2
