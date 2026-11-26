# analysis/instantiations

Analyses behind the exact-descriptor results, the three instantiations, the embedding
families, the nulls and the relation to trained GCNs. They run on the cached artifacts of
this repository (graphs, main embeddings, centralities) and write their results to
`results/instantiations/`. Each script header states what it computes; the scripts that train networks
state their analysis plan, fixed before running.

## Run

```bash
cd analysis/instantiations
pip install xgboost scikit-learn networkx numba      # plus torch, torch_geometric, geoopt
bash run_all.sh          # s00-s08 (~1.5-3 h; GPU for s02, s05, s06)
bash run_batch2.sh       # t01-t05 (~45-90 min; GPU for t02, t04), needs run_all.sh first
```

Both scripts are resumable (finished steps are skipped; `OG_FORCE=1` recomputes) and log to
`analysis/instantiations/logs/`. Optional variables: `OG_REPO` (repository root; default two levels up),
`OG_OUT` (default `<repo>/results/instantiations`), `PYTHON`, `OG_WORKERS`, `OG_TARGETS`, `OG_MB_SEEDS`,
`OG_SHALLOW_EPOCHS`. Peak memory is about 4-6 GB.

Besides `results/instantiations/`, two steps write inside the repository: `s00` the git-ignored exact
cache `<dataset>/exact/*.npz`, and `s05` `embedding_ablation/robust_cora.json` (the Cora
column of Table 2A, produced by `run_robustness_extension.py`, as for Citeseer and GO DAG).

## Scripts and where their results appear in the paper

| Script | Computes | Paper |
|---|---|---|
| `s00_exact.py` | exact descriptor (Proposition 2) and its agreement with the Monte Carlo estimate | Table 21 |
| `s01_distortion.py` | distortion of the main embeddings w.r.t. shortest-path distance | Section 6.1, Table 28 |
| `s02_model_behaviour.py` | GCN depth 2/4/8: per-node accuracy, depth gain, distant sensitivity | Section 6.7, Table 32 |
| `s03_tables.py` | distinctiveness, same-embedding baselines, transfer (exact and Monte Carlo) | Table 3, Tables 7-11 |
| `s04_graph_metric.py` | graph-metric descriptor Phi^G | Section 6.3, Table 1, Table 31 |
| `s05_robustness.py` | Cora grid (exact), main embedding in the grid, estimator-only floor | Table 2A, Table 22 |
| `s06_shallow_embeddings.py` | shallow Poincare and Euclidean embeddings (seed 0) | Table 2B, Table 29 |
| `s07_random_null.py` | distinctiveness analysis on an untrained embedding | Section 6.6, Table 30 |
| `s08_corr_profiles.py` | Spearman, Kendall and Pearson profiles on Cora | Table 6 |
| `t01_oversquashing.py` | topology term T_m vs measured distant sensitivity; curvature, resistance | Table 5, Tables 34-35 |
| `t02_rewiring.py` | per-node gain from FoSR-style and random rewiring | Section 6.7, Table 33 |
| `t03_inference.py` | observed vs global class and degree distributions | Section 6.7, Table 36 |
| `t04_embeddings.py` | embedding families, three seeds each; distortion; faithfulness analysis | Table 2B, Table 29 |
| `t05_partitions.py` | community holdout over five Louvain partitions | Table 3, Tables 8-9 |
| `s99_summary.py`, `t99_summary2.py` | collect headline numbers into `results/instantiations/SUMMARY*.md` | -- |
