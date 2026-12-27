# Reproducibility

Every number in the paper, the command that produces it, and the artifact it
lands in.

## Claim → command → artifact

This table reproduces Table 47 (Appendix I.5) of the paper, with numbers as in the published version.

| Paper location | Command or code path | Artifact |
|---|---|---|
| **Section 5: properties** | | |
| Stability bounds, Thm. 1(b–d) | `synthetic/panel_a.py`, `panel_b.py`, `panel_c.py` | `synthetic/results/panel{A,B,C}_*.json` |
| Observer bound, Thm. 1(e) | `synthetic/panel_d_shared_h.py` | `panelD_shared_H.json` |
| Interventions, Fig. 4 | `run_dose_response.py` → `aggregate.py` | `paper_summary.json` |
| Frozen control | same, `--frozen` | `summary_frozen.json` |
| Trees, Thm. 2 | `lean/ObserverGeometry/ObserverGeometry/RegularTree` | `lake build` |
| Normalized bounds, Cor. 1 | `synthetic/panel_normalized.py`; `Instantiation/NormalizedStability.lean` | `panel_normalized.json`; `lake build` |
| Coverage form, Prop. 2 | `exact_phi.py`, `analysis/exact_phi_all.py`; `Instantiation/Coverage.lean` | `results/exact_validation.json` |
| **Section 6: real-world graphs** | | |
| Budget saturation, Fig. 2 | `run_everything.py --stages k_sweep`; `analysis/make_fig2.py` | `<dataset>/k_sweep_full_<dataset>.json`, `results/fig2_summary.json` |
| Exact descriptor, Table 16 | `analysis/exact_phi_all.py`; `analysis/instantiations/s00_exact.py` | `results/exact_validation.json`, `results/instantiations/s00_exact_<dataset>.json` |
| Budget laws, value gap | `analysis/budget_value.py` | `results/budget_value.json` |
| Neighbour cap | `analysis/cap_inertness.py` | `results/cap_inertness.json` |
| Sensitivity to δ, ε | `analysis/sensitivity.py` | `results/sensitivity.json` |
| Growth and crossover | `analysis/growth.py` | `results/growth.json` |
| Distortion, Tables 1 and 22 | `analysis/instantiations/s01_distortion.py` | `results/instantiations/s01_distortion_<dataset>.json` |
| Graph metric, Table 2 | `analysis/instantiations/s04_graph_metric.py` | `results/instantiations/s04_graph_metric_<dataset>.json` |
| Robustness grid and seeds, Table 3A | `run_robustness_extension.py` (all three graphs) | `embedding_ablation/robust_<dataset>.json` |
| Main embedding in the grid; estimator floor | `analysis/instantiations/s05_robustness.py` | `results/instantiations/s05_robustness.json` |
| Curvature robustness | `run_curvature_ablation.py` | `curvature_correlation.json` |
| Embedding families, Table 3B | `analysis/instantiations/s06_shallow_embeddings.py`, `t04_embeddings.py` | `results/instantiations/s06_shallow_<dataset>.json`, `t04_embeddings_<dataset>.json` |
| Radial organization | `analysis/instantiations/s03_tables.py`; `analysis/closer_baselines.py` | `results/instantiations/s03_tables_<dataset>.json` |
| Table 4 | `analysis/instantiations/s03_tables.py`, `t05_partitions.py` | `results/instantiations/s03_tables_<dataset>.json`, `t05_partitions_<dataset>.json` |
| Untrained null | `analysis/instantiations/s07_random_null.py` | `results/instantiations/s07_random_null_<dataset>.json` |
| Cross-dataset transfer | `analysis/instantiations/s03_tables.py` | `results/instantiations/s03_transfer.json` |
| Closer measures, Table 37 | `analysis/closer_baselines.py` | `<dataset>/closer_baselines.json` |
| Domain validation | `--stages hierarchy`, `--stages biology` | `hierarchy_validation.json`, `biology_validation.json` |
| Model behaviour, Table 5 | `analysis/instantiations/s02_model_behaviour.py`, `t02_rewiring.py`, `t03_inference.py` | `results/instantiations/s02_*.json`, `t02_*.json`, `t03_*.json` |
| **Section 7: over-squashing** | | |
| Topology term, Table 7 | `analysis/instantiations/t01_oversquashing.py` | `results/instantiations/t01_oversquashing_<dataset>.json` |
| **Appendix F: additional results** | | |
| Correlation profiles | `analysis/instantiations/s03_tables.py`, `s08_corr_profiles.py` | `results/instantiations/s03_tables_<dataset>.json`, `s08_corr_profiles_cora.json` |
| Classification | `--stages classification` | `classification.json` |
| Descriptor battery | `--stages ogd` | `ogd_experiment_results.json` |
| All of the above | `analysis/collect_paper_numbers.py` | `results/paper_numbers.json` |
| Lean axiom audit | `make lean` (`lake env lean AxiomAudit.lean`) | 19 modules, no `sorry`, axioms ⊆ `propext`, `Classical.choice`, `Quot.sound` |

## Fixed hyperparameters

| | |
|---|---|
| decay rate $\delta$ | 1.0 |
| termination threshold $\varepsilon$ | 1/50 |
| walk step cap | 2000 |
| latent dim | 16 (17 ambient Lorentz) |
| hidden dim | 64 |
| optimizer | Adam, lr $10^{-3}$, wd $5\times10^{-4}$ |
| epochs | 300, early-stop patience 30 |
| Monte Carlo realizations per source | 3 (the exact evaluator needs none) |
| curvature parameter grid $c$ (sectional curvature $-1/c$) | $\{0.25, 0.5, 1, 2, 4, 8\}$ |
| observation radius (synthetic) | 2 |

Note that with $\varepsilon = 1/50$ and mean degree ≈ 4, a trajectory
terminates after roughly $\log(0.02)/\log(1/3) \approx 3.6$ steps. The
observation region is therefore a shallow walk-weighted neighbourhood, closer
to a soft 3–4-hop ball than to a global exploration. This is why $K^\*$
plateaus early and why $\Phi$ is cheap.

## Hardware and expected timings

Developed on an RTX 4050 Laptop GPU (6 GB) with 16 CPU cores.

| Stage | Cold | Warm |
|---|---|---|
| dataset downloads | 30–90 min | cached |
| curvature search ×5 | 1.5–3 h | cached |
| classical centralities ×5 | 2–6 h | cached in `_classical_features_cache.npy` |
| $\Phi$ all nodes ×5 | 5–15 min | 5–15 min |
| K-sweep ×5 | 20–60 min | — |
| grid ablation | 40–70 min | — |
| dose-response, each protocol | 2–12 h | resumable |
| exact descriptor ×5 (incl. total kernel mass) | ~15 min CPU | — |
| Lean build | 3–8 min | 6 s |

**Full cold regeneration: 6–10 h wall clock with parallelism.**
**Warm (embeddings + centralities cached): 2–3.5 h.**

The two steps worth timing on new hardware first: centralities on
`ogbn-arxiv` (2000 BFS passes over 169k nodes in pure-Python networkx) and the
STRING permutation test. `scripts/triage.sh` times the synthetic pilot; time
one BFS with

```python
import time, networkx as nx
t = time.time(); nx.single_source_shortest_path_length(G, 0); print(time.time() - t)
```

and multiply by 2000 for the floor.

## Determinism

Embedding training, simulator sampling, and interventions are all seeded.
Exact bitwise reproduction is **not** expected across machines: the vectorized
simulator advances $K$ walks synchronously rather than sequentially. The walks
are i.i.d. and hence exchangeable, so the distribution of the observed union is
unchanged, but the specific random sequence differs. Validated at
$\rho = 0.9963$ (Cora) and $\rho = 0.9977$ (ogbn-arxiv) against the sequential
reference, at ~380× speedup. Compare distributions and correlations, not exact
values.

## Known limitations

Collected in one place; each is also documented in the relevant script header.

1. Tangent-space message passing with a single output exponential map, not
   fully manifold-valued aggregation.
2. Curvature fixed by grid search — `geoopt` 0.5.1 does not backpropagate into
   the curvature parameter.
3. Synthetic node features for GO DAG and STRING PPI: $\log(1+\deg)$ and 63 i.i.d.
   $\mathcal N(0,1)$ features (seed 0).
4. Synchronous walk parallelism: statistically but not bitwise equivalent. The exact
   evaluator (`exact_phi.py`) has no Monte Carlo error.
5. Hub degree capped at 256 in the vectorized simulator; no effect at $\varepsilon=1/50$
   (`results/cap_inertness.json`).
6. Landmark-approximated closeness/harmonic (1000 pivots) and sampled
   betweenness ($k = 1000$) on the large graphs; Katz omitted where power
   iteration fails to converge.
7. Embedding-robustness studies: full grid on Cora, Citeseer and GO DAG; curvature study on Cora only.
8. The regular-tree closed form is established at the root; no closed form for
   observers at general depth.
