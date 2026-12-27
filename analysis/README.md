# `analysis/`

Analyses over already-cached artifacts. Nothing here recomputes centralities or embeddings;
the scripts read `_classical_features_cache.npy`, `phi_full_meanstd.pt` and, for the exact
descriptor, `<dataset>/exact/`. All take minutes except `phi_seed_variance.py`.

| Script | Produces | Paper |
|---|---|---|
| `exact_phi_all.py` | exact descriptor (Proposition 2) | Table 16 and every exact-descriptor result |
| `closer_baselines.py` | coverage, density and accessibility measures | Appendix F.5, Table 37 |
| `sensitivity.py`, `budget_value.py`, `growth.py`, `cap_inertness.py` | sensitivity to $\delta$ and $\varepsilon$, budget laws, growth, neighbour cap | Appendices D.1, D.3, D.4 |
| `make_fig2.py` | Figure 2 | Section 6.2 |
| `reconstruction_plus.py` | rank recovery, radius-augmented $R^2$, community-held-out split | Monte Carlo counterpart of Table 4 (exact: `analysis/instantiations/s03_tables.py`) |
| `cross_dataset_transfer.py`, `transfer_heldout.py` | train-on-A / test-on-B matrix and its held-out comparator | Monte Carlo counterpart of Table 35 (exact: `s03_tables.py`) |
| `phi_seed_variance.py` | per-node standard deviation of the Monte Carlo $\Phi$ across simulator seeds | Monte Carlo error only; the exact descriptor has none |
| `collect_paper_numbers.py` | `results/paper_numbers.json` | Appendix I.5 |

```bash
make analysis && make exact && make collect
```

`collect_paper_numbers.py` also prints a list of any expected artifact that is missing.

## Note on `_common.py`

Loaders import `run_everything.DATASET_CONFIG` and `get_graph` directly rather
than reimplementing dataset loading, so node index alignment between $\Phi$,
the feature matrix, and the graph cannot drift. If a row count mismatches, the
error names the exact stale file.
