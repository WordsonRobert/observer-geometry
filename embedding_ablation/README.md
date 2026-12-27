# `embedding_ablation/`

Does $\Phi$ measure graph geometry, or one embedding algorithm? Encoder, target geometry,
curvature and optimization seed, isolated one at a time on Cora; the seed floor, the
encoder × geometry grid and the random null are repeated on Citeseer and GO DAG with the
exact descriptor (`run_robustness_extension.py`, Table 3A of the paper).

| Study | Script | Question |
|---|---|---|
| encoder × geometry | `run_grid_ablation.py` | architecture vs. curvature |
| pairwise + null | `grid_pairwise.py` | full matrix, read against the noise floor |
| curvature | `run_curvature_ablation.py` | sensitivity to the selected $c$ |
| optimization seed | `run_seed_robustness.py` | **the noise floor** |
| variants | `run_ablation.py` + `compare_results.py` | shallow / HGCN-lite / Euclidean / random |
| Citeseer, GO DAG | `run_robustness_extension.py` | seed floor, grid and null with exact $\Phi$ |

## Read everything against the seed floor

`run_seed_robustness.py` gives the mean off-diagonal $\rho$ across seeds — the
resolution limit of every other study here. A correlation **below** it is a
real effect, not agreement. `grid_pairwise.py` flags this automatically; do not
describe a variant as "insensitive" when its $\rho$ sits below the floor.

## Run order

```bash
make seeds     # noise floor FIRST -- nothing else is interpretable without it
make grid      # 9 cells + random null, then the pairwise matrix
make curvature
```

## Grid protocol

All nine cells of `run_grid_ablation.py`, including the SAGE/Lorentz anchor, are trained
under one protocol (c = 1, 300 epochs, no early stopping, no dropout). The anchor is not the
main HVGAE embedding, which uses curvature search, early stopping and dropout, so
differences between cells reflect encoder and geometry rather than training protocol. The
main embedding is placed in the grid separately (`analysis/instantiations/s05_robustness.py`).

An untrained random embedding serves as the null, which gives the scale on which a
correlation between two cells is read.
