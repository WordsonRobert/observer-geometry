# analysis/instantiations -- summary

## s00  Exact vs Monte Carlo descriptor

| Dataset | K* | rho(exact, MC) | mean abs diff |
|---|---|---|---|
| Cora | 36 | 0.9990 | 1.33e-03 |
| Citeseer | 34 | 0.9995 | 1.56e-03 |
| GO DAG | 50 | 0.9966 | 5.10e-05 |
| STRING-PPI | 45 | 0.9995 | 9.46e-05 |
| ogbn-arXiv | 36 | 0.9994 | 2.36e-05 |

## s01  Distortion of the embeddings w.r.t. shortest-path distance

| Dataset | rho(d_emb, d_G) | D_avg | MAP | random: rho / D_avg / MAP |
|---|---|---|---|---|
| Cora | 0.614 | 0.205 | 0.596 | -0.002 / 0.304 / 0.005 |
| Citeseer | 0.726 | 0.192 | 0.753 | 0.010 / 0.372 / 0.005 |
| GO DAG | 0.182 | 0.244 | 0.423 | -0.001 / 0.257 / 0.001 |
| STRING-PPI | 0.616 | 0.200 | 0.323 | 0.013 / 0.243 / 0.002 |
| ogbn-arXiv | 0.464 | 0.278 | 0.125 | 0.001 / 0.318 / 0.000 |

## s02  Model behaviour (GCN depth 2/4/8)

**Cora** (test acc: GCN-2 0.814, GCN-4 0.806, GCN-8 0.778)

| Outcome | rho(Phi) | partial rho(Phi given log deg) | rho(Phi_G) | dR2 +Phi (XGB) | folds>0 | dR2 +Phi_G (XGB) |
|---|---|---|---|---|---|---|
| acc2 | -0.200 | -0.205 | 0.047 | 0.0045 +- 0.0092 | 9/15 | -0.0018 |
| gain4 | -0.034 | -0.035 | 0.003 | 0.0006 +- 0.0230 | 6/15 | 0.0028 |
| gain8 | -0.131 | -0.132 | -0.081 | -0.0059 +- 0.0173 | 7/15 | 0.0023 |
| far4 | 0.334 | 0.340 | 0.565 | 0.0001 +- 0.0087 | 9/15 | 0.0138 |
| far8 | 0.318 | 0.319 | 0.544 | 0.0042 +- 0.0073 | 10/15 | 0.0056 |

**Citeseer** (test acc: GCN-2 0.692, GCN-4 0.684, GCN-8 0.623)

| Outcome | rho(Phi) | partial rho(Phi given log deg) | rho(Phi_G) | dR2 +Phi (XGB) | folds>0 | dR2 +Phi_G (XGB) |
|---|---|---|---|---|---|---|
| acc2 | -0.024 | -0.040 | 0.184 | -0.0014 +- 0.0102 | 8/15 | 0.0029 |
| gain4 | 0.019 | 0.017 | 0.059 | -0.0007 +- 0.0110 | 6/15 | -0.0025 |
| gain8 | -0.027 | -0.028 | 0.037 | -0.0018 +- 0.0109 | 7/15 | -0.0019 |
| far4 | 0.239 | 0.215 | 0.847 | 0.0002 +- 0.0067 | 8/15 | 0.0035 |
| far8 | 0.256 | 0.234 | 0.856 | 0.0013 +- 0.0068 | 9/15 | 0.0015 |

## s03  Table 3 on the exact descriptor (Monte Carlo version in brackets)

| Dataset | best centrality | linear R2 | XGB R2 | rank rec. | community | +radius | radius rho |
|---|---|---|---|---|---|---|---|
| Cora | Closeness 0.535 [0.535] | 0.013 [0.014] | 0.615 [0.603] | 0.746 [0.742] | 0.464 [0.469] | 0.739 [0.738] | -0.608 [-0.607] |
| Citeseer | Harmonic 0.358 [0.358] | 0.323 [0.323] | 0.654 [0.653] | 0.790 [0.788] | 0.465 [0.458] | 0.774 [0.770] | -0.582 [-0.582] |
| GO DAG | Betweenness 0.438 [0.438] | 0.048 [0.048] | 0.918 [0.915] | 0.735 [0.733] | 0.741 [0.736] | 0.933 [0.930] | -0.412 [-0.412] |
| STRING-PPI | Closeness 0.410 [0.410] | 0.447 [0.447] | 0.536 [0.531] | 0.860 [0.859] | 0.511 [0.503] | 0.848 [0.848] | -0.072 [-0.073] |
| ogbn-arXiv | Eigenvector 0.618 [0.618] | 0.281 [0.281] | 0.499 [0.496] | 0.796 [0.795] | 0.432 [0.430] | 0.597 [0.597] | -0.447 [-0.447] |

Same-embedding baselines (exact): XGBoost R2 random split (community holdout)

| Dataset | rho(Phi, mu(s,V)) | rho(Phi, unnormalized Phi) | radius only | mu(s,V) only | radius + mu | 7 centr. + radius + mu |
|---|---|---|---|---|---|---|
| Cora | 0.552 | 0.610 | 0.300 (0.251) | 0.281 (0.235) | 0.207 (0.055) | 0.745 (0.620) |
| Citeseer | 0.571 | 0.644 | 0.269 (0.209) | 0.344 (0.261) | 0.307 (0.138) | 0.821 (0.648) |
| GO DAG | 0.485 | 0.486 | 0.243 (0.184) | 0.270 (0.215) | 0.311 (0.124) | 0.949 (0.843) |
| STRING-PPI | 0.457 | 0.463 | 0.135 (0.052) | 0.763 (0.722) | 0.831 (0.780) | 0.933 (0.909) |
| ogbn-arXiv | 0.779 | 0.780 | 0.265 (0.162) | 0.584 (0.528) | 0.603 (0.532) | 0.805 (0.753) |

Transfer (exact): mean cross rho 0.137, held-out within 0.7931, negative R2 20/20 [MC: 0.1225, 0.7897, 17/20]

## s04  Encoder-free instantiation (graph metric)

| Dataset | best centrality (rho) | rho(Phi_G, mu_G) | rho(Phi_G, Phi_emb) | linear R2 | XGB R2 | community XGB R2 |
|---|---|---|---|---|---|---|
| Cora | Harmonic 0.941 | 0.934 | 0.551 | 0.921 | 0.989 | 0.983 |
| Citeseer | Harmonic 0.981 | 0.970 | 0.400 | 0.941 | 0.989 | 0.963 |
| GO DAG | Harmonic 0.869 | 0.910 | 0.389 | 0.721 | 0.975 | 0.917 |
| STRING-PPI | Harmonic 0.523 | 0.522 | 0.678 | 0.929 | 0.996 | 0.926 |
| ogbn-arXiv | Eigenvector 0.913 | 0.911 | 0.727 | 0.352 | 0.766 | 0.794 |

## s05  Robustness

Cora, exact Phi: seed_floor 0.964 (0.956-0.968); geometry_encoder_fixed 0.938 (0.897-0.983); lorentz_vs_poincare 0.979 (0.974-0.983); hyperbolic_vs_euclidean 0.918 (0.897-0.941); encoder_geometry_fixed 0.827 (0.699-0.962); gcn_vs_sage_gat 0.750 (0.675-0.829); random_null -0.004 (-0.019-0.013)
- Cora: main embedding vs HVGAE seeds {'mean': 0.9406, 'min': 0.9393, 'max': 0.9416} (seed floor 0.9641)
- Citeseer: main embedding vs HVGAE seeds {'mean': 0.8641, 'min': 0.8597, 'max': 0.8686} (seed floor 0.962)
- GO DAG: main embedding vs HVGAE seeds {'mean': 0.8216, 'min': 0.8199, 'max': 0.8239} (seed floor 0.8506)
- Cora: simulator-only rho(MC_a, MC_b) = 0.9947, rho(MC, exact) = [0.9974, 0.9973]
- Citeseer: simulator-only rho(MC_a, MC_b) = 0.9966, rho(MC, exact) = [0.9982, 0.9984]
- GO DAG: simulator-only rho(MC_a, MC_b) = 0.9936, rho(MC, exact) = [0.9967, 0.9968]
- STRING-PPI: simulator-only rho(MC_a, MC_b) = 0.9969, rho(MC, exact) = [0.9984, 0.9984]
- ogbn-arXiv: simulator-only rho(MC_a, MC_b) = 0.9966, rho(MC, exact) = [0.9983, 0.9983]

## s06  Shallow (non-GNN) embeddings

| Dataset | geometry | MAP | D_avg | rho(d_emb,d_G) | rho vs main Phi | rho vs Phi_G | best centrality | XGB R2 (comm.) |
|---|---|---|---|---|---|---|---|---|
| Cora | poincare | 0.705 | 0.215 | 0.511 | 0.408 | 0.587 | Betweenness 0.732 | 0.684 (0.619) |
| Cora | euclidean | 0.888 | 0.203 | 0.453 | 0.248 | 0.655 | Katz 0.751 | 0.859 (0.744) |
| Citeseer | poincare | 0.737 | 0.278 | 0.423 | 0.386 | 0.723 | Harmonic 0.723 | 0.788 (0.641) |
| Citeseer | euclidean | 0.872 | 0.283 | 0.226 | 0.233 | 0.581 | Harmonic 0.593 | 0.832 (0.598) |
| GO DAG | poincare | 0.532 | 0.195 | 0.347 | 0.407 | 0.500 | Katz 0.596 | 0.737 (0.552) |
| GO DAG | euclidean | 0.704 | 0.193 | 0.329 | 0.175 | 0.474 | Eigenvector 0.496 | 0.654 (0.421) |

## s07  Random-embedding null vs trained embedding (same protocol)

| Dataset | random: best abs rho | random: XGB R2 / rank rec | trained: XGB R2 / rank rec | rho(random, trained) |
|---|---|---|---|---|
| Cora | 0.051 | -0.385 / -0.002 | 0.615 / 0.746 | -0.003 |
| Citeseer | 0.103 | -0.259 / 0.018 | 0.654 / 0.790 | -0.008 |
| GO DAG | 0.025 | -0.170 / 0.019 | 0.918 / 0.735 | 0.024 |
| STRING-PPI | 0.058 | -0.181 / 0.019 | 0.536 / 0.860 | 0.008 |
| ogbn-arXiv | 0.026 | -0.008 / 0.018 | 0.437 / 0.788 | 0.043 |
