# analysis/instantiations -- batch 2 summary

## t01  Over-squashing reading (Section 7.1) on trained GCNs

| Dataset | depth | rho(T_m, measured far share) | CV R2 of T_m alone (lin / XGB) | +T_m over centralities+radius (XGB dR2) | +Phi over T_m | +curvature over T_m | +resistance over T_m |
|---|---|---|---|---|---|---|---|
| Cora | 4 | 0.996 | 0.994 / 0.993 | 0.2901 | 0.0002 | -0.0001 | -0.0001 |
| Cora | 8 | 0.970 | 0.966 / 0.963 | 0.2094 | -0.0005 | 0.0013 | 0.0008 |
| Citeseer | 4 | 0.998 | 0.996 / 0.995 | 0.1683 | -0.0002 | -0.0000 | 0.0002 |
| Citeseer | 8 | 0.982 | 0.964 / 0.961 | 0.1282 | -0.0021 | 0.0020 | 0.0037 |

Correlations of the cited encoder-independent quantities with the framework's descriptors (all nodes):

| Dataset | rho(Phi, BFC_mean) | rho(Phi, R_mean) | rho(Phi, T4) | rho(Phi_G, BFC_mean) | rho(Phi_G, R_mean) | rho(Phi_G, T4) | rho(T4, Harmonic) |
|---|---|---|---|---|---|---|---|
| Cora | -0.304 | -0.319 | 0.337 | -0.472 | -0.273 | 0.551 | 0.589 |
| Citeseer | -0.256 | -0.206 | 0.237 | -0.526 | 0.448 | 0.852 | 0.856 |

## t02  Per-node gain from rewiring (FoSR-style, 5% edges added; random control)

**Cora** (test acc: original_GCN-2 0.814, original_GCN-4 0.806, fosr_GCN-2 0.804, fosr_GCN-4 0.795, random_added_GCN-2 0.806, random_added_GCN-4 0.789)

| Outcome | mean gain | rho(Phi) | partial rho(Phi) | rho(BFC_mean) | rho(R_mean) | rho(T4) | base R2 | dR2 +Phi | +Phi_G | +T4 | +BFC | +R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gain_fosr_L2 | -0.0078 | 0.035 | 0.033 | -0.066 | -0.028 | 0.068 | -0.070 | -0.0018 | -0.0025 | -0.0127 | 0.0491 | 0.0011 |
| gain_fosr_L4 | -0.0109 | 0.013 | 0.010 | -0.081 | -0.022 | 0.085 | 0.047 | -0.0085 | -0.0015 | -0.0069 | 0.0037 | 0.0067 |
| gain_random_L2 | -0.0080 | 0.018 | 0.017 | -0.059 | -0.025 | 0.042 | -0.048 | 0.0208 | -0.0064 | -0.0032 | 0.0183 | -0.0024 |
| gain_random_L4 | -0.0162 | 0.002 | -0.002 | -0.076 | -0.030 | 0.070 | -0.002 | -0.0051 | -0.0037 | -0.0050 | 0.0030 | 0.0079 |

**Citeseer** (test acc: original_GCN-2 0.692, original_GCN-4 0.684, fosr_GCN-2 0.688, fosr_GCN-4 0.665, random_added_GCN-2 0.675, random_added_GCN-4 0.664)

| Outcome | mean gain | rho(Phi) | partial rho(Phi) | rho(BFC_mean) | rho(R_mean) | rho(T4) | base R2 | dR2 +Phi | +Phi_G | +T4 | +BFC | +R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gain_fosr_L2 | -0.0075 | -0.006 | -0.009 | -0.021 | 0.013 | 0.009 | -0.010 | 0.0122 | -0.0014 | 0.0003 | 0.0028 | 0.0068 |
| gain_fosr_L4 | -0.0166 | 0.014 | 0.008 | -0.030 | 0.084 | 0.091 | 0.043 | 0.0017 | -0.0008 | -0.0004 | -0.0040 | -0.0011 |
| gain_random_L2 | -0.0166 | -0.033 | -0.034 | -0.000 | 0.026 | -0.023 | -0.029 | 0.0041 | 0.0025 | 0.0007 | 0.0040 | 0.0053 |
| gain_random_L4 | -0.0192 | 0.004 | 0.002 | -0.016 | 0.044 | 0.034 | -0.010 | 0.0046 | 0.0053 | 0.0025 | 0.0049 | 0.0061 |

## t03  Does a small hidden fraction mean global structure is inferable from the local view?

Prediction of the removed interpretation: rho(Phi, error) > 0.

| Dataset | instantiation | error | mean | rho(Phi, error) | partial (given E|O|, log deg) | rho(E|O|, error) |
|---|---|---|---|---|---|---|
| Cora | embedding | E_label | 0.706 | -0.369 | -0.425 | -0.205 |
| Cora | embedding | E_degree | 0.332 | 0.269 | 0.224 | -0.302 |
| Cora | graph_metric | E_label | 0.674 | -0.177 | -0.218 | -0.305 |
| Cora | graph_metric | E_degree | 0.344 | 0.181 | 0.140 | -0.363 |
| Citeseer | embedding | E_label | 0.679 | -0.118 | -0.171 | -0.419 |
| Citeseer | embedding | E_degree | 0.394 | 0.478 | 0.462 | -0.334 |
| Citeseer | graph_metric | E_label | 0.668 | -0.414 | -0.158 | -0.476 |
| Citeseer | graph_metric | E_degree | 0.404 | 0.042 | 0.315 | -0.326 |
| GO DAG | embedding | E_degree | 0.359 | 0.127 | -0.123 | -0.215 |
| GO DAG | graph_metric | E_degree | 0.348 | 0.468 | 0.325 | -0.337 |
| STRING-PPI | embedding | E_degree | 0.519 | 0.032 | -0.384 | -0.159 |
| STRING-PPI | graph_metric | E_degree | 0.503 | 0.377 | -0.075 | -0.327 |
| ogbn-arXiv | embedding | E_degree | 0.456 | 0.446 | 0.384 | -0.217 |
| ogbn-arXiv | graph_metric | E_degree | 0.463 | 0.680 | 0.511 | -0.253 |

## t04  Embedding families, geometries and seeds

**Cora**

| Family | seed floor | vs main Phi | vs Phi_G | MAP | rho(d_emb, d_G) | D_avg | XGB R2 from centralities | best abs rho | rho(Phi, origin dist.) |
|---|---|---|---|---|---|---|---|---|---|
| sage_lorentz | 0.978 | 0.881 | 0.699 | 0.625 | 0.712 | 0.187 | 0.717 | 0.707 | -0.856 |
| sage_poincare | 0.983 | 0.853 | 0.739 | 0.632 | 0.739 | 0.179 | 0.745 | 0.757 | -0.881 |
| sage_euclidean | 0.975 | 0.869 | 0.717 | 0.644 | 0.685 | 0.197 | 0.777 | 0.675 | -0.357 |
| shallow_poincare | 0.968 | 0.414 | 0.592 | 0.696 | 0.531 | 0.214 | 0.685 | 0.730 | -0.898 |
| shallow_euclidean | 0.961 | 0.250 | 0.657 | 0.885 | 0.467 | 0.202 | 0.847 | 0.751 | -0.768 |
| main | -- | 1.000 | 0.551 | 0.595 | 0.620 | 0.205 | 0.617 | 0.535 | -0.608 |
| lmds | -- | 0.493 | 0.431 | 0.388 | 0.900 | 0.114 | 0.760 | 0.501 | -0.527 |
| random | -- | -0.003 | -0.040 | 0.005 | 0.015 | 0.304 | -0.385 | 0.051 | -0.990 |

Between families: sage_lorentz|sage_poincare 0.974; sage_lorentz|sage_euclidean 0.913; sage_lorentz|shallow_poincare 0.587; sage_lorentz|shallow_euclidean 0.385; sage_poincare|sage_euclidean 0.897; sage_poincare|shallow_poincare 0.646; sage_poincare|shallow_euclidean 0.451; sage_euclidean|shallow_poincare 0.474; sage_euclidean|shallow_euclidean 0.307; shallow_poincare|shallow_euclidean 0.705

F3 (across 17 embeddings): faithfulness vs agreement with Phi_G: rho_dist 0.475, MAP -0.098; faithfulness vs predictability from centralities: rho_dist -0.174, MAP 0.412

**Citeseer**

| Family | seed floor | vs main Phi | vs Phi_G | MAP | rho(d_emb, d_G) | D_avg | XGB R2 from centralities | best abs rho | rho(Phi, origin dist.) |
|---|---|---|---|---|---|---|---|---|---|
| sage_lorentz | 0.981 | 0.791 | 0.654 | 0.754 | 0.768 | 0.179 | 0.826 | 0.613 | -0.786 |
| sage_poincare | 0.976 | 0.778 | 0.677 | 0.750 | 0.776 | 0.176 | 0.855 | 0.637 | -0.754 |
| sage_euclidean | 0.965 | 0.827 | 0.509 | 0.800 | 0.737 | 0.191 | 0.812 | 0.454 | -0.429 |
| shallow_poincare | 0.937 | 0.390 | 0.724 | 0.741 | 0.428 | 0.276 | 0.791 | 0.723 | -0.706 |
| shallow_euclidean | 0.857 | 0.231 | 0.565 | 0.876 | 0.228 | 0.281 | 0.831 | 0.578 | -0.368 |
| main | -- | 1.000 | 0.400 | 0.746 | 0.727 | 0.192 | 0.654 | 0.358 | -0.582 |
| lmds | -- | 0.352 | -0.429 | 0.325 | 0.929 | 0.134 | 0.837 | 0.471 | 0.266 |
| random | -- | -0.008 | -0.098 | 0.005 | 0.011 | 0.370 | -0.259 | 0.103 | -0.988 |

Between families: sage_lorentz|sage_poincare 0.976; sage_lorentz|sage_euclidean 0.911; sage_lorentz|shallow_poincare 0.648; sage_lorentz|shallow_euclidean 0.470; sage_poincare|sage_euclidean 0.903; sage_poincare|shallow_poincare 0.672; sage_poincare|shallow_euclidean 0.501; sage_euclidean|shallow_poincare 0.535; sage_euclidean|shallow_euclidean 0.338; shallow_poincare|shallow_euclidean 0.698

F3 (across 17 embeddings): faithfulness vs agreement with Phi_G: rho_dist -0.039, MAP -0.346; faithfulness vs predictability from centralities: rho_dist 0.448, MAP 0.179

**GO DAG**

| Family | seed floor | vs main Phi | vs Phi_G | MAP | rho(d_emb, d_G) | D_avg | XGB R2 from centralities | best abs rho | rho(Phi, origin dist.) |
|---|---|---|---|---|---|---|---|---|---|
| sage_lorentz | 0.879 | 0.808 | 0.340 | 0.459 | 0.183 | 0.240 | 0.936 | 0.588 | -0.558 |
| sage_poincare | 0.772 | 0.759 | 0.334 | 0.386 | 0.180 | 0.255 | 0.862 | 0.496 | -0.612 |
| sage_euclidean | 0.821 | 0.751 | 0.376 | 0.477 | 0.173 | 0.251 | 0.946 | 0.511 | -0.161 |
| shallow_poincare | 0.950 | 0.412 | 0.500 | 0.544 | 0.336 | 0.196 | 0.737 | 0.598 | -0.758 |
| shallow_euclidean | 0.812 | 0.179 | 0.472 | 0.714 | 0.321 | 0.194 | 0.657 | 0.495 | -0.673 |
| main | -- | 1.000 | 0.389 | 0.451 | 0.169 | 0.245 | 0.918 | 0.439 | -0.412 |
| lmds | -- | 0.267 | 0.524 | 0.147 | 0.877 | 0.111 | 0.776 | 0.427 | -0.489 |
| random | -- | 0.024 | 0.012 | 0.001 | 0.015 | 0.255 | -0.170 | 0.025 | -0.990 |

Between families: sage_lorentz|sage_poincare 0.788; sage_lorentz|sage_euclidean 0.812; sage_lorentz|shallow_poincare 0.463; sage_lorentz|shallow_euclidean 0.196; sage_poincare|sage_euclidean 0.761; sage_poincare|shallow_poincare 0.401; sage_poincare|shallow_euclidean 0.179; sage_euclidean|shallow_poincare 0.453; sage_euclidean|shallow_euclidean 0.140; shallow_poincare|shallow_euclidean 0.448

F3 (across 17 embeddings): faithfulness vs agreement with Phi_G: rho_dist 0.652, MAP 0.505; faithfulness vs predictability from centralities: rho_dist -0.730, MAP -0.456

## t05  Community holdout across Louvain partitions (seeds 0-4)

| Dataset | exact Phi: XGB R2 mean +- sd (min-max) | rank rec. | random null XGB R2 |
|---|---|---|---|
| Cora | 0.379 +- 0.045 (0.341-0.464) | 0.657 +- 0.020 | -0.349 |
| Citeseer | 0.429 +- 0.039 (0.352-0.465) | 0.653 +- 0.019 | -0.257 |
| GO DAG | 0.762 +- 0.036 (0.719-0.827) | 0.673 +- 0.011 | -0.171 |
| STRING-PPI | 0.504 +- 0.024 (0.476-0.544) | 0.842 +- 0.011 | -0.299 |
| ogbn-arXiv | 0.437 +- 0.026 (0.402-0.478) | 0.772 +- 0.024 | -0.010 |
