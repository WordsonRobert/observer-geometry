# `synthetic/`

Two experimental programs on synthetic graphs (Appendix C of the paper).

## 1. Stability bounds (`panel_a..d`, `panel_d_shared_h`, `panel_normalized`)

Checks the bounds of Theorem 1 (Section 5.1) by applying exactly one controlled
perturbation at a time to a heterogeneous benchmark graph (SBM communities, a hub,
a long path, shortcuts, cycles and removed edges), embedded in the 10-dimensional
Poincaré ball by stress minimization (Appendix C.1).

| Panel | Perturbs | Bound (Lean) |
|---|---|---|
| A | embedding coordinates (Gaussian σ) | `mu_stability_III`: $\delta\|H\|\varepsilon$ |
| B | hidden region (symmetric difference $k$) | `mu_stability_II`: $k$ |
| C | budget distribution (Dirichlet α) | `Phi_stability_budget`: $\mathcal J(v,V)\|w_P-w_Q\|_1$ |
| D | observer position, shared hidden region | `mu_stability_V`: $\|H\|\delta\, d(v,v')$ |

The observer bound holds for a hidden region shared by both observers, so
`panel_d_shared_h.py` fixes $H$ and moves only the observer. `panel_d.py` gives each observer
its own region $H(v)=V\setminus B_r(v)$, so both the observer and the hidden set change and the
bound does not apply; it describes how smoothly $\Phi$ varies across observers.

`panel_normalized.py` repeats the embedding, observer and hidden-region panels for the
normalized functional mu(v,H)/mu(v,V) and the bounds of Corollary 1
(`tanh(delta*eta/2)`, `|H xor H'|/mu(v,V)`), with the same graphs, perturbations and seeds.

## 2. Hidden-geometry intervention benchmark (`run_dose_response`, `aggregate`)

Five graph families × four intervention axes × four doses, with the observed ball
$B(v,2)$ held fixed; 20 graph instances per family, 8 observers per instance and
10 realizations per configuration (Figure 4, Appendix C.2). The benchmark is run under
two protocols:

- **re-embedded** (default): the embedding is refined for 50 warm-started epochs after
  every intervention, so a change in connectivity can move the coordinates;
- **frozen** (`--frozen`): the coordinates are fixed, so an intervention that adds no
  vertices cannot change $\mu$ (the additivity identity `mu_stability_I`). This is the control.

```bash
python synthetic/run_dose_response.py --pilot      # time one instance first
make dose-response                                 # re-embedded protocol
make dose-response-frozen                          # frozen control
```

Records share an observer, observers share a graph and its embedding, so the effective
sample size for a family-level claim is the number of graph instances. `aggregate.py`
emits both record-level summaries and intervals clustered on graph instance
(`cluster_level`); the paper reports `cluster_level`.
