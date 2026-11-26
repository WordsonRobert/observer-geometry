"""
t01_oversquashing.py -- the over-squashing reading of Section 7.1, measured on trained GCNs,
and the encoder-independent quantities of the over-squashing literature (Topping et al.
curvature; Di Giovanni et al. topology term and effective resistance).
(Paper: Section 7.1, Table 5, Appendix A.16.)

PLAN (fixed before running):
  Data      Cora, Citeseer; the 800 target nodes and the measured distant-sensitivity shares
            far4 / far8 of the trained 4- and 8-layer GCNs from s02 (results/instantiations/arrays).
  New per-node quantities
    T_m        topology term of the over-squashing bound aggregated per node (Section 7.1):
               share of (A_hat^m)_{v,.} at graph distance >= 3, m = 3, 4, 8 (A_hat = GCN operator)
    BFC_mean   mean balanced Forman curvature of v's edges (Topping et al. 2022)
    BFC_min    most negative curvature at v
    R_mean     mean effective resistance from v to its component (Di Giovanni et al. 2023)
  Questions
    Q1  How much of a trained GCN's distant sensitivity does the topology term explain?
        Spearman(T_m, far_m) and cross-validated R^2 of far_m from T_m alone. The remainder is
        the part attributable to learned weights (the "model term"), now measured.
    Q2  Does T_m add to centralities + radius (CV incremental R^2), and do curvature,
        resistance, Phi or Phi_G add to T_m?
    Q3  How do the cited encoder-independent quantities relate to the framework's descriptors?
        Spearman of BFC, R_mean, T_m with Phi (embedding), Phi_G (graph metric), centralities.
Requires: s00, s02, s04 outputs for the dataset.
Outputs:  results/instantiations/t01_oversquashing_<ds>.json, results/instantiations/arrays/t01_nodeq_<ds>.npz
Runtime:  ~1-3 min per dataset (CPU).
"""
import numpy as np
from common import (ARR, DISPLAY, FEATURES, OUT, bfs_rows_iter, cli_datasets, done, load_csr, load_exact,
                    load_features, load_main_embedding, log, r3, radius, spearman, write_json)
from common2 import gcn_operator, balanced_forman_node, mean_effective_resistance, outcome_stats, topology_far_share


def node_quantities(ds, rp, ci):
    """Per-node BFC, resistance and T_m for ALL nodes (cached; reused by t02)."""
    p = ARR / f"t01_nodeq_{ds}.npz"
    if p.exists():
        return dict(np.load(p))
    N = len(rp) - 1
    log(f"[{ds}] curvature, resistance and topology terms for {N} nodes")
    bfc_mean, bfc_min = balanced_forman_node(rp, ci)
    R = mean_effective_resistance(rp, ci)
    T = {m: np.zeros(N) for m in (3, 4, 8)}
    Ah = gcn_operator(rp, ci)
    for rows, D in bfs_rows_iter(rp, ci, np.arange(N), block=512):
        for m, v in topology_far_share(rp, ci, rows, (3, 4, 8), D, Ah=Ah).items():
            T[m][rows] = v
    out = {"BFC_mean": bfc_mean, "BFC_min": bfc_min, "R_mean": R, "T3": T[3], "T4": T[4], "T8": T[8]}
    np.savez_compressed(p, **out)
    return out


def main():
    for ds in cli_datasets(["cora", "citeseer"]):
        out = OUT / f"t01_oversquashing_{ds}.json"
        if done(out):
            log(f"[{ds}] t01 already done")
            continue
        rp, ci = load_csr(ds)
        q = node_quantities(ds, rp, ci)
        s02 = np.load(ARR / f"s02_outcomes_{ds}.npz")
        targets = s02["targets"]
        ex = load_exact(ds)
        z, c = load_main_embedding(ds)
        X7 = load_features(ds)
        preds = {"Phi": ex["phi"], "Phi_G": np.load(ARR / f"phiG_{ds}.npz")["phiG"],
                 "radius": radius(z, c), "total_mass": ex["W"], **q}
        preds.update({f: X7[:, j] for j, f in enumerate(FEATURES)})
        logdeg = np.log1p(np.diff(rp)).astype(float)
        res = {"dataset": DISPLAY[ds], "n_targets": int(len(targets))}

        # Q1 / Q2 on the measured distant-sensitivity shares
        base = FEATURES + ["radius"]
        for L in (4, 8):
            y = s02[f"far{L}"]
            Tm = f"T{L}"
            st = outcome_stats(preds, y, targets, base_keys=[Tm], controls=logdeg,
                               extras={"+Phi": ["Phi"], "+Phi_G": ["Phi_G"], "+BFC": ["BFC_mean", "BFC_min"],
                                       "+R_mean": ["R_mean"], "+centralities+radius": base})
            from s02_model_behaviour import cv_increment
            # R^2 of far_L from T_L alone (CV), and incremental value of T_L over centralities + radius
            only = cv_increment(np.ones((len(targets), 1)), {"T_only": preds[Tm][targets][:, None]}, y)
            over = cv_increment(np.column_stack([preds[k][targets] for k in base]),
                                {"+T": preds[Tm][targets][:, None],
                                 "+T+Phi": np.column_stack([preds[Tm][targets], preds["Phi"][targets]])}, y)
            st["T_alone_cv_r2"] = {mdl: r3(v["base_r2_mean"] + v["delta_r2_mean"]) for mdl, v in only["T_only"].items()}
            st["over_centralities_radius"] = over
            res[f"far{L}"] = st
            log(f"[{ds}] far{L}: rho(T{L}, measured) = {st['spearman'][Tm]:.3f}; "
                f"CV R2 of T alone: lin {st['T_alone_cv_r2']['linear']:.3f} / XGB {st['T_alone_cv_r2']['xgb']:.3f}; "
                f"+T over centr+radius (XGB) {over['+T']['xgb']['delta_r2_mean']:+.4f}; "
                f"+Phi over T (XGB) {st['incremental_r2']['+Phi']['xgb']['delta_r2_mean']:+.4f}")

        # Q3: how the cited encoder-independent quantities relate to the framework's descriptors
        keys = ["Phi", "Phi_G", "T3", "T4", "T8", "BFC_mean", "BFC_min", "R_mean", "radius", "total_mass"] + FEATURES
        allidx = np.arange(len(rp) - 1)
        res["correlation_matrix_all_nodes"] = {a: {b: r3(spearman(preds[a][allidx], preds[b][allidx]))
                                                   for b in keys} for a in keys}
        m = res["correlation_matrix_all_nodes"]
        log(f"[{ds}] rho(Phi, BFC_mean)={m['Phi']['BFC_mean']}, rho(Phi_G, BFC_mean)={m['Phi_G']['BFC_mean']}, "
            f"rho(Phi, R_mean)={m['Phi']['R_mean']}, rho(Phi_G, T4)={m['Phi_G']['T4']}")
        write_json(res, out)


if __name__ == "__main__":
    main()
