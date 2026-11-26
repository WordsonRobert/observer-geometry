"""
s03_tables.py -- every real-graph number of Sections 6.5-6.6 computed on the EXACT
descriptor, next to the Monte Carlo estimate (M = 3), with baselines from the same embedding
(hyperbolic radius, the unnormalized mass). (Paper: Table 4, Tables 31-35.)

Per dataset, for phi in {mc (published, M = 3), exact (Proposition 2)}:
  * Spearman with the seven centralities and the best one        (Table 4, column 1)
  * Spearman with hyperbolic radius                                (Section 6.5)
  * reconstruction from the seven centralities: linear R^2, XGBoost R^2, rank recovery
    (random split) and XGBoost R^2 under the Louvain-community holdout (Table 4)
  * + radius as an eighth feature                                  (Table 4, last column)
and, for the exact descriptor only, the same-embedding baselines:
  * radius alone, total kernel mass mu(s, V) alone, radius + mu(s, V)
  * Spearman with the unnormalized descriptor Phi_K = mu(s, V) * Phi~_K
Cross-dataset transfer (Appendix F.4 protocol) is recomputed for both versions.

The MC rows reproduce the Monte Carlo version of Table 4 up to the Louvain partition (built here from
the transition-kernel graph; the paper's came from run_everything.get_graph), so they double
as a check that this script matches the paper's protocol.

Outputs: results/instantiations/s03_tables_<ds>.json, results/instantiations/s03_transfer.json
Runtime: ~1-2 min per small graph; ~15-25 min on ogbn-arXiv (XGBoost on 169k rows).
Usage:   python s03_tables.py [--datasets cora,citeseer] [--no-transfer]
"""
import sys
import numpy as np
from common import (DISPLAY, OUT, centrality_profile, cli_datasets, done, load_csr, load_exact,
                    load_features, load_main_embedding, load_mc_phi, log, louvain, r3, radius,
                    reconstruct, spearman, write_json)


def table_row(X, y, comms, extra=None):
    rec = reconstruct(X, y, comms)
    row = {"centralities": centrality_profile(X, y),
           "linear_r2": rec["random"]["linear_r2"], "xgb_r2": rec["random"]["xgb_r2"],
           "rank_recovery": rec["random"]["xgb_rank_recovery"],
           "community_xgb_r2": rec.get("community", {}).get("xgb_r2"),
           "full": rec}
    if extra is not None:
        row["plus_radius"] = reconstruct(np.column_stack([X, extra]), y, None)["random"]
    return row


def transfer(phis_by_ds, feats_by_ds):
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor
    def z(X):
        s = X.std(0, keepdims=True); s[s < 1e-12] = 1
        return (X - X.mean(0, keepdims=True)) / s
    def rk(y):
        return np.argsort(np.argsort(y)) / max(len(y) - 1, 1)
    keys = list(phis_by_ds)
    data = {k: (z(feats_by_ds[k]), rk(phis_by_ds[k])) for k in keys}
    M, held = {}, {}
    for a in keys:
        Xa, ya = data[a]
        models = [XGBRegressor(n_estimators=300, max_depth=6, random_state=s, verbosity=0).fit(Xa, ya)
                  for s in range(3)]
        M[a] = {}
        for b in keys:
            Xb, yb = data[b]
            rh = [spearmanr(yb, m.predict(Xb))[0] for m in models]
            r2 = [r2_score(yb, m.predict(Xb)) for m in models]
            M[a][b] = {"spearman": r3(np.mean(rh)), "r2": r3(np.mean(r2))}
        rh = []
        for s in range(3):
            tr, te = train_test_split(np.arange(len(ya)), test_size=0.2, random_state=s)
            p = XGBRegressor(n_estimators=300, max_depth=6, random_state=s, verbosity=0).fit(Xa[tr], ya[tr]).predict(Xa[te])
            rh.append(spearmanr(ya[te], p)[0])
        held[a] = r3(np.mean(rh))
    off = [M[a][b]["spearman"] for a in keys for b in keys if a != b]
    neg = sum(1 for a in keys for b in keys if a != b and M[a][b]["r2"] < 0)
    return {"matrix": M, "heldout_within": held,
            "mean_cross_spearman": r3(np.mean(off)), "max_cross_spearman": r3(max(off)),
            "mean_heldout_within": r3(np.mean(list(held.values()))),
            "mean_in_sample": r3(np.mean([M[k][k]["spearman"] for k in keys])),
            "n_negative_r2": int(neg), "n_cross": len(off)}


def main():
    names = cli_datasets()
    mc_all, ex_all, X_all = {}, {}, {}
    for ds in names:
        out = OUT / f"s03_tables_{ds}.json"
        mc, K = load_mc_phi(ds)
        X = load_features(ds)
        try:
            ex = load_exact(ds)
        except FileNotFoundError as e:
            log(f"[{ds}] {e}; skipped")
            continue
        mc_all[ds], ex_all[ds], X_all[ds] = mc, ex["phi"], X
        if done(out):
            log(f"[{ds}] s03 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        z, c = load_main_embedding(ds)
        r = radius(z, c)
        comms = louvain(ds, rp, ci, N)
        log(f"[{ds}] N={N} K*={K}: Table 4 rows (MC, exact)")
        res = {"dataset": DISPLAY[ds], "N": N, "K_star": K,
               "rho_exact_vs_mc": spearman(ex["phi"], mc),
               "mc": dict(table_row(X, mc, comms, r), radius_rho=spearman(mc, r)),
               "exact": dict(table_row(X, ex["phi"], comms, r), radius_rho=spearman(ex["phi"], r))}
        y, W = ex["phi"], ex["W"]
        log(f"[{ds}] same-embedding baselines (exact)")
        res["exact"]["same_embedding_baselines"] = {
            "rho_total_mass": spearman(y, W),
            "rho_unnormalized_phi": spearman(y, W * y),
            "rho_expected_hidden_count": spearman(y, ex["hidden_count"]),
            "radius_only": reconstruct(r[:, None], y, comms),
            "total_mass_only": reconstruct(np.log(W)[:, None], y, comms),
            "radius_plus_total_mass": reconstruct(np.column_stack([r, np.log(W)]), y, comms),
            "classical_plus_radius_plus_total_mass": reconstruct(np.column_stack([X, r, np.log(W)]), y, comms),
        }
        for k in ("mc", "exact"):
            t = res[k]
            log(f"[{ds}] {k:5s}: best {t['centralities']['best']} {t['centralities']['best_rho']:.3f} | "
                f"lin {t['linear_r2']:.3f} xgb {t['xgb_r2']:.3f} rr {t['rank_recovery']:.3f} "
                f"comm {t['community_xgb_r2']} +rad {t['plus_radius']['xgb_r2']:.3f} | radius rho {t['radius_rho']:.3f}")
        write_json(res, out)

    if "--no-transfer" not in sys.argv and len(mc_all) >= 2:
        tout = OUT / "s03_transfer.json"
        if done(tout) and set(__import__("json").load(open(tout)).get("datasets", [])) == set(mc_all):
            log("s03 transfer already done")
        else:
            log(f"cross-dataset transfer on {list(mc_all)}")
            write_json({"datasets": list(mc_all), "mc": transfer(mc_all, X_all),
                        "exact": transfer(ex_all, X_all)}, tout)


if __name__ == "__main__":
    main()
