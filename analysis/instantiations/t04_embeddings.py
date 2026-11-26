"""
t04_embeddings.py -- one table across embedding families, geometries and seeds.
(Paper: Table 2B, Section 6.5, Appendix A.13.)

PLAN (fixed before running). For Cora, Citeseer and GO DAG, the embeddings are
  main            the HVGAE embedding of the paper (Lorentz, selected curvature)
  sage_<geom>_s<k> GraphSAGE autoencoder, Table 2A protocol, geom in {lorentz, poincare,
                  euclidean}, seeds 0-2 (embeddings saved this time)
  shallow_<geom>_s<k>  Nickel & Kiela objective, no encoder, geom in {poincare, euclidean},
                  seeds 0-2 (seed 0 from s06)
  lmds            landmark MDS of the shortest-path metric (training-free, Euclidean, 16-d)
  random          untrained N(0, 1) in R^16
and the encoder-free descriptor Phi_G (s04). For every embedding:
  distortion (rank correlation of distances, D_avg, MAP; 500 sampled sources), exact Phi at K*,
  the Table 3 analysis (best single centrality, linear / XGBoost R^2, rank recovery, community
  holdout, + distance from the origin), Spearman with Phi_G and with the main Phi.
Then:
  F1  seed floor within each family, and agreement between families (is the GNN-vs-shallow
      gap larger than the seed noise of each family?);
  F2  hyperbolic vs Euclidean within the SAGE and shallow families on every metric above;
  F3  across all embeddings: Spearman of faithfulness (distance rank correlation, MAP) with
      (a) agreement rho(Phi_E, Phi_G) and (b) predictability from centralities (XGBoost R^2).
      Hypothesis: the more faithful the embedding, the closer Phi_E is to Phi_G and the more
      it is recoverable from classical centralities -- i.e. distinctness tracks distortion.
Requires: s00, s04, s06. GPU recommended (12 encoder trainings + 4 shallow per dataset).
Outputs:  results/instantiations/t04_embeddings_<ds>.json (+ per-embedding cache results/instantiations/arrays/t04_<ds>_*.npz)
Runtime:  ~5 min (Cora, Citeseer), ~15-25 min (GO DAG) on a laptop GPU.
"""
import json
import os
import numpy as np
from common import (ARR, CAPS, DELTA, DISPLAY, OUT, centrality_profile, cli_datasets, distortion, done,
                    exact_phi, kstar, load_csr, load_exact, load_features, load_main_embedding, log,
                    louvain, metric_fns, r3, reconstruct, spearman, write_json)
from common2 import landmark_mds, node_features, origin_distance, train_flexible

SEEDS = (0, 1, 2)


def embeddings_for(ds, rp, ci, dev):
    """Yields (name, kind, x, c), training/loading lazily and caching coordinates."""
    import torch
    z, c = load_main_embedding(ds)
    yield "main", "lorentz", z, c
    feats, ei = None, None
    for geom in ("lorentz", "poincare", "euclidean"):
        for s in SEEDS:
            name = f"sage_{geom}_s{s}"
            p = ARR / f"t04_{ds}_{name}.npz"
            if p.exists():
                x = np.load(p)["x"]
            else:
                if feats is None:
                    feats = node_features(ds, rp, ci)
                    ei = torch.from_numpy(np.vstack([np.repeat(np.arange(len(rp) - 1), np.diff(rp)), ci])).long()
                log(f"[{ds}] training {name}")
                x = train_flexible(feats, ei, geom, s, dev)
                np.savez_compressed(p, x=x)
            yield name, geom, x, 1.0
    from s06_shallow_embeddings import train_shallow
    for geom in ("poincare", "euclidean"):
        for s in SEEDS:
            name = f"shallow_{geom}_s{s}"
            p = ARR / (f"shallow_{ds}_{geom}.npz" if s == 0 else f"t04_{ds}_{name}.npz")
            if p.exists():
                x = np.load(p)["x"]
            else:
                log(f"[{ds}] training {name}")
                x = train_shallow(rp, ci, geom, seed=s, dev=dev)
                np.savez_compressed(p, x=x)
            yield name, geom, x, 1.0
    p = ARR / f"t04_{ds}_lmds.npz"
    if p.exists():
        x = np.load(p)["x"]
    else:
        log(f"[{ds}] landmark MDS")
        x = landmark_mds(rp, ci)
        np.savez_compressed(p, x=x)
    yield "lmds", "euclidean", x, 1.0
    yield "random", "euclidean", np.random.RandomState(0).randn(len(rp) - 1, 16), 1.0


def evaluate(ds, name, kind, x, c, rp, ci, K, X7, comms, phiG, main_phi):
    cache = ARR / f"t04_{ds}_{name}_eval.json"
    if cache.exists() and os.environ.get("OG_FORCE") != "1":
        e = json.load(open(cache))
        e["phi"] = np.load(ARR / f"t04_{ds}_{name}_phi.npy")
        return e
    N = len(rp) - 1
    pair, rows = metric_fns(kind, x, c)
    src = np.repeat(np.arange(N), np.diff(rp))
    dist = distortion(rows, rp, ci, n_sources=500)
    phi = exact_phi(rp, ci, np.exp(-DELTA * pair(src, ci)), np.arange(N),
                    lambda r: np.exp(-DELTA * rows(r)), [K], cap=CAPS[ds], block=2048)[K]
    od = origin_distance(kind, x, c)
    rec = reconstruct(X7, phi, comms)
    rec_od = reconstruct(np.column_stack([X7, od]), phi, None)["random"]
    e = {"kind": kind, "distortion": dist, "mean_edge_length": r3(pair(src, ci).mean()),
         "centralities": centrality_profile(X7, phi),
         "linear_r2": rec["random"]["linear_r2"], "xgb_r2": rec["random"]["xgb_r2"],
         "rank_recovery": rec["random"]["xgb_rank_recovery"],
         "community_xgb_r2": rec.get("community", {}).get("xgb_r2"),
         "plus_origin_distance_xgb_r2": rec_od["xgb_r2"],
         "rho_origin_distance": spearman(phi, od),
         "rho_phiG": spearman(phi, phiG), "rho_main": spearman(phi, main_phi)}
    with open(cache, "w") as f:
        json.dump(e, f)
    np.save(ARR / f"t04_{ds}_{name}_phi.npy", phi)
    e["phi"] = phi
    log(f"[{ds}] {name:22s} MAP {dist['MAP']:.3f} rho_d {dist['spearman_dist']:+.3f} | best {e['centralities']['best']} "
        f"{e['centralities']['best_rho']:+.3f} | XGB R2 {e['xgb_r2']:+.3f} | rho(Phi_G) {e['rho_phiG']:+.3f} rho(main) {e['rho_main']:+.3f}")
    return e


def main():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for ds in cli_datasets(["cora", "citeseer", "go_dag"]):
        out = OUT / f"t04_embeddings_{ds}.json"
        if done(out):
            log(f"[{ds}] t04 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        K = kstar(ds)
        X7 = load_features(ds)
        comms = louvain(ds, rp, ci, N)
        phiG = np.load(ARR / f"phiG_{ds}.npz")["phiG"]
        main_phi = load_exact(ds)["phi"]
        ev = {}
        for name, kind, x, c in embeddings_for(ds, rp, ci, dev):
            ev[name] = evaluate(ds, name, kind, x, c, rp, ci, K, X7, comms, phiG, main_phi)
        phis = {k: v.pop("phi") for k, v in ev.items()}
        phis["Phi_G"] = phiG
        names = list(phis)
        M = {a: {b: r3(spearman(phis[a], phis[b])) for b in names} for a in names}

        fam = {"sage_lorentz": [f"sage_lorentz_s{s}" for s in SEEDS],
               "sage_poincare": [f"sage_poincare_s{s}" for s in SEEDS],
               "sage_euclidean": [f"sage_euclidean_s{s}" for s in SEEDS],
               "shallow_poincare": [f"shallow_poincare_s{s}" for s in SEEDS],
               "shallow_euclidean": [f"shallow_euclidean_s{s}" for s in SEEDS]}
        mean_pairs = lambda A, B: r3(np.mean([M[a][b] for a in A for b in B if a != b]))
        F1 = {"seed_floor": {f: mean_pairs(m, m) for f, m in fam.items()},
              "between_families": {f"{a}|{b}": mean_pairs(fam[a], fam[b]) for i, a in enumerate(fam)
                                   for b in list(fam)[i + 1:]},
              "family_vs_main": {f: mean_pairs(m, ["main"]) for f, m in fam.items()},
              "family_vs_PhiG": {f: mean_pairs(m, ["Phi_G"]) for f, m in fam.items()},
              "lmds_vs_PhiG": M["lmds"]["Phi_G"], "lmds_vs_main": M["lmds"]["main"]}
        avg = lambda names_, key, sub=None: r3(np.mean([(ev[n][key][sub] if sub else ev[n][key]) for n in names_]))
        F2 = {f: {"MAP": avg(m, "distortion", "MAP"), "rho_dist": avg(m, "distortion", "spearman_dist"),
                  "D_avg": avg(m, "distortion", "D_avg"), "xgb_r2_from_centralities": avg(m, "xgb_r2"),
                  "best_centrality_abs_rho": r3(np.mean([abs(ev[n]["centralities"]["best_rho"]) for n in m])),
                  "rho_origin_distance": avg(m, "rho_origin_distance"), "rho_phiG": avg(m, "rho_phiG"),
                  "seed_floor": F1["seed_floor"][f]} for f, m in fam.items()}
        emb = [n for n in ev if n != "random"]
        faith = {"rho_dist": [ev[n]["distortion"]["spearman_dist"] for n in emb],
                 "MAP": [ev[n]["distortion"]["MAP"] for n in emb]}
        F3 = {f"{fk}_vs_rho_phiG": spearman(fv, [ev[n]["rho_phiG"] for n in emb]) for fk, fv in faith.items()}
        F3.update({f"{fk}_vs_xgb_r2": spearman(fv, [ev[n]["xgb_r2"] for n in emb]) for fk, fv in faith.items()})
        F3["n_embeddings"] = len(emb)
        log(f"[{ds}] F1 seed floors {F1['seed_floor']}")
        log(f"[{ds}] F1 family vs main {F1['family_vs_main']}; vs Phi_G {F1['family_vs_PhiG']}")
        log(f"[{ds}] F3 {F3}")
        write_json({"dataset": DISPLAY[ds], "K_star": K, "embeddings": ev, "agreement_matrix": M,
                    "F1_seed_and_family": F1, "F2_hyperbolic_vs_euclidean": F2, "F3_faithfulness": F3}, out)


if __name__ == "__main__":
    main()
