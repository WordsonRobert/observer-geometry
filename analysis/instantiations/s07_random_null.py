"""
s07_random_null.py -- the distinctiveness analysis on the random-embedding descriptor.
(Paper: Section 6.6, Table 24.)

Phi is computed exactly (Proposition 2, K*, delta = 1, eps = 1/50) on an untrained
N(0, 1) embedding in R^16 (seed 0; the random null of Table 3), and the Table 4 analysis
(best single centrality; linear and XGBoost reconstruction from the seven centralities,
random split and Louvain-community holdout) is run on it and, under the identical protocol and
node set, on the exact descriptor of the trained embedding. The contrast answers the question
directly: if centralities fail to recover random-embedding Phi as well, "not recovered by
centralities" is not by itself evidence of graph structure; what matters is the gap.

No neighbour cap (the null is not tied to the simulator). ogbn-arXiv uses the 12,000-node
radius-stratified sample of closer_baselines.py.

Outputs: results/instantiations/s07_random_null_<ds>.json, results/instantiations/arrays/phi_random_<ds>.npz
Runtime: seconds to a few minutes per dataset.
Usage:   python s07_random_null.py [--datasets cora,citeseer]
"""
import numpy as np
from common import (ARR, DELTA, DISPLAY, OUT, centrality_profile, cli_datasets, done, euclid_pairs,
                    euclid_rows, exact_phi, kstar, load_csr, load_exact, load_features, log,
                    louvain, node_sample, reconstruct, spearman, write_json)


def main():
    for ds in cli_datasets():
        out = OUT / f"s07_random_null_{ds}.json"
        if done(out):
            log(f"[{ds}] s07 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        K = kstar(ds)
        S = node_sample(ds, N)
        rng = np.random.RandomState(0)
        x = rng.randn(N, 16)
        src = np.repeat(np.arange(N), np.diff(rp))
        edge_w = np.exp(-DELTA * euclid_pairs(x, src, ci))
        log(f"[{ds}] N={N} K*={K} sources={len(S)}: exact Phi on the random embedding")
        phis = exact_phi(rp, ci, edge_w, S, lambda rows: np.exp(-DELTA * euclid_rows(x, rows)), [K],
                         cap=None, block=2048 if N <= 30000 else 512)
        phi_rand = phis[K]
        np.savez_compressed(ARR / f"phi_random_{ds}.npz", sources=S, phi=phi_rand)

        X = load_features(ds)[S]
        comms = louvain(ds, rp, ci, N)
        Ssel = S if len(S) < N else None
        res = {"dataset": DISPLAY[ds], "N": N, "n_sources": int(len(S)), "K_star": K,
               "random_embedding": {"centralities": centrality_profile(X, phi_rand),
                                    "reconstruction_classical7": reconstruct(X, phi_rand, comms, S=Ssel)}}
        try:
            phi_tr = load_exact(ds)["phi"][S]
            res["trained_embedding_exact"] = {"centralities": centrality_profile(X, phi_tr),
                                              "reconstruction_classical7": reconstruct(X, phi_tr, comms, S=Ssel)}
            res["rho_random_vs_trained"] = spearman(phi_rand, phi_tr)
        except FileNotFoundError as e:
            log(f"[{ds}] {e}; trained comparison skipped")
        rr = res["random_embedding"]["reconstruction_classical7"]["random"]
        log(f"[{ds}] random-embedding Phi: best |rho| {abs(res['random_embedding']['centralities']['best_rho']):.3f}, "
            f"XGB R2 {rr['xgb_r2']:.3f}, rank rec {rr['xgb_rank_recovery']:.3f}")
        if "trained_embedding_exact" in res:
            tr = res["trained_embedding_exact"]["reconstruction_classical7"]["random"]
            log(f"[{ds}] trained Phi (same protocol): XGB R2 {tr['xgb_r2']:.3f}, rank rec {tr['xgb_rank_recovery']:.3f}")
        write_json(res, out)


if __name__ == "__main__":
    main()
