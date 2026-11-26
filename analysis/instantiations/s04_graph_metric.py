"""
s04_graph_metric.py -- the encoder-free instantiation: X = (V, d_G), phi = identity.

Same observation process and region functional as Section 4, with the graph's own
shortest-path metric in place of the learned embedding: every edge has d_G = 1, so the walk
is the uniform non-backtracking walk with the same eps = 1/50 threshold and step cap, and
mu(s, H) = sum_{u in H} exp(-delta * d_G(s, u)). There is no encoder, so distortion is zero
by construction. (Paper: Section 6.3, Table 1, Appendix A.14.)

Reports, per dataset (all nodes; the 12,000-node radius-stratified sample on ogbn-arXiv):
  * Spearman of Phi_G with each classical centrality, with mu_G(s, V) (the exponential
    harmonic-type centrality sum_u exp(-d_G(s, u))) and with the embedding descriptor Phi;
  * reconstruction of Phi_G from the seven centralities (random split and community holdout).
No neighbour cap: with uniform transitions every step out of a vertex of degree > 51 already
has probability below eps, so a cap of 256 would be inert.

Outputs: results/instantiations/s04_graph_metric_<ds>.json, results/instantiations/arrays/phiG_<ds>.npz (sources, phiG, WG)
Runtime: seconds (Cora, Citeseer); minutes (GO DAG, STRING-PPI); ~10-30 min (ogbn-arXiv,
dominated by BFS, parallel over OG_WORKERS processes).
Usage: python s04_graph_metric.py [--datasets cora,citeseer]
"""
import numpy as np
from common import (ARR, DELTA, DISPLAY, N_WORKERS, OUT, bfs_rows_iter, centrality_profile, cli_datasets,
                    done, exact_phi, kstar, load_csr, load_exact, load_features, load_mc_phi,
                    log, louvain, node_sample, reconstruct, spearman, write_json)


def main():
    for ds in cli_datasets():
        out = OUT / f"s04_graph_metric_{ds}.json"
        if done(out):
            log(f"[{ds}] s04 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        K = kstar(ds)
        S = node_sample(ds, N)
        log(f"[{ds}] N={N} K*={K} sources={len(S)}: BFS + exact enumeration on the graph metric")

        # kernel rows exp(-delta d_G(s, .)) from BFS, split into sub-blocks for the workers
        def mass_rows(rows):
            sub = max(16, int(np.ceil(len(rows) / max(N_WORKERS, 1))))
            D = np.vstack([D for _, D in bfs_rows_iter(rp, ci, rows, block=sub)]).astype(np.float64)
            return np.where(np.isfinite(D), np.exp(-DELTA * D), 0.0)
        edge_w = np.full(len(ci), np.exp(-DELTA * 1.0))
        block = 2048 if N <= 30000 else 512          # 512 x 169k float64 = 0.7 GB per block
        phis, parts = exact_phi(rp, ci, edge_w, S, mass_rows, [K], cap=None, block=block,
                                return_parts=True)
        phiG, WG = phis[K], parts["W"]
        np.savez_compressed(ARR / f"phiG_{ds}.npz", sources=S, phiG=phiG, WG=WG)

        X = load_features(ds)[S]
        res = {"dataset": DISPLAY[ds], "N": N, "n_sources": int(len(S)), "K_star": K,
               "frames_mean": parts["frames_mean"], "reached_mean": parts["reached_mean"],
               "centralities": centrality_profile(X, phiG),
               "rho_with_muG_total_mass": spearman(phiG, WG)}
        try:
            ex = load_exact(ds)["phi"][S]
            res["rho_with_embedding_phi_exact"] = spearman(phiG, ex)
        except FileNotFoundError:
            res["rho_with_embedding_phi_exact"] = None
        res["rho_with_embedding_phi_mc"] = spearman(phiG, load_mc_phi(ds)[0][S])
        comms = louvain(ds, rp, ci, N)
        res["reconstruction_classical7"] = reconstruct(X, phiG, comms, S=S if len(S) < N else None)
        log(f"[{ds}] best centrality {res['centralities']['best']} "
            f"rho={res['centralities']['best_rho']:.3f}; rho(PhiG, muG)={res['rho_with_muG_total_mass']:.3f}; "
            f"rho(PhiG, Phi_emb)={res['rho_with_embedding_phi_mc']:.3f}; "
            f"recon {res['reconstruction_classical7']}")
        write_json(res, out)


if __name__ == "__main__":
    main()
