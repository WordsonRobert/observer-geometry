"""
t03_inference.py -- does a small hidden fraction mean that global properties of the graph
are inferable from the observed vertices? (Paper: Section 6.7, Appendix A.17.)

PLAN (fixed before running):
  Observer's local view = the vertices its K* walks observe, weighted by their exact
  observation probabilities pi_u = 1 - (1 - p_u)^K* (Proposition 2), for the embedding
  instantiation (Phi) and for the graph-metric instantiation (Phi_G).
  Global targets the observer tries to infer from its view:
    E_label   total-variation distance between the pi-weighted class distribution of the
              observed vertices and the class distribution of the whole graph   (Cora, Citeseer)
    E_degree  Kolmogorov-Smirnov distance between the pi-weighted degree distribution of the
              observed vertices and the degree distribution of the whole graph   (all graphs)
  Hypothesis implied by the interpretation: lower Phi -> lower error, i.e. Spearman(Phi, E) > 0,
  also after controlling for the expected number of observed vertices E|O_K| (more vertices
  trivially help).
  Reported: Spearman and partial Spearman (given E|O_K| and log degree) of Phi, Phi_G,
  E|O_K| and degree with each error.
Requires: s00 (exact cache), s04. Outputs: results/instantiations/t03_inference_<ds>.json
Runtime: ~1 min per small graph; ogbn-arXiv uses the 12,000-node sample.
"""
import numpy as np
from common import (ARR, DELTA, DISPLAY, OUT, cli_datasets, done, exact_npz_path, kstar, load_csr,
                    load_exact, log, node_sample, partial_spearman, r3, spearman, write_json)
from common2 import planetoid, visit_probs


def view_errors(ptr, U, P, K, sources, labels, deg, n_classes):
    """pi-weighted class TV distance and degree KS distance for each source."""
    g_lab = np.bincount(labels, minlength=n_classes) / len(labels) if labels is not None else None
    dsort = np.sort(deg)
    grid = np.unique(deg)
    G_cdf = np.searchsorted(dsort, grid, side="right") / len(deg)
    E_lab = np.full(len(sources), np.nan)
    E_deg = np.zeros(len(sources))
    n_obs = np.zeros(len(sources))
    for i in range(len(sources)):
        u = U[ptr[i]:ptr[i + 1]]
        pi = 1 - (1 - np.clip(P[ptr[i]:ptr[i + 1]], 0, 1)) ** K
        n_obs[i] = pi.sum()
        w = pi / pi.sum()
        if labels is not None:
            h = np.bincount(labels[u], weights=w, minlength=n_classes)
            E_lab[i] = 0.5 * np.abs(h - g_lab).sum()
        order = np.argsort(deg[u])
        du, wu = deg[u][order], np.cumsum(w[order])
        idx = np.searchsorted(du, grid, side="right") - 1
        F = np.where(idx >= 0, wu[np.clip(idx, 0, None)], 0.0)
        E_deg[i] = np.abs(F - G_cdf).max()
    return E_lab, E_deg, n_obs


def main():
    for ds in cli_datasets():
        out = OUT / f"t03_inference_{ds}.json"
        if done(out):
            log(f"[{ds}] t03 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        K = kstar(ds)
        S = node_sample(ds, N)
        deg = np.diff(rp).astype(float)
        labels, ncls = None, 0
        if ds in ("cora", "citeseer"):
            labels = planetoid(ds).y.numpy()
            ncls = int(labels.max()) + 1
        res = {"dataset": DISPLAY[ds], "N": N, "K_star": K, "n_sources": int(len(S))}
        # embedding instantiation: visit probabilities from the exact cache
        d = np.load(exact_npz_path(ds))
        ptr_all, U_all, P_all = d["ptr"], d["U"], d["P"]
        sel = [(ptr_all[s], ptr_all[s + 1]) for s in S]
        ptr = np.concatenate([[0], np.cumsum([b - a for a, b in sel])])
        U = np.concatenate([U_all[a:b] for a, b in sel]).astype(np.int64)
        P = np.concatenate([P_all[a:b] for a, b in sel]).astype(np.float64)
        E_emb = view_errors(ptr, U, P, K, S, labels, deg, ncls)
        phi = load_exact(ds)["phi"][S]
        # graph-metric instantiation: uniform non-backtracking walk
        ptrG, UG, PG = visit_probs(rp, ci, np.full(len(ci), np.exp(-DELTA)), S, cap=None)
        EG = view_errors(ptrG, UG, PG, K, S, labels, deg, ncls)
        phiG = np.load(ARR / f"phiG_{ds}.npz")
        gmap = {int(s): i for i, s in enumerate(phiG["sources"])}
        phiG = phiG["phiG"][[gmap[int(s)] for s in S]]
        logdeg = np.log1p(deg[S])
        for inst, (E_lab, E_deg, n_obs), ph in [("embedding", E_emb, phi), ("graph_metric", EG, phiG)]:
            ctrl = np.column_stack([n_obs, logdeg])
            r = {"mean_observed_vertices": r3(n_obs.mean())}
            for ename, E in [("E_label", E_lab), ("E_degree", E_deg)]:
                if np.all(np.isnan(E)):
                    continue
                r[ename] = {"mean": r3(np.nanmean(E)),
                            "spearman_phi": spearman(ph, E), "partial_phi_given_nobs_logdeg": partial_spearman(ph, E, ctrl),
                            "spearman_nobs": spearman(n_obs, E), "spearman_degree": spearman(deg[S], E)}
                log(f"[{ds}] {inst:12s} {ename}: rho(Phi, error) = {r[ename]['spearman_phi']:+.3f}, "
                    f"partial = {r[ename]['partial_phi_given_nobs_logdeg']:+.3f}, rho(E|O|, error) = {r[ename]['spearman_nobs']:+.3f}")
            res[inst] = r
        write_json(res, out)


if __name__ == "__main__":
    main()
