"""
s06_shallow_embeddings.py -- embeddings from OUTSIDE the GNN-autoencoder pipeline.
(Paper: Table 3B, Appendix E.1; Poincare and Euclidean versions of one objective.)

For Cora, Citeseer and GO DAG, trains shallow embeddings with the Poincare-embedding
objective of Nickel & Kiela (2017): no encoder, no node features, one free vector per node,
loss = softmax over (true neighbour, 20 uniform negatives) of -d(u, .). Two geometries with
the same objective, dimension 16 and seed:
    poincare   Poincare ball, c = 1 (geoopt ManifoldParameter, RiemannianAdam)
    euclidean  R^16 (same optimizer, which reduces to Adam)
Then, for each embedding: distortion and MAP against the shortest-path metric (as s01),
the exact descriptor at K* (delta = 1, eps = 1/50, the paper's caps), its Spearman
agreement with the main-embedding Phi, the encoder-free Phi_G (s04), the HVGAE seeds and
grid cells of Table 3 (where cached), and the Table 4 distinctiveness analysis.

Outputs: results/instantiations/s06_shallow_<ds>.json, results/instantiations/arrays/shallow_<ds>_<geometry>.npz
Runtime: ~1-3 min per embedding on GPU for Cora/Citeseer, ~5-10 min for GO DAG
         (much slower on CPU; set OG_SHALLOW_EPOCHS lower to test).
Usage:   python s06_shallow_embeddings.py [--datasets cora,citeseer,go_dag]
"""
import os
import time
import numpy as np
from common import (ARR, CAPS, DELTA, DISPLAY, OUT, REPO, centrality_profile, cli_datasets, distortion,
                    done, exact_phi, kstar, load_csr, load_exact, load_features, log, louvain,
                    metric_fns, r3, reconstruct, spearman, write_json)

EPOCHS = int(os.environ.get("OG_SHALLOW_EPOCHS", 300))
DIM, NEG, BATCH, LR, BURN = 16, 20, 1024, 0.01, 10


def train_shallow(rp, ci, geometry, seed=0, dev="cpu"):
    import torch
    import geoopt
    torch.manual_seed(seed)
    N = len(rp) - 1
    src = torch.from_numpy(np.repeat(np.arange(N), np.diff(rp))).to(dev)
    dst = torch.from_numpy(ci).to(dev)
    E = len(ci)
    if geometry == "poincare":
        ball = geoopt.PoincareBall(c=1.0)
        emb = geoopt.ManifoldParameter(torch.empty(N, DIM, device=dev).uniform_(-1e-3, 1e-3), manifold=ball)
        dist = lambda a, b: ball.dist(a, b)
    else:
        emb = torch.nn.Parameter(torch.empty(N, DIM, device=dev).uniform_(-1e-3, 1e-3))
        dist = lambda a, b: (a - b).norm(dim=-1)
    opt = geoopt.optim.RiemannianAdam([emb], lr=LR)
    t0 = time.time()
    for ep in range(EPOCHS):
        for g in opt.param_groups:
            g["lr"] = LR / 10 if ep < BURN else LR
        perm = torch.randperm(E, device=dev)
        tot = 0.0
        for a in range(0, E, BATCH):
            idx = perm[a:a + BATCH]
            u, v = src[idx], dst[idx]
            neg = torch.randint(0, N, (len(idx), NEG), device=dev)
            cand = torch.cat([v[:, None], neg], 1)                       # [B, 1 + NEG]
            d = dist(emb[u][:, None, :].expand(-1, cand.shape[1], -1), emb[cand])
            loss = torch.nn.functional.cross_entropy(-d, torch.zeros(len(idx), dtype=torch.long, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 50 == 0 or ep == EPOCHS - 1:
            log(f"    {geometry} epoch {ep:3d} loss {tot / E:.4f} ({time.time() - t0:.0f}s)")
    return emb.detach().cpu().double().numpy()


def main():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for ds in cli_datasets(["cora", "citeseer", "go_dag"]):
        out = OUT / f"s06_shallow_{ds}.json"
        if done(out):
            log(f"[{ds}] s06 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        K = kstar(ds)
        X = load_features(ds)
        comms = louvain(ds, rp, ci, N)
        src = np.repeat(np.arange(N), np.diff(rp))
        try:
            main_phi = load_exact(ds)["phi"]
        except FileNotFoundError:
            main_phi = None
        gp = ARR / f"phiG_{ds}.npz"
        phiG = np.load(gp)["phiG"] if gp.exists() else None
        rnpz = REPO / "embedding_ablation" / "embeddings" / f"robust_{ds}_phis.npz"
        robust = dict(np.load(rnpz)) if rnpz.exists() else {}
        res = {"dataset": DISPLAY[ds], "N": N, "K_star": K, "epochs": EPOCHS, "dim": DIM,
               "objective": "Nickel & Kiela (2017) softmax over 1 positive + 20 uniform negatives"}
        phis = {}
        for geometry in ("poincare", "euclidean"):
            p = ARR / f"shallow_{ds}_{geometry}.npz"
            if p.exists() and os.environ.get("OG_FORCE") != "1":
                x = np.load(p)["x"]
                log(f"[{ds}] {geometry}: cached embedding")
            else:
                log(f"[{ds}] training shallow {geometry} embedding on {dev} ({EPOCHS} epochs)")
                x = train_shallow(rp, ci, geometry, dev=dev)
                np.savez_compressed(p, x=x)
            pair, rows = metric_fns(geometry, x, 1.0)
            dist = distortion(rows, rp, ci)
            edge_w = np.exp(-DELTA * pair(src, ci))
            phi = exact_phi(rp, ci, edge_w, np.arange(N), lambda r: np.exp(-DELTA * rows(r)), [K],
                            cap=CAPS[ds], block=2048)[K]
            phis[geometry] = phi
            entry = {"distortion": dist, "mean_edge_length": r3(pair(src, ci).mean()),
                     "rho_vs_main_phi": spearman(phi, main_phi) if main_phi is not None else None,
                     "rho_vs_phiG": spearman(phi, phiG) if phiG is not None else None,
                     "rho_vs_grid_cells": {k: spearman(phi, v) for k, v in robust.items()},
                     "centralities": centrality_profile(X, phi),
                     "reconstruction_classical7": reconstruct(X, phi, comms)}
            res[geometry] = entry
            log(f"[{ds}] {geometry}: MAP {dist['MAP']}, D_avg {dist['D_avg']}, rho(dist) {dist['spearman_dist']:.3f}; "
                f"rho vs main Phi {entry['rho_vs_main_phi']}, vs Phi_G {entry['rho_vs_phiG']}; "
                f"best centrality {entry['centralities']['best']} {entry['centralities']['best_rho']:.3f}")
        res["rho_poincare_vs_euclidean"] = spearman(phis["poincare"], phis["euclidean"])
        write_json(res, out)


if __name__ == "__main__":
    main()
