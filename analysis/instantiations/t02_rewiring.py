"""
t02_rewiring.py -- per-node gain from over-squashing rewiring.
(Paper: Section 6.7, Table 41.)

PLAN (fixed before running):
  Data      Cora, Citeseer, Planetoid public split; nodes outside the training set.
  Rewiring  FoSR-style first-order spectral rewiring (Karhadkar et al. 2023): starting from an
            approximation x of the second eigenvector of D^{-1/2} A D^{-1/2} (power iteration with
            deflation), repeatedly add the non-edge (u, v) minimizing x_u x_v / sqrt((1+d_u)(1+d_v))
            and refresh x by one power iteration; |E_added| = 5% of the edges.
            Control: the same number of uniformly random new edges.
  Models    GCN with L = 2 and L = 4 (s02 protocol), 10 seeds on each graph.
  Outcome   gain(v) = acc_rewired(v) - acc_original(v), mean correctness over seeds.
  Predictors  Phi, Phi_G, topology terms T3/T4/T8 (t01), balanced Forman curvature (mean, min),
            mean effective resistance, hyperbolic radius, total kernel mass, 7 centralities.
  Statistics  Spearman; partial Spearman given log degree; CV incremental R^2 over
            7 centralities + radius for +Phi, +Phi_G, +T4, +curvature, +resistance.
  Primary   GCN-2 FoSR gain: Spearman(Phi, gain) and Delta R^2 (+Phi, XGBoost). Secondary:
            the same for curvature, resistance and T4, and the random control as a reference.
Requires: s00, s02, s04, t01 outputs for the dataset. GPU recommended.
Outputs:  results/instantiations/t02_rewiring_<ds>.json, results/instantiations/arrays/t02_gain_<ds>.npz
Runtime:  ~5-10 min per dataset on GPU.
"""
import os
import time
import numpy as np
import scipy.sparse as sp
from common import (ARR, DISPLAY, FEATURES, OUT, cli_datasets, done, load_csr, load_exact, load_features,
                    load_main_embedding, log, r3, radius, write_json)
from common2 import outcome_stats, planetoid

N_SEEDS = int(os.environ.get("OG_MB_SEEDS", 10))
FRAC_ADD = 0.05


def fosr_edges(rp, ci, n_add, power_init=20, seed=0):
    N = len(rp) - 1
    src = np.repeat(np.arange(N), np.diff(rp))
    adj = np.zeros((N, N), bool)
    adj[src, ci] = True
    np.fill_diagonal(adj, True)
    deg = np.diff(rp).astype(float)
    A = sp.csr_matrix((np.ones(len(ci)), ci, rp), shape=(N, N)).tolil()
    rng = np.random.RandomState(seed)
    x = rng.randn(N)

    def step(x):
        d = np.maximum(deg, 1e-12)
        Am = A.tocsr()
        y = (Am @ (x / np.sqrt(d))) / np.sqrt(d)
        top = np.sqrt(deg) / np.linalg.norm(np.sqrt(deg))     # top eigenvector of D^-1/2 A D^-1/2
        y -= top * (top @ y)
        return y / np.linalg.norm(y)
    for _ in range(power_init):
        x = step(x)
    added = []
    for _ in range(n_add):
        s = x / np.sqrt(1 + deg)
        score = np.outer(s, s)
        score[adj] = np.inf
        u, v = np.unravel_index(np.argmin(score), score.shape)
        adj[u, v] = adj[v, u] = True
        A[u, v] = A[v, u] = 1
        deg[u] += 1; deg[v] += 1
        added += [(u, v), (v, u)]
        x = step(x)
    return np.hstack([np.vstack([src, ci]), np.array(added).T])


def random_added(rp, ci, n_add, seed=0):
    N = len(rp) - 1
    rng = np.random.RandomState(seed)
    src = np.repeat(np.arange(N), np.diff(rp))
    E = set(zip(src.tolist(), ci.tolist()))
    added = set()
    while len(added) < 2 * n_add:
        u, v = map(int, rng.randint(0, N, 2))
        if u != v and (u, v) not in E and (u, v) not in added:
            added.add((u, v)); added.add((v, u))
    return np.hstack([np.vstack([src, ci]), np.array(sorted(added)).T])


def per_node_acc(data, L, dev):
    import torch
    from s02_model_behaviour import train
    y = data.y.cpu().numpy()
    corr = np.zeros((N_SEEDS, data.num_nodes))
    test = []
    for s in range(N_SEEDS):
        m = train(data, L, s, dev)
        with torch.no_grad():
            pred = m(data.x, data.edge_index).argmax(1).cpu().numpy()
        corr[s] = pred == y
        test.append(float((pred == y)[data.test_mask.cpu().numpy()].mean()))
    return corr.mean(0), float(np.mean(test)), float(np.std(test))


def main():
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ds in cli_datasets(["cora", "citeseer"]):
        out = OUT / f"t02_rewiring_{ds}.json"
        if done(out):
            log(f"[{ds}] t02 already done")
            continue
        t0 = time.time()
        rp, ci = load_csr(ds)
        data = planetoid(ds)
        evaln = np.where(~data.train_mask.numpy())[0]
        n_add = int(round(FRAC_ADD * len(ci) / 2))
        log(f"[{ds}] FoSR-style rewiring: adding {n_add} edges")
        ei_f = fosr_edges(rp, ci, n_add)
        ei_r = random_added(rp, ci, n_add)
        graphs = {"original": data.edge_index, "fosr": torch.from_numpy(ei_f).long(),
                  "random_added": torch.from_numpy(ei_r).long()}
        acc, test = {}, {}
        for gname, ei in graphs.items():
            d = data.clone()
            d.edge_index = ei
            d = d.to(dev)
            for L in (2, 4):
                acc[(gname, L)], ta, ts = per_node_acc(d, L, dev)
                test[f"{gname}_GCN-{L}"] = {"mean": r3(ta), "sd": r3(ts)}
                log(f"[{ds}] {gname:13s} GCN-{L}: test acc {ta:.3f} +- {ts:.3f}")
        gains = {f"gain_fosr_L{L}": acc[("fosr", L)] - acc[("original", L)] for L in (2, 4)}
        gains.update({f"gain_random_L{L}": acc[("random_added", L)] - acc[("original", L)] for L in (2, 4)})
        np.savez_compressed(ARR / f"t02_gain_{ds}.npz", evaln=evaln, **gains)

        ex = load_exact(ds)
        z, c = load_main_embedding(ds)
        X7 = load_features(ds)
        q = dict(np.load(ARR / f"t01_nodeq_{ds}.npz"))
        preds = {"Phi": ex["phi"], "Phi_G": np.load(ARR / f"phiG_{ds}.npz")["phiG"], "radius": radius(z, c),
                 "total_mass": ex["W"], **q}
        preds.update({f: X7[:, j] for j, f in enumerate(FEATURES)})
        logdeg = np.log1p(np.diff(rp)).astype(float)
        stats = {}
        for name, g in gains.items():
            stats[name] = outcome_stats(preds, g[evaln], evaln, base_keys=FEATURES + ["radius"], controls=logdeg,
                                        extras={"+Phi": ["Phi"], "+Phi_G": ["Phi_G"], "+T4": ["T4"],
                                                "+BFC": ["BFC_mean", "BFC_min"], "+R_mean": ["R_mean"]})
            s = stats[name]
            f = lambda v: "  n/a" if v is None else f"{v:+.3f}"
            log(f"[{ds}] {name}: mean gain {g[evaln].mean():+.4f}; rho(Phi) {f(s['spearman']['Phi'])}, "
                f"rho(BFC_mean) {f(s['spearman']['BFC_mean'])}, rho(T4) {f(s['spearman']['T4'])}; "
                f"dR2 +Phi {s['incremental_r2']['+Phi']['xgb']['delta_r2_mean']:+.4f}, "
                f"+BFC {s['incremental_r2']['+BFC']['xgb']['delta_r2_mean']:+.4f}, "
                f"+T4 {s['incremental_r2']['+T4']['xgb']['delta_r2_mean']:+.4f} "
                f"(base R2 {s['incremental_r2']['+Phi']['xgb']['base_r2_mean']})")
        write_json({"dataset": DISPLAY[ds], "edges_added": n_add, "seeds": N_SEEDS,
                    "test_accuracy": test, "mean_gain": {k: r3(v[evaln].mean()) for k, v in gains.items()},
                    "stats": stats, "seconds": r3(time.time() - t0)}, out)


if __name__ == "__main__":
    main()
