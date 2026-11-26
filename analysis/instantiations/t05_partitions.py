"""
t05_partitions.py -- how much do the community-holdout numbers depend on the Louvain partition?

The community column of Table 4 moved by up to ~0.1 between machines because networkx versions
produce different Louvain partitions from the same seed. This step makes the column a property
of the method rather than of one partition: Louvain with seeds 0-4 (resolution 1), five
community holdouts each, XGBoost and linear models on the seven centralities, for the exact
descriptor and for the random-embedding null (s07).

Outputs: results/instantiations/t05_partitions_<ds>.json  (mean, s.d. over partitions, per-partition values)
Runtime: ~1 min per small graph; ~10-15 min on ogbn-arXiv (five Louvain runs on 169k nodes).
"""
import numpy as np
from common import (ARR, DISPLAY, OUT, cli_datasets, done, load_csr, load_exact, load_features, log, r3,
                    reconstruct, write_json)

SEEDS = (0, 1, 2, 3, 4)


def louvain_seed(rp, ci, N, seed):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(N))
    src = np.repeat(np.arange(N), np.diff(rp))
    m = src < ci
    G.add_edges_from(zip(src[m].tolist(), ci[m].tolist()))
    comms = list(nx.community.louvain_communities(G, seed=seed))
    return [np.array(sorted(c)) for c in comms]


def main():
    for ds in cli_datasets():
        out = OUT / f"t05_partitions_{ds}.json"
        if done(out):
            log(f"[{ds}] t05 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        X = load_features(ds)
        y = load_exact(ds)["phi"]
        rnd = np.load(ARR / f"phi_random_{ds}.npz")
        rs, rphi = rnd["sources"], rnd["phi"]
        per = {"exact": [], "random_null": []}
        for s in SEEDS:
            comms = louvain_seed(rp, ci, N, s)
            a = reconstruct(X, y, comms)["community"]
            b = reconstruct(X[rs], rphi, comms, S=rs if len(rs) < N else None)["community"]
            per["exact"].append({"seed": s, "n_communities": len(comms), **a})
            per["random_null"].append({"seed": s, **b})
            log(f"[{ds}] Louvain seed {s}: {len(comms)} communities; exact XGB R2 {a['xgb_r2']:.3f} "
                f"(rank rec {a['xgb_rank_recovery']:.3f}); random null {b['xgb_r2']:.3f}")
        summ = {k: {m: {"mean": r3(np.mean([p[m] for p in v])), "sd": r3(np.std([p[m] for p in v])),
                        "min": r3(min(p[m] for p in v)), "max": r3(max(p[m] for p in v))}
                    for m in ("linear_r2", "xgb_r2", "xgb_rank_recovery")} for k, v in per.items()}
        write_json({"dataset": DISPLAY[ds], "louvain_seeds": list(SEEDS), "summary": summ, "per_partition": per}, out)


if __name__ == "__main__":
    main()
