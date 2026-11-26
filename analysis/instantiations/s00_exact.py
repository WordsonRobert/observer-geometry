"""
s00_exact.py -- make sure the exact-descriptor cache exists for each dataset.

Calls the repo's own analysis/exact_phi_all.run() (Proposition 2 enumeration, delta = 1,
eps = 1/50, the paper's neighbour caps), which writes the git-ignored
<repo>/<dataset>/exact/exact_eps0.02_d1_cap<cap>.npz. Then checks it against the cached
Monte Carlo descriptor (the paper reports Spearman >= 0.9966 on every graph).

Runtime: seconds for the enumeration; the total kernel mass mu(s, V) is the cost
(about 11-15 min on ogbn-arXiv, seconds elsewhere).

Usage: python s00_exact.py [--datasets cora,citeseer]
"""
import sys
import numpy as np
from common import (DISPLAY, CAPS, EPS, DELTA, OUT, REPO, cli_datasets, exact_npz_path, load_exact,
                    load_mc_phi, log, spearman, write_json, done)

sys.argv = [a for a in sys.argv]          # exact_phi_all parses argv only inside main()
import exact_phi_all                       # noqa: E402  (repo: analysis/exact_phi_all.py)


def main():
    for ds in cli_datasets():
        out = OUT / f"s00_exact_{ds}.json"
        if done(out):
            log(f"[{ds}] s00 already done")
            continue
        p = exact_npz_path(ds)
        if not p.exists():
            log(f"[{ds}] computing exact descriptor -> {p}")
            exact_phi_all.run(ds, EPS, DELTA, CAPS[ds])
        else:
            log(f"[{ds}] exact cache present: {p.name}")
        ex = load_exact(ds)
        mc, K = load_mc_phi(ds)
        res = {"dataset": DISPLAY[ds], "K_star": K, "N": int(len(mc)),
               "spearman_exact_vs_mc": spearman(ex["phi"], mc),
               "mean_abs_diff": float(np.abs(ex["phi"] - mc).mean()),
               "npz": str(p.relative_to(REPO)) if p.is_relative_to(REPO) else p.name}
        log(f"[{ds}] exact vs MC rho = {res['spearman_exact_vs_mc']:.4f}")
        if res["spearman_exact_vs_mc"] < 0.99:
            log(f"[{ds}] WARNING: exact and MC disagree more than in the paper (>= 0.9966)")
        write_json(res, out)


if __name__ == "__main__":
    main()
