"""
s01_distortion.py -- how faithfully do the five real-graph embeddings encode graph distance?
(Paper: Section 6.1, Table 28, Appendix A.13.)

For each dataset, compares the main HVGAE embedding (Lorentz, selected curvature) with the
graph's shortest-path metric on 1,000 sampled source nodes (up to 2,000 targets each):
  spearman_dist  rank agreement of embedding and graph distances,
  D_avg          average distortion (Sala et al. 2018) at the best global scale,
  MAP            graph-reconstruction mean average precision (Nickel & Kiela 2017).
An untrained N(0,1) embedding in R^16 (the random null of Table 2A) is scored the same way
as a floor, so the numbers can be read on a scale.

Output: results/instantiations/s01_distortion_<ds>.json      Runtime: minutes (ogbn-arXiv ~5-10 min).
Usage:  python s01_distortion.py [--datasets cora,citeseer]
"""
import numpy as np
from common import (DISPLAY, OUT, cli_datasets, distortion, euclid_rows, load_csr,
                    load_main_embedding, log, lorentz_rows, write_json, done)


def main():
    for ds in cli_datasets():
        out = OUT / f"s01_distortion_{ds}.json"
        if done(out):
            log(f"[{ds}] s01 already done")
            continue
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        z, c = load_main_embedding(ds)
        log(f"[{ds}] N={N} c={c}: distortion of the main embedding")
        main_emb = distortion(lambda rows: lorentz_rows(z, c, rows), rp, ci)
        log(f"[{ds}] main: {main_emb}")
        rng = np.random.RandomState(0)
        x = rng.randn(N, 16)
        rnd = distortion(lambda rows: euclid_rows(x, rows), rp, ci)
        log(f"[{ds}] random: {rnd}")
        write_json({"dataset": DISPLAY[ds], "N": N, "curvature_parameter_c": c,
                    "main_hvgae_lorentz": main_emb, "random_gaussian_R16": rnd}, out)


if __name__ == "__main__":
    main()
