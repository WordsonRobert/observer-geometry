"""
s05_robustness.py -- robustness of the node ranking (Paper: Table 3, Table 17, Appendix E.2):
  (i)   estimator noise alone: two Monte Carlo estimates with independent simulator seeds;
  (ii)  the Cora grid with the exact descriptor, and the main embedding (the one used in
        Sections 6.5-6.6) added to the grid on every dataset that has one.
(Embeddings from outside the autoencoder pipeline are in s06 and t04.)

Part A  Cora robustness study with the EXACT descriptor (no simulator, so no common random
        numbers), by running the repo's own embedding_ablation/run_robustness_extension.py
        on Cora -- the script that produced the Citeseer and GO DAG columns of Table 3.
        Writes <repo>/embedding_ablation/robust_cora.json (+ embeddings/robust_cora_phis.npz).
        GPU: 4 HVGAE seeds + 9 encoder x geometry cells, 300 epochs each (~2-5 min).
Part B  The main embedding (the one used in Sections 6.5-6.6: curvature search, early
        stopping) added to the matrix: its exact Phi against every seed and grid cell, on
        every dataset that has a robust_<ds>_phis.npz (Cora, Citeseer, GO DAG).
Part C  Simulator-only floor on all five graphs: two independent Monte Carlo estimates
        (M = 3 realizations each, simulator seeds 100 and 200) of Phi on the main embedding,
        with the paper's simulator settings (vectorized_simulate.py, cap 256 on the three
        large graphs). Reports rho(MC_a, MC_b), rho(MC_a, exact), mean |MC - exact| and the
        per-node Monte Carlo standard deviation. GPU recommended (ogbn-arXiv is skipped on
        CPU unless OG_SIM_ARXIV_ON_CPU=1).

Outputs: results/instantiations/s05_robustness.json
Usage:   python s05_robustness.py [--datasets ...]  [--skip-cora-grid]
"""
import os
import subprocess
import sys
import time
import numpy as np
from common import (DISPLAY, OUT, REPO, CAPS, EPS, DELTA, cli_datasets, edge_index_from_csr,
                    load_csr, load_exact, load_main_embedding, load_mc_phi, log, r3, spearman,
                    write_json)


def part_a():
    js = REPO / "embedding_ablation" / "robust_cora.json"
    if js.exists() and os.environ.get("OG_FORCE") != "1":
        log("[cora] robust_cora.json present")
        return
    log("[cora] running embedding_ablation/run_robustness_extension.py cora (exact Phi)")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-u", str(REPO / "embedding_ablation" / "run_robustness_extension.py"), "cora"],
                       cwd=str(REPO))
    if r.returncode != 0:
        raise RuntimeError("run_robustness_extension.py cora failed (see log above)")
    log(f"[cora] robustness study done in {time.time()-t0:.0f}s")


def part_b():
    out = {}
    for ds in ["cora", "citeseer", "go_dag"]:
        npz = REPO / "embedding_ablation" / "embeddings" / f"robust_{ds}_phis.npz"
        if not npz.exists():
            log(f"[{ds}] {npz.name} missing; part B skipped for it")
            continue
        try:
            main = load_exact(ds)["phi"]
        except FileNotFoundError as e:
            log(f"[{ds}] {e}")
            continue
        P = dict(np.load(npz))
        rho = {k: spearman(main, v) for k, v in P.items()}
        seeds = [rho[k] for k in rho if k.startswith("seed_")]
        cells = {k: rho[k] for k in rho if not k.startswith("seed_") and k != "random"}
        seed_pairs = [spearman(P[f"seed_{i}"], P[f"seed_{j}"]) for i in range(4) for j in range(i + 1, 4)
                      if f"seed_{i}" in P and f"seed_{j}" in P]
        out[ds] = {"main_vs_seeds": {"mean": r3(np.mean(seeds)), "min": r3(min(seeds)), "max": r3(max(seeds))},
                   "seed_floor_mean": r3(np.mean(seed_pairs)) if seed_pairs else None,
                   "main_vs_grid_cells": {k: r3(v) for k, v in cells.items()},
                   "main_vs_random": r3(rho.get("random"))}
        log(f"[{ds}] main embedding vs seeds {out[ds]['main_vs_seeds']} (seed floor {out[ds]['seed_floor_mean']})")
    return out


def part_c(names):
    import torch
    from phi_utils import load_embedding
    from vectorized_simulate import vectorized_phi_at_K_all_nodes
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for ds in names:
        if ds == "obgn_arxiv" and dev == "cpu" and os.environ.get("OG_SIM_ARXIV_ON_CPU") != "1":
            log("[obgn_arxiv] no CUDA: simulator floor skipped (set OG_SIM_ARXIV_ON_CPU=1 to force)")
            continue
        try:
            ex = load_exact(ds)["phi"]
        except FileNotFoundError as e:
            log(f"[{ds}] {e}")
            continue
        mc_pub, K = load_mc_phi(ds)
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        ei = torch.from_numpy(edge_index_from_csr(rp, ci))
        hv = REPO / ds / "hvgae_embedding"
        z, man, c = load_embedding(str(hv / "embedding.pt"), str(hv / "chosen_curvature.txt"))
        runs = []
        t0 = time.time()
        for seed in (100, 200):
            torch.manual_seed(seed)
            np.random.seed(seed)
            v = vectorized_phi_at_K_all_nodes(ei, z.detach(), man, K=K, eps=EPS, delta=DELTA, num_nodes=N,
                                              n_repeats=3, source_batch_size=512 if N < 50000 else 256,
                                              device=dev, max_degree_cap=CAPS[ds])
            runs.append(v.numpy().astype(np.float64))
        a, b = runs
        out[ds] = {"K_star": K, "device": dev, "seconds": r3(time.time() - t0),
                   "rho_mc_vs_mc_independent_seeds": spearman(a, b),
                   "rho_mc_vs_exact": [spearman(a, ex), spearman(b, ex)],
                   "rho_published_mc_vs_exact": spearman(mc_pub, ex),
                   "mean_abs_mc_minus_exact": r3(np.abs((a + b) / 2 - ex).mean()),
                   "mean_abs_mc_a_minus_mc_b": r3(np.abs(a - b).mean())}
        log(f"[{ds}] simulator-only floor rho(MC_a, MC_b) = {out[ds]['rho_mc_vs_mc_independent_seeds']:.4f}; "
            f"rho(MC, exact) = {out[ds]['rho_mc_vs_exact']}")
    return out


def main():
    names = cli_datasets()
    res_path = OUT / "s05_robustness.json"
    res = {}
    if "--skip-cora-grid" not in sys.argv:
        part_a()
        js = REPO / "embedding_ablation" / "robust_cora.json"
        if js.exists():
            import json
            res["cora_exact_table2"] = {k: v for k, v in json.load(open(js)).items() if k != "matrix"}
    res["main_embedding_in_matrix"] = part_b()
    res["simulator_only_floor"] = part_c(names)
    write_json(res, res_path)


if __name__ == "__main__":
    main()
