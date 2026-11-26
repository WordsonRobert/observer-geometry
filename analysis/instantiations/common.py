"""
common.py -- shared plumbing for the analyses in analysis/instantiations.

Every script in this folder reads the repository (REPO) and writes its results to
results/instantiations/ (OUT) and its logs to analysis/instantiations/logs/, except s00 (exact-descriptor cache, git-ignored
<dataset>/exact/ inside the repo) and s05 (embedding_ablation/robust_cora.json and its .npz,
the same artifact the repo already has for Citeseer and GO DAG).

REPO is taken from the environment variable OG_REPO, else the repository root (two levels
above this file). OUT is taken from OG_OUT, else <REPO>/results/instantiations.

Conventions (identical to the paper and repo):
  * graph = the CSR stored in <ds>/hvgae_embedding/transition_kernel.pt (symmetric, no
    self-loops, row order == Phi / centrality row order);
  * main embedding = <ds>/hvgae_embedding/embedding.pt on the hyperboloid <x,x>_L = -c,
    distance sqrt(c) * arccosh(-<x,y>_L / c);
  * descriptor = normalized Phi~_K at the dataset's K*, delta = 1, eps = 1/50, step cap 2000,
    neighbour cap 256 on GO DAG / STRING-PPI / ogbn-arXiv (inert at eps = 1/50);
  * reconstruction protocol = closer_baselines.py: XGBoost(300 trees, depth 6) and linear
    regression, 5 random 80/20 splits and 5 Louvain-community holdouts (Louvain seed 0).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("OG_REPO", HERE.parent.parent)).resolve()
OUT = Path(os.environ.get("OG_OUT", REPO / "results" / "instantiations")).resolve()
ARR = OUT / "arrays"
OUT.mkdir(parents=True, exist_ok=True)
ARR.mkdir(parents=True, exist_ok=True)

if not (REPO / "exact_phi.py").exists():
    sys.exit(f"[common] repository not found at {REPO}.\n"
             f"         Set OG_REPO=/path/to/the/repository.")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))

DATASETS = ["cora", "citeseer", "go_dag", "string_ppi", "obgn_arxiv"]
DISPLAY = {"cora": "Cora", "citeseer": "Citeseer", "go_dag": "GO DAG",
           "string_ppi": "STRING-PPI", "obgn_arxiv": "ogbn-arXiv"}
CAPS = {"cora": None, "citeseer": None, "go_dag": 256, "string_ppi": 256, "obgn_arxiv": 256}
FEATURES = ["Degree", "PageRank", "Betweenness", "Eigenvector", "Closeness", "Katz", "Harmonic"]
EPS, DELTA, STEP_CAP, POOL = 1 / 50, 1.0, 2000, 200000
BIG = 100_000                      # graphs above this size are analysed on a node sample
SAMPLE_PER_TERCILE = int(os.environ.get("OG_SAMPLE_PER_TERCILE", 4000))   # 12,000 on ogbn-arXiv
N_WORKERS = int(os.environ.get("OG_WORKERS", max(1, min(8, (os.cpu_count() or 2) - 1))))


# --------------------------------------------------------------------------- small utilities
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)
    tmp.replace(path)                       # atomic: a crash never leaves a half-written file
    log(f"wrote {path}")


def done(path):
    """Resume support: a step is skipped when its output exists, unless OG_FORCE=1."""
    return Path(path).exists() and os.environ.get("OG_FORCE") != "1"


def cli_datasets(default=None):
    for i, a in enumerate(sys.argv):
        if a == "--datasets" and i + 1 < len(sys.argv):
            return [s.strip() for s in sys.argv[i + 1].split(",") if s.strip()]
    return list(default or DATASETS)


def r3(x):
    return None if x is None else float(np.round(x, 4))


# --------------------------------------------------------------------------- loaders
def _torch_load(p):
    import torch
    return torch.load(p, weights_only=False, map_location="cpu")


def load_csr(ds):
    """(row_ptr int64 [N+1], col_idx int64 [E]) of the symmetric graph, Phi row order."""
    rp, ci, _ = _torch_load(REPO / ds / "hvgae_embedding" / "transition_kernel.pt")
    return rp.numpy().astype(np.int64), ci.numpy().astype(np.int64)


def edge_index_from_csr(rp, ci):
    src = np.repeat(np.arange(len(rp) - 1, dtype=np.int64), np.diff(rp))
    return np.vstack([src, ci])


def adjacency(rp, ci):
    import scipy.sparse as sp
    N = len(rp) - 1
    return sp.csr_matrix((np.ones(len(ci), np.float32), ci, rp), shape=(N, N))


def load_main_embedding(ds):
    """(z float64 [N, d+1] on <x,x>_L = -c, c)."""
    z = _torch_load(REPO / ds / "hvgae_embedding" / "embedding.pt").double().numpy()
    c = float(open(REPO / ds / "hvgae_embedding" / "chosen_curvature.txt").read().strip())
    return z, c


def load_mc_phi(ds):
    d = _torch_load(REPO / ds / "hvgae_embedding" / "phi_full_meanstd.pt")
    return d["mean"].numpy().astype(np.float64), int(d["K_star"])


def kstar(ds):
    return load_mc_phi(ds)[1]


def load_features(ds):
    return np.nan_to_num(np.load(REPO / ds / "_classical_features_cache.npy").astype(np.float64))


def radius(z, c):
    """Hyperbolic distance from the origin (sqrt(c), 0, ..., 0) of the hyperboloid."""
    return np.sqrt(c) * np.arccosh(np.clip(z[:, 0] / np.sqrt(c), 1.0, None))


def exact_npz_path(ds, eps=EPS, delta=DELTA):
    cap = CAPS[ds]
    return REPO / ds / "exact" / f"exact_eps{eps:.4g}_d{delta:g}_cap{cap}.npz"


def load_exact(ds):
    """Exact Phi~ at K*, total kernel mass mu(s,V), expected hidden count E|H_K*|.
    Requires s00_exact.py (or analysis/exact_phi_all.py) to have run."""
    p = exact_npz_path(ds)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing -- run s00_exact.py --datasets {ds} first")
    d = np.load(p)
    K = kstar(ds)
    N = len(d["W"])
    return {"phi": d["phiK"][K - 1].astype(np.float64), "W": d["W"].astype(np.float64),
            "hidden_count": N - d["nvisK"][K - 1].astype(np.float64), "K": K}


def node_sample(ds, N):
    """All nodes, or on graphs above BIG nodes the radius-stratified sample of
    closer_baselines.py (seed 0, SAMPLE_PER_TERCILE per radius tercile)."""
    if N <= BIG:
        return np.arange(N)
    z, c = load_main_embedding(ds)
    r = radius(z, c)
    rng = np.random.RandomState(0)
    order = np.argsort(r)
    return np.sort(np.concatenate([rng.choice(order[t * N // 3:(t + 1) * N // 3],
                                              SAMPLE_PER_TERCILE, replace=False) for t in range(3)]))


# --------------------------------------------------------------------------- distances
def lorentz_rows(z, c, rows, cols=None):
    """Distances from z[rows] to z[cols] (all if None) on <x,x>_L = -c. float64 [len(rows), M]."""
    Z = z if cols is None else z[cols]
    J = z[rows].copy()
    J[:, 0] *= -1
    inner = -(J @ Z.T) / c
    np.clip(inner, 1 + 1e-12, None, out=inner)
    return np.sqrt(c) * np.arccosh(inner)


def lorentz_pairs(z, c, a, b):
    inner = (z[a, 0] * z[b, 0] - (z[a, 1:] * z[b, 1:]).sum(1)) / c
    return np.sqrt(c) * np.arccosh(np.clip(inner, 1 + 1e-12, None))


def poincare_rows(x, c, rows, cols=None):
    X = x if cols is None else x[cols]
    n2r = (x[rows] ** 2).sum(1)[:, None]
    n2c = (X ** 2).sum(1)[None, :]
    sq = np.clip(n2r + n2c - 2 * x[rows] @ X.T, 0, None)
    arg = 1 + 2 * c * sq / np.clip((1 - c * n2r) * (1 - c * n2c), 1e-15, None)
    return np.arccosh(np.clip(arg, 1, None)) / np.sqrt(c)


def poincare_pairs(x, c, a, b):
    n2a, n2b = (x[a] ** 2).sum(1), (x[b] ** 2).sum(1)
    sq = ((x[a] - x[b]) ** 2).sum(1)
    arg = 1 + 2 * c * sq / np.clip((1 - c * n2a) * (1 - c * n2b), 1e-15, None)
    return np.arccosh(np.clip(arg, 1, None)) / np.sqrt(c)


def euclid_rows(x, rows, cols=None):
    X = x if cols is None else x[cols]
    n2r = (x[rows] ** 2).sum(1)[:, None]
    n2c = (X ** 2).sum(1)[None, :]
    return np.sqrt(np.clip(n2r + n2c - 2 * x[rows] @ X.T, 0, None))


def euclid_pairs(x, a, b):
    return np.sqrt(((x[a] - x[b]) ** 2).sum(1))


def metric_fns(kind, emb, c=1.0):
    """(pair_fn(a, b) -> [E], rows_fn(rows) -> [len(rows), N]) for an embedding."""
    if kind == "lorentz":
        return (lambda a, b: lorentz_pairs(emb, c, a, b)), (lambda rows: lorentz_rows(emb, c, rows))
    if kind == "poincare":
        return (lambda a, b: poincare_pairs(emb, c, a, b)), (lambda rows: poincare_rows(emb, c, rows))
    if kind == "euclidean":
        return (lambda a, b: euclid_pairs(emb, a, b)), (lambda rows: euclid_rows(emb, rows))
    raise ValueError(kind)


# --------------------------------------------------------------------------- BFS (graph metric)
def _bfs_block(args):
    rp, ci, rows = args
    import scipy.sparse as sp
    from scipy.sparse.csgraph import shortest_path
    N = len(rp) - 1
    A = sp.csr_matrix((np.ones(len(ci), np.float32), ci, rp), shape=(N, N))
    D = shortest_path(A, method="D", unweighted=True, directed=False, indices=rows)
    return D.astype(np.float32)


def bfs_rows_iter(rp, ci, rows, block=256):
    """Yields (row_indices, D[float32, len(block) x N]) blocks of shortest-path distances
    (inf for unreachable), computed in parallel worker processes."""
    blocks = [rows[a:a + block] for a in range(0, len(rows), block)]
    if N_WORKERS <= 1 or len(blocks) == 1:
        for b in blocks:
            yield b, _bfs_block((rp, ci, b))
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [(b, ex.submit(_bfs_block, (rp, ci, b))) for b in blocks]
        for b, f in futs:
            yield b, f.result()


# --------------------------------------------------------------------------- exact descriptor
def exact_phi(rp, ci, edge_w, sources, mass_rows, K_list, cap=None, eps=EPS, block=1024,
              return_parts=False):
    """
    Exact normalized descriptor Phi~_K(s) (Proposition 2) for the given sources, for any
    embedding or metric:
      edge_w      [E] transition affinities aligned with (rp, ci), e.g. exp(-delta * d(u, v));
      mass_rows   callable rows -> [len(rows), N] kernel weights exp(-delta * d(s, u)).
    Same walk rules as the simulators: non-backtracking, renormalized, eps threshold,
    dead ends, step cap 2000, optional neighbour cap.
    Returns dict K -> Phi~_K [len(sources)], plus W (= mu(s, V)) and E|O_K| if return_parts.
    """
    from exact_phi import cap_csr, all_sources
    rp2, ci2, w2 = cap_csr(rp, ci, np.asarray(edge_w, np.float64), cap)
    sources = np.asarray(sources, np.int64)
    ptr, U, P, frames, n_over = all_sources(sources, rp2, ci2, w2, eps, STEP_CAP, len(rp) - 1, POOL)
    if n_over:
        log(f"  WARNING: frame pool overflow on {n_over} sources (results for them are approximate)")
    S = len(sources)
    owner = np.repeat(np.arange(S), np.diff(ptr))
    W = np.zeros(S)
    wU = np.zeros(len(U))
    for a in range(0, S, block):
        rows = sources[a:a + block]
        Kmat = mass_rows(rows)
        W[a:a + len(rows)] = Kmat.sum(1)
        m = (owner >= a) & (owner < a + len(rows))
        wU[m] = Kmat[owner[m] - a, U[m]]
    logq = np.log1p(-np.clip(P, 0, 1 - 1e-15))
    out = {}
    nvis = {}
    for K in K_list:
        hit = -np.expm1(K * logq)
        o = np.zeros(S)
        np.add.at(o, owner, wU * hit)
        out[K] = 1 - o / W
        n = np.zeros(S)
        np.add.at(n, owner, hit)
        nvis[K] = n
    if return_parts:
        return out, {"W": W, "nvis": nvis, "frames_mean": float(frames.mean()),
                     "frames_max": int(frames.max()), "reached_mean": float(np.diff(ptr).mean())}
    return out


# --------------------------------------------------------------------------- statistics
def spearman(a, b):
    from scipy.stats import spearmanr
    v = spearmanr(a, b)[0]
    return float(v) if np.isfinite(v) else None


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing (rank-)linear dependence on z
    (z may be a vector or a matrix of controls)."""
    from scipy.stats import rankdata
    Z = np.atleast_2d(np.asarray(z, float))
    Z = Z.T if Z.shape[0] != len(x) else Z
    Rz = np.column_stack([np.ones(len(x))] + [rankdata(Z[:, j]) for j in range(Z.shape[1])])
    def res(a):
        ra = rankdata(a)
        return ra - Rz @ np.linalg.lstsq(Rz, ra, rcond=None)[0]
    v = np.corrcoef(res(x), res(y))[0, 1]
    return float(v) if np.isfinite(v) else None


def louvain(ds, rp, ci, N):
    """Louvain communities (networkx, seed 0) of the CSR graph, cached in results/instantiations/arrays."""
    p = ARR / f"louvain_{ds}.npy"
    if p.exists():
        lab = np.load(p)
    else:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(range(N))
        src = np.repeat(np.arange(N), np.diff(rp))
        m = src < ci
        G.add_edges_from(zip(src[m].tolist(), ci[m].tolist()))
        comms = list(nx.community.louvain_communities(G, seed=0))
        lab = np.empty(N, np.int64)
        for k, cset in enumerate(comms):
            lab[list(cset)] = k
        np.save(p, lab)
    return [np.where(lab == k)[0] for k in range(lab.max() + 1)]


def reconstruct(X, y, comms=None, S=None, seeds=5, test_frac=0.2, nthread=None):
    """closer_baselines.py protocol. X, y over the analysed nodes S (all nodes if None).
    Returns linear/XGBoost R^2 and XGBoost rank recovery for random and community splits."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor
    X = np.asarray(X, float).reshape(len(y), -1)
    n = len(y)
    N = n if S is None else None
    pos = None if S is None else {int(v): i for i, v in enumerate(S)}
    res = {"random": [], "community": []}
    for seed in range(seeds):
        tr, te = train_test_split(np.arange(n), test_size=test_frac, random_state=seed)
        splits = [("random", tr, te)]
        if comms is not None:
            order = np.random.RandomState(seed).permutation(len(comms))
            held, test = 0, []
            total = sum(len(c) for c in comms)
            for k in order:
                if held >= int(test_frac * total):
                    break
                test.append(comms[k])
                held += len(comms[k])
            test = np.concatenate(test)
            te2 = np.array(sorted(test if pos is None else [pos[t] for t in test if int(t) in pos]), int)
            if 10 < len(te2) < n - 10:
                msk = np.ones(n, bool)
                msk[te2] = False
                splits.append(("community", np.where(msk)[0], te2))
        for name, a, b in splits:
            lin = LinearRegression().fit(X[a], y[a]).predict(X[b])
            xg = XGBRegressor(n_estimators=300, max_depth=6, random_state=seed, verbosity=0,
                              n_jobs=nthread or (os.cpu_count() or 2)).fit(X[a], y[a]).predict(X[b])
            rr = spearmanr(y[b], xg)[0]
            res[name].append((r2_score(y[b], lin), r2_score(y[b], xg), rr if np.isfinite(rr) else 0.0))
    out = {}
    for name, v in res.items():
        if not v:
            continue
        v = np.array(v)
        out[name] = {"linear_r2": r3(v[:, 0].mean()), "xgb_r2": r3(v[:, 1].mean()),
                     "xgb_r2_std": r3(v[:, 1].std()), "xgb_rank_recovery": r3(v[:, 2].mean()),
                     "n_splits": int(len(v))}
    return out


def centrality_profile(X, y):
    """Spearman of y with each classical centrality and the best |rho|."""
    rhos = {f: spearman(X[:, j], y) for j, f in enumerate(FEATURES)}
    valid = {k: v for k, v in rhos.items() if v is not None}
    best = max(valid, key=lambda k: abs(valid[k]))
    return {"per_feature": rhos, "best": best, "best_rho": valid[best]}


# --------------------------------------------------------------------------- distortion
def distortion(emb_rows, rp, ci, n_sources=1000, max_targets=2000, seed=0, sources=None):
    """
    Distortion of an embedding metric with respect to the graph's shortest-path metric.
      emb_rows(rows) -> [len(rows), N] embedding distances.
    Reports, over sampled (source, target) pairs in the same connected component:
      spearman_dist  Spearman correlation of embedding vs graph distance;
      D_avg          average distortion mean_{pairs} |a*d_emb - d_G| / d_G (Sala et al. 2018),
                     with the scale a chosen to minimize it (golden-section search);
      MAP            mean average precision of graph reconstruction (Nickel & Kiela 2017):
                     for each sampled source, rank all other nodes by embedding distance and
                     score its graph neighbours.
    """
    N = len(rp) - 1
    rng = np.random.RandomState(seed)
    deg = np.diff(rp)
    if sources is None:
        cand = np.where(deg > 0)[0]
        sources = np.sort(rng.choice(cand, min(n_sources, len(cand)), replace=False))
    dE, dG, aps = [], [], []
    for rows, D in bfs_rows_iter(rp, ci, sources):
        E = emb_rows(rows)
        for i, s in enumerate(rows):
            g = D[i]
            ok = np.isfinite(g) & (g > 0)
            idx = np.where(ok)[0]
            if len(idx) > max_targets:
                idx = rng.choice(idx, max_targets, replace=False)
            dE.append(E[i, idx])
            dG.append(g[idx])
            nb = ci[rp[s]:rp[s + 1]]
            if len(nb):
                e = E[i].copy()
                e[s] = np.inf
                order = np.argsort(e, kind="stable")
                is_nb = np.zeros(N, bool)
                is_nb[nb] = True
                hits = is_nb[order]
                ranks = np.where(hits)[0] + 1
                aps.append(float(np.mean(np.arange(1, len(ranks) + 1) / ranks)))
    dE, dG = np.concatenate(dE), np.concatenate(dG).astype(np.float64)
    from scipy.optimize import minimize_scalar
    f = lambda la: np.mean(np.abs(np.exp(la) * dE - dG) / dG)
    a0 = np.log(np.median(dG / np.maximum(dE, 1e-12)))
    opt = minimize_scalar(f, bracket=(a0 - 1, a0 + 1))
    return {"n_sources": int(len(sources)), "n_pairs": int(len(dE)),
            "spearman_dist": spearman(dE, dG), "D_avg": r3(opt.fun), "scale": r3(np.exp(opt.x)),
            "MAP": r3(np.mean(aps)), "mean_emb_dist": r3(dE.mean()), "mean_graph_dist": r3(dG.mean())}
