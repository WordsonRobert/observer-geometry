"""
common2.py -- helpers for the second batch of analyses (t01-t05).
Builds on common.py; nothing here retrains the main embeddings.
"""
import numpy as np
import scipy.sparse as sp
from common import (ARR, CAPS, DELTA, EPS, POOL, REPO, STEP_CAP, load_csr, log, partial_spearman,
                    r3, spearman)


# --------------------------------------------------------------------------- graph operators
def gcn_operator(rp, ci):
    """A_hat = D~^{-1/2} (A + I) D~^{-1/2}, the GCN propagation matrix (Kipf & Welling 2017),
    i.e. Di Giovanni et al.'s S_{r,a} for the GCN choice of c_r and c_a."""
    N = len(rp) - 1
    A = sp.csr_matrix((np.ones(len(ci)), ci, rp), shape=(N, N)) + sp.eye(N, format="csr")
    d = np.asarray(A.sum(1)).ravel()
    Dm = sp.diags(1 / np.sqrt(d))
    return (Dm @ A @ Dm).tocsr()


def topology_far_share(rp, ci, rows, ms, D_rows, r_far=3, Ah=None):
    """Topology term of the over-squashing bound aggregated per node (Section 7.1): the share of
    (A_hat^m)_{v,.} that lies at graph distance >= r_far from v, for every m in ms. This is the
    linearized-GCN prediction of how much of an m-layer GCN's sensitivity comes from beyond
    r_far - 1 hops. D_rows: [len(rows), N] shortest-path distances of the rows.
    Returns {m: share [len(rows)]}."""
    Ah = gcn_operator(rp, ci) if Ah is None else Ah
    N = Ah.shape[0]
    X = np.zeros((len(rows), N))
    X[np.arange(len(rows)), rows] = 1.0
    far_mask = D_rows >= r_far
    out = {}
    for k in range(1, max(ms) + 1):
        X = np.asarray((Ah.T @ X.T).T)          # rows of A_hat^k
        if k in ms:
            out[k] = np.where(far_mask, X, 0.0).sum(1) / np.maximum(X.sum(1), 1e-30)
    return out


def balanced_forman_node(rp, ci):
    """Balanced Forman curvature (Topping et al., 2022, Definition 1) of every edge, averaged and
    minimized over each node's incident edges. Implemented from the definition:
      Ric(i,j) = 2/d_i + 2/d_j - 2 + 2 #T/max(d_i,d_j) + #T/min(d_i,d_j)
                 + (#Sq_i + #Sq_j) / (gamma_max * max(d_i,d_j))     [last term only if gamma_max > 0]
    with #T the triangles on i~j, #Sq_i the neighbours k of i (k != j, k not adjacent to j) that
    close a 4-cycle i-k-w-j with w != i not adjacent to i, gamma_max the largest number of such
    4-cycles through a single such neighbour; Ric = 0 if min(d_i, d_j) = 1."""
    N = len(rp) - 1
    nb = [set(ci[rp[i]:rp[i + 1]].tolist()) for i in range(N)]
    deg = np.diff(rp)
    mean_c, min_c = np.zeros(N), np.zeros(N)
    cnt = np.zeros(N)
    for i in range(N):
        Ni = nb[i]
        for j in ci[rp[i]:rp[i + 1]]:
            j = int(j)
            if j < i:
                continue
            di, dj = deg[i], deg[j]
            if min(di, dj) <= 1:
                ric = 0.0
            else:
                Nj = nb[j]
                tri = len(Ni & Nj)
                sq_i, sq_j, gam = 0, 0, 0
                for k in Ni - Nj - {j}:
                    ws = (nb[k] & Nj) - Ni - {i}
                    if ws:
                        sq_i += 1
                        gam = max(gam, len(ws))
                for w in Nj - Ni - {i}:
                    ks = (nb[w] & Ni) - Nj - {j}
                    if ks:
                        sq_j += 1
                        gam = max(gam, len(ks))
                dmax, dmin = max(di, dj), min(di, dj)
                ric = 2 / di + 2 / dj - 2 + 2 * tri / dmax + tri / dmin
                if gam > 0:
                    ric += (sq_i + sq_j) / (gam * dmax)
            for a in (i, j):
                mean_c[a] += ric
                cnt[a] += 1
                min_c[a] = ric if cnt[a] == 1 else min(min_c[a], ric)
    mean_c = np.where(cnt > 0, mean_c / np.maximum(cnt, 1), 0.0)
    return mean_c, min_c


def mean_effective_resistance(rp, ci):
    """Mean effective resistance from each node to the other nodes of its connected component
    (Di Giovanni et al. 2023 relate over-squashing to commute time = 2|E| R(v,u)). Singletons -> 0."""
    from scipy.sparse.csgraph import connected_components
    N = len(rp) - 1
    A = sp.csr_matrix((np.ones(len(ci)), ci, rp), shape=(N, N))
    ncomp, lab = connected_components(A, directed=False)
    out = np.zeros(N)
    for c in range(ncomp):
        idx = np.where(lab == c)[0]
        n = len(idx)
        if n < 2:
            continue
        if n > 12000:
            log(f"  component of {n} nodes: resistance skipped (dense pseudo-inverse too large)")
            out[idx] = np.nan
            continue
        Ac = A[idx][:, idx].toarray()
        L = np.diag(Ac.sum(1)) - Ac
        Lp = np.linalg.pinv(L, hermitian=True)
        dg = np.diag(Lp)
        out[idx] = (n * dg + np.trace(Lp)) / (n - 1)       # sum_u R(v,u) / (n - 1)
    return out


# --------------------------------------------------------------------------- data
def planetoid(ds):
    """Planetoid Data for cora/citeseer, node order checked against the Phi rows."""
    from s02_model_behaviour import load_planetoid
    rp, ci = load_csr(ds)
    return load_planetoid(ds, rp, ci)


def node_features(ds, rp, ci):
    """Encoder input features in Phi row order: Planetoid features (Cora, Citeseer), or
    log(1 + degree) + 63 N(0,1) features drawn with torch seed 0 (GO DAG, STRING-PPI), which
    reproduces go_dag/go_dag_train_embedding.to_pyg_data without goatools."""
    import torch
    if ds in ("cora", "citeseer"):
        return planetoid(ds).x.float()
    torch.manual_seed(0)
    deg = torch.tensor(np.diff(rp), dtype=torch.float).unsqueeze(1)
    return torch.cat([torch.log1p(deg), torch.randn(len(rp) - 1, 63)], 1)


# --------------------------------------------------------------------------- visit probabilities
def visit_probs(rp, ci, edge_w, sources, cap=None, eps=EPS):
    """Exact single-trajectory visit probabilities (ptr, U, P) for the given sources."""
    from exact_phi import cap_csr, all_sources
    rp2, ci2, w2 = cap_csr(rp, ci, np.asarray(edge_w, np.float64), cap)
    ptr, U, P, frames, n_over = all_sources(np.asarray(sources, np.int64), rp2, ci2, w2, eps,
                                            STEP_CAP, len(rp) - 1, POOL)
    return ptr, U, P


# --------------------------------------------------------------------------- embeddings
def landmark_mds(rp, ci, dim=16, n_land=2000, seed=0):
    """Landmark MDS (de Silva & Tenenbaum 2004) of the shortest-path metric: a training-free,
    distance-preserving Euclidean embedding. Unreachable pairs get (max finite distance + 1)."""
    from common import bfs_rows_iter
    N = len(rp) - 1
    rng = np.random.RandomState(seed)
    L = np.sort(rng.choice(N, min(n_land, N), replace=False))
    D = np.vstack([Db for _, Db in bfs_rows_iter(rp, ci, L)]).astype(np.float64)   # [nL, N]
    fin = np.isfinite(D)
    D[~fin] = D[fin].max() + 1
    D2 = D ** 2
    DL = D2[:, L]
    nL = len(L)
    H = np.eye(nL) - 1.0 / nL
    B = -0.5 * H @ DL @ H
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:dim]
    lam, V = vals[order], vecs[:, order]
    keep = lam > 1e-9
    lam, V = lam[keep], V[:, keep]
    Lsharp = (V / np.sqrt(lam)).T                                        # [dim, nL]
    mean_col = DL.mean(1, keepdims=True)                                  # [nL, 1]
    X = -0.5 * (Lsharp @ (D2 - mean_col)).T                              # [N, dim]
    return X - X.mean(0, keepdims=True)


def train_flexible(x, edge_index, kind, seed, dev, epochs=300, lr=1e-3, c=1.0, conv="SAGE"):
    """The encoder x geometry protocol of embedding_ablation/run_robustness_extension.py
    (2-layer GraphSAGE, 64 hidden, 16 out, exp map at the origin, Fermi-Dirac distance decoder,
    300 epochs, Adam 1e-3, wd 5e-4, uniform negatives), returning the embedding."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import geoopt
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv
    from common_hvgae import negative_sampling
    Conv = {"SAGE": SAGEConv, "GCN": GCNConv, "GAT": GATConv}[conv]
    torch.manual_seed(seed)
    N = x.size(0)
    if kind == "lorentz":
        ball = geoopt.Lorentz(k=torch.tensor(c))
        dist = ball.dist
    elif kind == "poincare":
        ball = geoopt.PoincareBall(c=c)
        dist = ball.dist
    else:
        ball = None
        dist = lambda a, b: torch.norm(a - b, dim=-1)

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = Conv(x.size(1), 64), Conv(64, 16)

        def forward(self, h, ei):
            h = self.c2(F.relu(self.c1(h, ei)), ei)
            if kind == "euclidean":
                return h
            if kind == "poincare":
                return ball.expmap0(h)
            return ball.expmap0(torch.cat([torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype), h], 1))
    x, ei = x.to(dev), edge_index.to(dev)
    model = Enc().to(dev)
    r = nn.Parameter(torch.tensor(2.0, device=dev))
    t = nn.Parameter(torch.tensor(1.0, device=dev))
    opt = torch.optim.Adam(list(model.parameters()) + [r, t], lr=lr, weight_decay=5e-4)
    E = ei.size(1)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(x, ei)
        pos = dist(z[ei[0]], z[ei[1]])
        ne = negative_sampling(ei, N, E).to(dev)
        neg = dist(z[ne[0]], z[ne[1]])
        loss = (-torch.log(torch.sigmoid((r - pos) / t) + 1e-8).mean()
                - torch.log(1 - torch.sigmoid((r - neg) / t) + 1e-8).mean())
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(x, ei).cpu().double().numpy()


def origin_distance(kind, x, c=1.0):
    """'Radius' of an embedding: distance from the origin (hyperbolic) or the norm (Euclidean)."""
    if kind == "lorentz":
        return np.sqrt(c) * np.arccosh(np.clip(x[:, 0] / np.sqrt(c), 1.0, None))
    if kind == "poincare":
        n = np.clip(np.sqrt((x ** 2).sum(1)) * np.sqrt(c), 0, 1 - 1e-12)
        return 2 / np.sqrt(c) * np.arctanh(n)
    return np.sqrt((x ** 2).sum(1))


# --------------------------------------------------------------------------- statistics
def outcome_stats(preds, outcome, idx, base_keys, controls=None, extras=None):
    """Spearman of each predictor with the outcome, partial Spearman given the controls, and
    cross-validated incremental R^2 of each extra predictor (or set) over the base set."""
    from s02_model_behaviour import cv_increment
    res = {"spearman": {k: spearman(v[idx], outcome) for k, v in preds.items()}}
    if controls is not None:
        res["partial_given_controls"] = {k: partial_spearman(v[idx], outcome, controls[idx])
                                         for k, v in preds.items()}
    base = np.column_stack([preds[k][idx] for k in base_keys])
    extras = extras or {}
    res["incremental_r2"] = cv_increment(base, {name: np.column_stack([preds[k][idx] for k in ks])
                                                for name, ks in extras.items()}, outcome)
    return res
