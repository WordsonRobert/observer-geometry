"""
s02_model_behaviour.py -- does Phi relate to how message-passing networks behave per node?
(Paper: Section 6.7, Appendix A.15.)

ANALYSIS PLAN (fixed before running; report whatever comes out):
  Data      Cora and Citeseer, Planetoid public split, node order checked against the Phi rows.
  Models    GCN with L in {2, 4, 8} layers (hidden 64, ReLU, dropout 0.5, Adam lr 0.01,
            weight decay 5e-4, up to 400 epochs, best validation accuracy kept), 10 seeds each.
  Outcomes  per node v outside the training set:
            O1  acc2(v)            mean correctness of the 2-layer GCN over seeds (shallow error)
            O2  gain4(v)           acc4(v) - acc2(v)
            O3  gain8(v)           acc8(v) - acc2(v)                      (shallow vs deep)
            O4  far4(v), O5 far8(v)  share of the input sensitivity of v's logits that comes from
                nodes at graph distance >= 3:  sum_{u: d(u,v) >= 3} J_vu / sum_u J_vu with
                J_vu = sum_{c,f} |d logit_vc / d x_uf|, for the 4- and 8-layer GCNs (seeds 0-2),
                on a fixed random sample of target nodes (default 800).
  Predictors  Phi (exact, main embedding), Phi_G (encoder-free, s04), hyperbolic radius,
            total kernel mass mu(s, V), expected hidden count, and the seven classical centralities.
  Statistics  (a) Spearman of each predictor with each outcome;
            (b) partial Spearman given log degree;
            (c) cross-validated incremental R^2 (5-fold x 3 repeats; XGBoost depth 3, 200
                trees, and linear): base = 7 centralities + radius; base + Phi; base + Phi_G;
                base + Phi + Phi_G. Reported as mean Delta R^2, its s.d. over folds and the
                number of folds with Delta R^2 > 0.
  Primary   Delta R^2 (XGBoost) of adding Phi to the base model for O1, O3 and O5.

Requires: s00 (exact Phi) and s04 (Phi_G) for the dataset. GPU recommended (CPU works:
          set OG_TARGETS=300 to keep the Jacobian step short).
Outputs:  results/instantiations/s02_model_behaviour_<ds>.json, results/instantiations/arrays/s02_outcomes_<ds>.npz
Runtime:  ~10-20 min per dataset on a laptop GPU.
Usage:    python s02_model_behaviour.py [--datasets cora,citeseer]
"""
import os
import time
import numpy as np
from common import (ARR, DISPLAY, OUT, REPO, FEATURES, bfs_rows_iter, cli_datasets, done, load_csr,
                    load_exact, load_features, load_main_embedding, log, partial_spearman, r3,
                    radius, spearman, write_json)

DEPTHS = (2, 4, 8)
N_SEEDS = int(os.environ.get("OG_MB_SEEDS", 10))
JAC_SEEDS = tuple(s for s in (0, 1, 2) if s < N_SEEDS)
N_TARGETS = int(os.environ.get("OG_TARGETS", 800))


def load_planetoid(ds, rp, ci):
    import torch
    from torch_geometric.datasets import Planetoid
    data = Planetoid(root=str(REPO / ds / "data"), name={"cora": "Cora", "citeseer": "Citeseer"}[ds])[0]
    N = len(rp) - 1
    assert data.num_nodes == N, f"Planetoid has {data.num_nodes} nodes, Phi has {N}"
    ei = data.edge_index.numpy()
    ei = ei[:, ei[0] != ei[1]]
    a = set(zip(ei[0].tolist(), ei[1].tolist()))
    src = np.repeat(np.arange(N), np.diff(rp))
    b = set(zip(src.tolist(), ci.tolist()))
    if a != b:
        raise RuntimeError(f"[{ds}] Planetoid edges differ from the Phi graph "
                           f"({len(a ^ b)} edges in the symmetric difference): node order mismatch")
    return data


def make_gcn(in_dim, out_dim, L, hidden=64, p=0.5):
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv

    class GCN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            dims = [in_dim] + [hidden] * (L - 1) + [out_dim]
            self.convs = torch.nn.ModuleList([GCNConv(dims[i], dims[i + 1], cached=True) for i in range(L)])

        def forward(self, x, ei):
            for i, conv in enumerate(self.convs):
                x = F.dropout(x, p, self.training)
                x = conv(x, ei)
                if i < L - 1:
                    x = F.relu(x)
            return x
    return GCN()


def train(data, L, seed, dev):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = make_gcn(data.num_features, int(data.y.max()) + 1, L).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    best, best_state, bad = -1, None, 0
    for ep in range(400):
        m.train()
        opt.zero_grad()
        out = m(data.x, data.edge_index)
        F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            pred = m(data.x, data.edge_index).argmax(1)
            va = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
        if va > best:
            best, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 100:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m


def sensitivity(m, data, targets, D_far):
    """J_vu summed over classes and features, normalized share from distance >= 3."""
    import torch
    x = data.x.clone().requires_grad_(True)
    out = m(x, data.edge_index)
    C = out.shape[1]
    far, tot = np.zeros(len(targets)), np.zeros(len(targets))
    for i, v in enumerate(targets):
        acc = torch.zeros(data.num_nodes, device=x.device)
        for c in range(C):
            g, = torch.autograd.grad(out[v, c], x, retain_graph=True)
            acc += g.abs().sum(1)
        a = acc.cpu().numpy()
        tot[i] = a.sum()
        far[i] = a[D_far[i]].sum()
    return np.where(tot > 0, far / np.maximum(tot, 1e-30), 0.0)


def cv_increment(base, extra_sets, y, nrep=3, nfold=5):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import RepeatedKFold
    from xgboost import XGBRegressor
    rkf = RepeatedKFold(n_splits=nfold, n_repeats=nrep, random_state=0)
    out = {}
    for name, extra in extra_sets.items():
        Xb, Xf = base, np.column_stack([base, extra])
        d = {"xgb": [], "linear": []}
        base_scores = {"xgb": [], "linear": []}
        for k, (tr, te) in enumerate(rkf.split(Xb)):
            for mdl in ("xgb", "linear"):
                mk = (lambda: XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                           random_state=k, verbosity=0)) if mdl == "xgb" else LinearRegression
                rb = r2_score(y[te], mk().fit(Xb[tr], y[tr]).predict(Xb[te]))
                rf = r2_score(y[te], mk().fit(Xf[tr], y[tr]).predict(Xf[te]))
                d[mdl].append(rf - rb)
                base_scores[mdl].append(rb)
        out[name] = {mdl: {"delta_r2_mean": r3(np.mean(v)), "delta_r2_sd": r3(np.std(v)),
                           "folds_positive": int(np.sum(np.array(v) > 0)), "n_folds": len(v),
                           "base_r2_mean": r3(np.mean(base_scores[mdl]))} for mdl, v in d.items()}
    return out


def main():
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ds in cli_datasets(["cora", "citeseer"]):
        out_path = OUT / f"s02_model_behaviour_{ds}.json"
        if done(out_path):
            log(f"[{ds}] s02 already done")
            continue
        t0 = time.time()
        rp, ci = load_csr(ds)
        N = len(rp) - 1
        data = load_planetoid(ds, rp, ci).to(dev)
        y = data.y.cpu().numpy()
        evaln = np.where(~data.train_mask.cpu().numpy())[0]
        ex = load_exact(ds)
        gpath = ARR / f"phiG_{ds}.npz"
        if not gpath.exists():
            raise FileNotFoundError(f"{gpath} missing -- run s04_graph_metric.py --datasets {ds} first")
        g = np.load(gpath)
        assert len(g["sources"]) == N
        z, c = load_main_embedding(ds)
        X7 = load_features(ds)
        preds = {"Phi": ex["phi"], "Phi_G": g["phiG"], "radius": radius(z, c),
                 "total_mass": ex["W"], "hidden_count": ex["hidden_count"]}
        preds.update({f: X7[:, j] for j, f in enumerate(FEATURES)})
        logdeg = np.log1p(np.diff(rp)).astype(float)    # partial correlations are rank-based

        # ---- training and per-node correctness
        correct = {L: np.zeros((N_SEEDS, N)) for L in DEPTHS}
        test_acc = {L: [] for L in DEPTHS}
        models = {}
        for L in DEPTHS:
            for s in range(N_SEEDS):
                m = train(data, L, s, dev)
                with torch.no_grad():
                    pred = m(data.x, data.edge_index).argmax(1).cpu().numpy()
                correct[L][s] = (pred == y)
                test_acc[L].append(float((pred == y)[data.test_mask.cpu().numpy()].mean()))
                if L > 2 and s in JAC_SEEDS:
                    models[(L, s)] = m
            log(f"[{ds}] GCN-{L}: test acc {np.mean(test_acc[L]):.3f} +- {np.std(test_acc[L]):.3f}")
        acc = {L: correct[L].mean(0) for L in DEPTHS}
        outcomes = {"acc2": acc[2], "gain4": acc[4] - acc[2], "gain8": acc[8] - acc[2]}

        # ---- distant-node sensitivity on a fixed target sample
        rng = np.random.RandomState(0)
        targets = np.sort(rng.choice(evaln, min(N_TARGETS, len(evaln)), replace=False))
        D = np.vstack([Db for _, Db in bfs_rows_iter(rp, ci, targets)])
        D_far = [np.where(D[i] >= 3)[0] for i in range(len(targets))]   # includes unreachable (inf)
        far = {}
        for L in (4, 8):
            vals = [sensitivity(models[(L, s)], data, targets, D_far) for s in JAC_SEEDS]
            far[L] = np.mean(vals, 0)
            log(f"[{ds}] GCN-{L}: mean share of sensitivity from distance >= 3: {far[L].mean():.3f}")
        np.savez_compressed(ARR / f"s02_outcomes_{ds}.npz", evaln=evaln, targets=targets,
                            **{k: v for k, v in outcomes.items()}, far4=far[4], far8=far[8])

        # ---- statistics
        def analyse(idx, yv):
            res = {"spearman": {k: spearman(p[idx], yv) for k, p in preds.items()},
                   "partial_given_logdegree": {k: partial_spearman(p[idx], yv, logdeg[idx])
                                               for k, p in preds.items() if k != "Degree"}}
            base = np.column_stack([X7[idx], preds["radius"][idx]])
            res["incremental_r2"] = cv_increment(base, {
                "+Phi": preds["Phi"][idx], "+Phi_G": preds["Phi_G"][idx],
                "+Phi+Phi_G": np.column_stack([preds["Phi"][idx], preds["Phi_G"][idx]])}, yv)
            return res
        stats = {}
        for name, v in outcomes.items():
            stats[name] = analyse(evaln, v[evaln])
        stats["far4"] = analyse(targets, far[4])
        stats["far8"] = analyse(targets, far[8])
        for name in ("acc2", "gain8", "far8"):
            inc = stats[name]["incremental_r2"]["+Phi"]["xgb"]
            log(f"[{ds}] PRIMARY {name}: rho(Phi)={stats[name]['spearman']['Phi']:.3f}  "
                f"partial|logdeg={stats[name]['partial_given_logdegree']['Phi']:.3f}  "
                f"dR2(+Phi, XGB)={inc['delta_r2_mean']:+.4f} +- {inc['delta_r2_sd']:.4f} "
                f"({inc['folds_positive']}/{inc['n_folds']} folds > 0)")
        write_json({"dataset": DISPLAY[ds], "device": str(dev), "n_eval_nodes": int(len(evaln)),
                    "n_targets": int(len(targets)), "seeds": N_SEEDS, "jacobian_seeds": list(JAC_SEEDS),
                    "test_accuracy": {f"GCN-{L}": {"mean": r3(np.mean(v)), "sd": r3(np.std(v))}
                                      for L, v in test_acc.items()},
                    "outcome_means": {k: r3(v[evaln].mean()) for k, v in outcomes.items()} |
                                     {"far4": r3(far[4].mean()), "far8": r3(far[8].mean())},
                    "stats": stats, "seconds": r3(time.time() - t0)}, out_path)


if __name__ == "__main__":
    main()
