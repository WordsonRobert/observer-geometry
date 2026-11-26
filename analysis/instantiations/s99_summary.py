"""
s99_summary.py -- collects the headline numbers of every step into results/instantiations/SUMMARY.md
(a quick read; the JSON files hold everything). Safe to run at any time.
"""
import json
from common import DATASETS, DISPLAY, OUT, log


def load(name):
    p = OUT / name
    return json.load(open(p)) if p.exists() else None


def f(x, nd=3):
    return "--" if x is None else (f"{x:+.{nd}f}" if isinstance(x, float) and x < 0 else f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def main():
    L = ["# analysis/instantiations -- summary", ""]

    L += ["## s00  Exact vs Monte Carlo descriptor", "", "| Dataset | K* | rho(exact, MC) | mean abs diff |", "|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"s00_exact_{ds}.json")
        if d:
            L.append(f"| {DISPLAY[ds]} | {d['K_star']} | {f(d['spearman_exact_vs_mc'], 4)} | {d['mean_abs_diff']:.2e} |")

    L += ["", "## s01  Distortion of the embeddings w.r.t. shortest-path distance", "",
          "| Dataset | rho(d_emb, d_G) | D_avg | MAP | random: rho / D_avg / MAP |", "|---|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"s01_distortion_{ds}.json")
        if d:
            m, r = d["main_hvgae_lorentz"], d["random_gaussian_R16"]
            L.append(f"| {DISPLAY[ds]} | {f(m['spearman_dist'])} | {f(m['D_avg'])} | {f(m['MAP'])} | "
                     f"{f(r['spearman_dist'])} / {f(r['D_avg'])} / {f(r['MAP'])} |")

    L += ["", "## s02  Model behaviour (GCN depth 2/4/8)", ""]
    for ds in ["cora", "citeseer"]:
        d = load(f"s02_model_behaviour_{ds}.json")
        if not d:
            continue
        ta = ", ".join(f"{k} {v['mean']:.3f}" for k, v in d["test_accuracy"].items())
        L += [f"**{DISPLAY[ds]}** (test acc: {ta})", "",
              "| Outcome | rho(Phi) | partial rho(Phi given log deg) | rho(Phi_G) | dR2 +Phi (XGB) | folds>0 | dR2 +Phi_G (XGB) |",
              "|---|---|---|---|---|---|---|"]
        for o, s in d["stats"].items():
            a = s["incremental_r2"]["+Phi"]["xgb"]
            b = s["incremental_r2"]["+Phi_G"]["xgb"]
            L.append(f"| {o} | {f(s['spearman']['Phi'])} | {f(s['partial_given_logdegree']['Phi'])} | "
                     f"{f(s['spearman']['Phi_G'])} | {f(a['delta_r2_mean'], 4)} +- {f(a['delta_r2_sd'], 4)} | "
                     f"{a['folds_positive']}/{a['n_folds']} | {f(b['delta_r2_mean'], 4)} |")
        L.append("")

    L += ["## s03  Table 3 on the exact descriptor (Monte Carlo version in brackets)", "",
          "| Dataset | best centrality | linear R2 | XGB R2 | rank rec. | community | +radius | radius rho |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"s03_tables_{ds}.json")
        if d:
            e, m = d["exact"], d["mc"]
            L.append(f"| {DISPLAY[ds]} | {e['centralities']['best']} {f(e['centralities']['best_rho'])} [{f(m['centralities']['best_rho'])}] | "
                     f"{f(e['linear_r2'])} [{f(m['linear_r2'])}] | {f(e['xgb_r2'])} [{f(m['xgb_r2'])}] | "
                     f"{f(e['rank_recovery'])} [{f(m['rank_recovery'])}] | {f(e['community_xgb_r2'])} [{f(m['community_xgb_r2'])}] | "
                     f"{f(e['plus_radius']['xgb_r2'])} [{f(m['plus_radius']['xgb_r2'])}] | {f(e['radius_rho'])} [{f(m['radius_rho'])}] |")
    L += ["", "Same-embedding baselines (exact): XGBoost R2 random split (community holdout)", "",
          "| Dataset | rho(Phi, mu(s,V)) | rho(Phi, unnormalized Phi) | radius only | mu(s,V) only | radius + mu | 7 centr. + radius + mu |",
          "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"s03_tables_{ds}.json")
        if d:
            b = d["exact"]["same_embedding_baselines"]
            g = lambda k: f"{f(b[k]['random']['xgb_r2'])} ({f(b[k].get('community', {}).get('xgb_r2'))})"
            L.append(f"| {DISPLAY[ds]} | {f(b['rho_total_mass'])} | {f(b['rho_unnormalized_phi'])} | {g('radius_only')} | "
                     f"{g('total_mass_only')} | {g('radius_plus_total_mass')} | {g('classical_plus_radius_plus_total_mass')} |")
    t = load("s03_transfer.json")
    if t:
        L += ["", f"Transfer (exact): mean cross rho {t['exact']['mean_cross_spearman']}, held-out within "
                  f"{t['exact']['mean_heldout_within']}, negative R2 {t['exact']['n_negative_r2']}/{t['exact']['n_cross']} "
                  f"[MC: {t['mc']['mean_cross_spearman']}, {t['mc']['mean_heldout_within']}, {t['mc']['n_negative_r2']}/{t['mc']['n_cross']}]"]

    L += ["", "## s04  Encoder-free instantiation (graph metric)", "",
          "| Dataset | best centrality (rho) | rho(Phi_G, mu_G) | rho(Phi_G, Phi_emb) | linear R2 | XGB R2 | community XGB R2 |",
          "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"s04_graph_metric_{ds}.json")
        if d:
            r = d["reconstruction_classical7"]
            L.append(f"| {DISPLAY[ds]} | {d['centralities']['best']} {f(d['centralities']['best_rho'])} | {f(d['rho_with_muG_total_mass'])} | "
                     f"{f(d['rho_with_embedding_phi_exact'] or d['rho_with_embedding_phi_mc'])} | {f(r['random']['linear_r2'])} | "
                     f"{f(r['random']['xgb_r2'])} | {f(r.get('community', {}).get('xgb_r2'))} |")

    d = load("s05_robustness.json")
    if d:
        L += ["", "## s05  Robustness", ""]
        if "cora_exact_table2" in d:
            c = d["cora_exact_table2"]
            L.append("Cora, exact Phi: " + "; ".join(f"{k} {v['mean']:.3f} ({v['min']:.3f}-{v['max']:.3f})"
                                                  for k, v in c.items() if isinstance(v, dict) and "mean" in v))
        for ds, v in (d.get("main_embedding_in_matrix") or {}).items():
            L.append(f"- {DISPLAY[ds]}: main embedding vs HVGAE seeds {v['main_vs_seeds']} (seed floor {v['seed_floor_mean']})")
        for ds, v in (d.get("simulator_only_floor") or {}).items():
            L.append(f"- {DISPLAY[ds]}: simulator-only rho(MC_a, MC_b) = {f(v['rho_mc_vs_mc_independent_seeds'], 4)}, "
                     f"rho(MC, exact) = {[round(x, 4) for x in v['rho_mc_vs_exact']]}")

    L += ["", "## s06  Shallow (non-GNN) embeddings", "",
          "| Dataset | geometry | MAP | D_avg | rho(d_emb,d_G) | rho vs main Phi | rho vs Phi_G | best centrality | XGB R2 (comm.) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ds in ["cora", "citeseer", "go_dag"]:
        d = load(f"s06_shallow_{ds}.json")
        if d:
            for g in ("poincare", "euclidean"):
                e = d[g]
                r = e["reconstruction_classical7"]
                L.append(f"| {DISPLAY[ds]} | {g} | {f(e['distortion']['MAP'])} | {f(e['distortion']['D_avg'])} | "
                         f"{f(e['distortion']['spearman_dist'])} | {f(e['rho_vs_main_phi'])} | {f(e['rho_vs_phiG'])} | "
                         f"{e['centralities']['best']} {f(e['centralities']['best_rho'])} | "
                         f"{f(r['random']['xgb_r2'])} ({f(r.get('community', {}).get('xgb_r2'))}) |")

    L += ["", "## s07  Random-embedding null vs trained embedding (same protocol)", "",
          "| Dataset | random: best abs rho | random: XGB R2 / rank rec | trained: XGB R2 / rank rec | rho(random, trained) |",
          "|---|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"s07_random_null_{ds}.json")
        if d:
            a = d["random_embedding"]
            ar = a["reconstruction_classical7"]["random"]
            tr = d.get("trained_embedding_exact", {}).get("reconstruction_classical7", {}).get("random", {})
            L.append(f"| {DISPLAY[ds]} | {f(abs(a['centralities']['best_rho']))} | {f(ar['xgb_r2'])} / {f(ar['xgb_rank_recovery'])} | "
                     f"{f(tr.get('xgb_r2'))} / {f(tr.get('xgb_rank_recovery'))} | {f(d.get('rho_random_vs_trained'))} |")
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    log(f"wrote {OUT / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
