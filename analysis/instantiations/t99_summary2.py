"""t99_summary2.py -- headline numbers of the second batch (t01-t05) in results/instantiations/SUMMARY2.md."""
import json
from common import DATASETS, DISPLAY, OUT, log


def load(n):
    p = OUT / n
    return json.load(open(p)) if p.exists() else None


def f(x, nd=3):
    if x is None:
        return "--"
    if isinstance(x, (int, float)):
        return f"{x:+.{nd}f}" if x < 0 else f"{x:.{nd}f}"
    return str(x)


def main():
    L = ["# analysis/instantiations -- batch 2 summary", ""]

    L += ["## t01  Over-squashing reading (Section 7.1) on trained GCNs", "",
          "| Dataset | depth | rho(T_m, measured far share) | CV R2 of T_m alone (lin / XGB) | +T_m over centralities+radius (XGB dR2) | +Phi over T_m | +curvature over T_m | +resistance over T_m |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in ["cora", "citeseer"]:
        d = load(f"t01_oversquashing_{ds}.json")
        if not d:
            continue
        for Lm in (4, 8):
            s = d[f"far{Lm}"]
            inc = s["incremental_r2"]
            L.append(f"| {DISPLAY[ds]} | {Lm} | {f(s['spearman'][f'T{Lm}'])} | {f(s['T_alone_cv_r2']['linear'])} / {f(s['T_alone_cv_r2']['xgb'])} | "
                     f"{f(s['over_centralities_radius']['+T']['xgb']['delta_r2_mean'], 4)} | {f(inc['+Phi']['xgb']['delta_r2_mean'], 4)} | "
                     f"{f(inc['+BFC']['xgb']['delta_r2_mean'], 4)} | {f(inc['+R_mean']['xgb']['delta_r2_mean'], 4)} |")
    L += ["", "Correlations of the cited encoder-independent quantities with the framework's descriptors (all nodes):", "",
          "| Dataset | rho(Phi, BFC_mean) | rho(Phi, R_mean) | rho(Phi, T4) | rho(Phi_G, BFC_mean) | rho(Phi_G, R_mean) | rho(Phi_G, T4) | rho(T4, Harmonic) |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in ["cora", "citeseer"]:
        d = load(f"t01_oversquashing_{ds}.json")
        if d:
            M = d["correlation_matrix_all_nodes"]
            L.append(f"| {DISPLAY[ds]} | {f(M['Phi']['BFC_mean'])} | {f(M['Phi']['R_mean'])} | {f(M['Phi']['T4'])} | "
                     f"{f(M['Phi_G']['BFC_mean'])} | {f(M['Phi_G']['R_mean'])} | {f(M['Phi_G']['T4'])} | {f(M['T4']['Harmonic'])} |")

    L += ["", "## t02  Per-node gain from rewiring (FoSR-style, 5% edges added; random control)", ""]
    for ds in ["cora", "citeseer"]:
        d = load(f"t02_rewiring_{ds}.json")
        if not d:
            continue
        ta = ", ".join(f"{k} {v['mean']:.3f}" for k, v in d["test_accuracy"].items())
        L += [f"**{DISPLAY[ds]}** (test acc: {ta})", "",
              "| Outcome | mean gain | rho(Phi) | partial rho(Phi) | rho(BFC_mean) | rho(R_mean) | rho(T4) | base R2 | dR2 +Phi | +Phi_G | +T4 | +BFC | +R |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for o, s in d["stats"].items():
            inc = s["incremental_r2"]
            g = lambda k: f(inc[k]["xgb"]["delta_r2_mean"], 4)
            L.append(f"| {o} | {f(d['mean_gain'][o], 4)} | {f(s['spearman']['Phi'])} | {f(s['partial_given_controls']['Phi'])} | "
                     f"{f(s['spearman']['BFC_mean'])} | {f(s['spearman']['R_mean'])} | {f(s['spearman']['T4'])} | "
                     f"{f(inc['+Phi']['xgb']['base_r2_mean'])} | {g('+Phi')} | {g('+Phi_G')} | {g('+T4')} | {g('+BFC')} | {g('+R_mean')} |")
        L.append("")

    L += ["## t03  Does a small hidden fraction mean global structure is inferable from the local view?", "",
          "Prediction of the removed interpretation: rho(Phi, error) > 0.", "",
          "| Dataset | instantiation | error | mean | rho(Phi, error) | partial (given E|O|, log deg) | rho(E|O|, error) |",
          "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"t03_inference_{ds}.json")
        if not d:
            continue
        for inst in ("embedding", "graph_metric"):
            for e in ("E_label", "E_degree"):
                r = d.get(inst, {}).get(e)
                if r:
                    L.append(f"| {DISPLAY[ds]} | {inst} | {e} | {f(r['mean'])} | {f(r['spearman_phi'])} | "
                             f"{f(r['partial_phi_given_nobs_logdeg'])} | {f(r['spearman_nobs'])} |")

    L += ["", "## t04  Embedding families, geometries and seeds", ""]
    for ds in ["cora", "citeseer", "go_dag"]:
        d = load(f"t04_embeddings_{ds}.json")
        if not d:
            continue
        F1, F2, F3 = d["F1_seed_and_family"], d["F2_hyperbolic_vs_euclidean"], d["F3_faithfulness"]
        L += [f"**{DISPLAY[ds]}**", "",
              "| Family | seed floor | vs main Phi | vs Phi_G | MAP | rho(d_emb, d_G) | D_avg | XGB R2 from centralities | best abs rho | rho(Phi, origin dist.) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for fam, v in F2.items():
            L.append(f"| {fam} | {f(v['seed_floor'])} | {f(F1['family_vs_main'][fam])} | {f(F1['family_vs_PhiG'][fam])} | {f(v['MAP'])} | "
                     f"{f(v['rho_dist'])} | {f(v['D_avg'])} | {f(v['xgb_r2_from_centralities'])} | {f(v['best_centrality_abs_rho'])} | "
                     f"{f(v['rho_origin_distance'])} |")
        for n in ("main", "lmds", "random"):
            e = d["embeddings"][n]
            L.append(f"| {n} | -- | {f(e['rho_main'])} | {f(e['rho_phiG'])} | {f(e['distortion']['MAP'])} | {f(e['distortion']['spearman_dist'])} | "
                     f"{f(e['distortion']['D_avg'])} | {f(e['xgb_r2'])} | {f(abs(e['centralities']['best_rho']))} | {f(e['rho_origin_distance'])} |")
        L += ["", "Between families: " + "; ".join(f"{k} {f(v)}" for k, v in F1["between_families"].items()),
              "", f"F3 (across {F3['n_embeddings']} embeddings): faithfulness vs agreement with Phi_G: rho_dist {f(F3['rho_dist_vs_rho_phiG'])}, "
              f"MAP {f(F3['MAP_vs_rho_phiG'])}; faithfulness vs predictability from centralities: rho_dist {f(F3['rho_dist_vs_xgb_r2'])}, "
              f"MAP {f(F3['MAP_vs_xgb_r2'])}", ""]

    L += ["## t05  Community holdout across Louvain partitions (seeds 0-4)", "",
          "| Dataset | exact Phi: XGB R2 mean +- sd (min-max) | rank rec. | random null XGB R2 |", "|---|---|---|---|"]
    for ds in DATASETS:
        d = load(f"t05_partitions_{ds}.json")
        if d:
            e, r = d["summary"]["exact"], d["summary"]["random_null"]
            L.append(f"| {DISPLAY[ds]} | {f(e['xgb_r2']['mean'])} +- {f(e['xgb_r2']['sd'])} ({f(e['xgb_r2']['min'])}-{f(e['xgb_r2']['max'])}) | "
                     f"{f(e['xgb_rank_recovery']['mean'])} +- {f(e['xgb_rank_recovery']['sd'])} | {f(r['xgb_r2']['mean'])} |")
    (OUT / "SUMMARY2.md").write_text("\n".join(L) + "\n")
    log(f"wrote {OUT / 'SUMMARY2.md'}")


if __name__ == "__main__":
    main()
