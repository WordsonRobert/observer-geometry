"""
s08_corr_profiles.py -- Appendix F.2, Table 30: correlation of the exact descriptor with the seven
classical centralities on Cora under Spearman, Kendall and Pearson, with p-values.

Uses the exact-descriptor cache written by s00 (Proposition 2, K*, delta = 1, eps = 1/50) and the
repository's cached centralities (<repo>/cora/_classical_features_cache.npy).

Output: results/instantiations/s08_corr_profiles_cora.json        Runtime: seconds.
Usage:  python s08_corr_profiles.py
"""
from scipy import stats
from common import FEATURES, OUT, load_exact, load_features, write_json


def main(ds="cora"):
    phi = load_exact(ds)["phi"]
    X = load_features(ds)
    res = {}
    for j, f in enumerate(FEATURES):
        s, k, p = stats.spearmanr(phi, X[:, j]), stats.kendalltau(phi, X[:, j]), stats.pearsonr(phi, X[:, j])
        res[f] = {"spearman_rho": float(s[0]), "spearman_p": float(s[1]), "kendall_tau": float(k[0]),
                  "kendall_p": float(k[1]), "pearson_r": float(p[0]), "pearson_p": float(p[1])}
    write_json({"dataset": "Cora", "descriptor": "exact", "correlations": res}, OUT / f"s08_corr_profiles_{ds}.json")


if __name__ == "__main__":
    main()
