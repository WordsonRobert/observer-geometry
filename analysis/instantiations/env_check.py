"""env_check.py -- verifies packages, GPU, and that every repo artifact the analyses read is present."""
import importlib
import os
import sys
from pathlib import Path

ok = True
print("python", sys.version.split()[0])
for m in ["numpy", "scipy", "sklearn", "networkx", "numba", "xgboost", "torch", "torch_geometric", "geoopt"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:16s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        ok = False
        print(f"  {m:16s} MISSING ({e})")
try:
    import torch
    cuda = torch.cuda.is_available()
    print("  cuda available:", cuda, torch.cuda.get_device_name(0) if cuda else "(CPU only: s02/s05/s06 will be slow)")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("OG_REPO", HERE.parent.parent)).resolve()
print("repo:", REPO)
need = ["exact_phi.py", "vectorized_simulate.py", "phi_utils.py", "common_hvgae.py",
        "analysis/exact_phi_all.py", "analysis/_common.py",
        "embedding_ablation/run_robustness_extension.py"]
for ds in ["cora", "citeseer", "go_dag", "string_ppi", "obgn_arxiv"]:
    need += [f"{ds}/hvgae_embedding/{f}" for f in
             ["embedding.pt", "chosen_curvature.txt", "phi_full_meanstd.pt", "transition_kernel.pt"]]
    need.append(f"{ds}/_classical_features_cache.npy")
need += ["cora/data/Cora/raw/ind.cora.graph", "citeseer/data/Citeseer/raw/ind.citeseer.graph"]
missing = [p for p in need if not (REPO / p).exists()]
for p in missing:
    print("  MISSING repo file:", p)
ok = ok and not missing
print("ENV OK" if ok else "ENV NOT OK -- fix the items above (pip install <pkg>, or set OG_REPO)")
sys.exit(0 if ok else 1)
