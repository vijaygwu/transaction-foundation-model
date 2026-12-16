"""Label-free embedding diagnostics: do they separate good from poor pretraining seeds?

Plan: docs/plans/seed-diagnostics.md
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

EMB = Path("data/embeddings_full")
GOOD = ["run1", "run1_seed2", "run2_seed2"]
POOR = ["run1_seed1", "run2", "run2_seed1"]
CKPTS = [f"r{r}_{s}" for r in (1, 2) for s in (500, 1000, 1500, 2000, 2500)]
REFS = ["random", "shipped"]
N, PAIRS = 50_000, 20_000


def metrics(key, idx, pairs):
    X = np.asarray(np.load(EMB / f"{key}_train.npy", mmap_mode="r")[idx], dtype=np.float32)
    sd = X.std(0)
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s**2
    p = s / s.sum()
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.linalg.norm(X, axis=1)
    return {
        "eff_rank": float(np.exp(-(p * np.log(p + 1e-12)).sum())),
        "participation": float(lam.sum() ** 2 / (lam**2).sum()),
        "top_pc_share": float(lam[0] / lam.sum()),
        "anisotropy": float((Xn[pairs[0]] * Xn[pairs[1]]).sum(1).mean()),
        "norm_cv": float(norms.std() / norms.mean()),
        "dead_dims": float((sd < 0.01 * np.median(sd)).mean()),
    }


def main():
    rng = np.random.default_rng(0)
    n_rows = np.load(EMB / "run1_train.npy", mmap_mode="r").shape[0]
    idx = np.sort(rng.choice(n_rows, N, replace=False))
    pairs = rng.integers(0, N, (2, PAIRS))
    res = json.load(open("docs/results/settle-embedding-result.json"))["heads"]
    ck = json.load(open("docs/results/settle-checkpoints.json"))["heads"]
    ap = {k: res[f"{k}_mlp"]["ap_mean"] for k in GOOD + POOR + REFS}
    ap.update({k: ck[f"{k}_mlp"]["ap_mean"] for k in CKPTS})

    out = {"metrics": {}, "ap": ap}
    for k in GOOD + POOR + CKPTS + REFS:
        out["metrics"][k] = metrics(k, idx, pairs)
        print(k, {a: round(b, 4) for a, b in out["metrics"][k].items()}, flush=True)

    verdict = {}
    trained = GOOD + POOR + CKPTS
    for m in out["metrics"][GOOD[0]]:
        g = [out["metrics"][k][m] for k in GOOD]
        b = [out["metrics"][k][m] for k in POOR]
        split = "good_high" if min(g) > max(b) else "good_low" if max(g) < min(b) else None
        rho, pv = spearmanr([out["metrics"][k][m] for k in trained], [ap[k] for k in trained])
        verdict[m] = {
            "split": split,
            "spearman_16": float(rho),
            "p_16": float(pv),
            "confirmed": bool(split and abs(rho) >= 0.7 and pv < 0.01),
        }
    out["verdict"] = verdict
    for m, v in verdict.items():
        print(m, v)
    json.dump(out, open("docs/results/seed-diagnostics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
