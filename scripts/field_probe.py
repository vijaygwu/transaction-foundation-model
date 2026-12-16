"""Linear probes: how much transaction detail do embeddings keep? No fraud labels.

Plan: docs/plans/field-probe.md
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

EMB = Path("data/embeddings_full")
CACHE = Path("data/history_cache")
GOOD = ["run1", "run1_seed2", "run2_seed2"]
POOR = ["run1_seed1", "run2", "run2_seed1"]
CKPTS = [f"r{r}_{s}" for r in (1, 2) for s in (500, 1000, 1500, 2000, 2500)]
REFS = ["random", "shipped"]
NFIT, NEVAL = 50_000, 20_000
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def softmax_probe(Xf, yf, Xe, ye, steps=300):
    classes, yf_i = np.unique(yf, return_inverse=True)
    lookup = {c: i for i, c in enumerate(classes)}
    ye_i = np.array([lookup.get(c, -1) for c in ye])
    torch.manual_seed(0)
    lin = torch.nn.Linear(Xf.shape[1], len(classes)).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    X, y = torch.tensor(Xf, device=DEV), torch.tensor(yf_i, device=DEV)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(X), y).backward()
        opt.step()
    with torch.no_grad():
        pred = lin(torch.tensor(Xe, device=DEV)).argmax(1).cpu().numpy()
    return float((pred == ye_i).mean())


def ridge_r2(Xf, yf, Xe, ye, alpha=1.0):
    """Rows with no history value (a card's first transaction, 0.02%) are dropped."""
    mf, me = np.isfinite(yf), np.isfinite(ye)
    Xf, yf, Xe, ye = Xf[mf], yf[mf], Xe[me], ye[me]
    A = np.c_[Xf, np.ones(len(Xf))]
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ yf)
    p = np.c_[Xe, np.ones(len(Xe))] @ w
    return float(1 - ((ye - p) ** 2).sum() / ((ye - ye.mean()) ** 2).sum())


def main():
    rng = np.random.default_rng(0)
    pos = np.load(CACHE / "train_pos.npy")
    idx = rng.choice(len(pos), NFIT + NEVAL, replace=False)
    fi, ei = np.sort(idx[:NFIT]), np.sort(idx[NFIT:])
    ids = np.load(CACHE / "ids.npy", mmap_mode="r")
    tok_f, tok_e = np.asarray(ids[pos[fi]]), np.asarray(ids[pos[ei]])
    hist = np.load(CACHE / "train_hist.npy", mmap_mode="r")
    h_f, h_e = np.asarray(hist[fi], np.float64), np.asarray(hist[ei], np.float64)
    names = json.load(open(CACHE / "meta.json"))["hist_names"]

    res = json.load(open("docs/results/settle-embedding-result.json"))["heads"]
    ck = json.load(open("docs/results/settle-checkpoints.json"))["heads"]
    ap = {k: res[f"{k}_mlp"]["ap_mean"] for k in GOOD + POOR + REFS}
    ap.update({k: ck[f"{k}_mlp"]["ap_mean"] for k in CKPTS})

    out = {"ap": ap, "probe": {}}
    for k in GOOD + POOR + CKPTS + REFS:
        E = np.load(EMB / f"{k}_train.npy", mmap_mode="r")
        Xf, Xe = np.asarray(E[fi], np.float32), np.asarray(E[ei], np.float32)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        Xf, Xe = (Xf - mu) / sd, (Xe - mu) / sd
        acc = [softmax_probe(Xf, tok_f[:, j], Xe, tok_e[:, j]) for j in range(tok_f.shape[1])]
        r2 = {n: ridge_r2(Xf.astype(np.float64), h_f[:, j], Xe.astype(np.float64), h_e[:, j])
              for j, n in enumerate(names)}
        out["probe"][k] = {"field_acc": acc, "mean_field_acc": float(np.mean(acc)),
                           "hist_r2": r2, "mean_hist_r2": float(np.mean(list(r2.values())))}
        print(k, round(out["probe"][k]["mean_field_acc"], 4), round(out["probe"][k]["mean_hist_r2"], 4),
              [round(a, 3) for a in acc], {n: round(v, 3) for n, v in r2.items()}, flush=True)

    trained = GOOD + POOR + CKPTS
    out["verdict"] = {}
    for m in ("mean_field_acc", "mean_hist_r2"):
        g = [out["probe"][k][m] for k in GOOD]
        b = [out["probe"][k][m] for k in POOR]
        split = "good_high" if min(g) > max(b) else "good_low" if max(g) < min(b) else None
        rho, pv = spearmanr([out["probe"][k][m] for k in trained], [ap[k] for k in trained])
        out["verdict"][m] = {"split": split, "spearman_16": float(rho), "p_16": float(pv),
                             "confirmed": bool(split and abs(rho) >= 0.7 and pv < 0.01)}
        print(m, out["verdict"][m])
    json.dump(out, open("docs/results/field-probe.json", "w"), indent=2)


if __name__ == "__main__":
    main()
