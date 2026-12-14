"""Score decoder embeddings with a linear head and an MLP in place of XGBoost.

  eval_embedding_heads.py --embed shipped=DIR run1=DIR run2=DIR --out FILE.json

Embeddings only: 10 seeds per head. Combined: the MLP's out-of-fold fraud score
is stacked as one extra column beside the raw features for XGBoost (notebook
05's raw settings, 10 seeds). See docs/plans/embedding-heads.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_embedding_robustness as R

SPLITS = ["train", "val", "test"]
SEEDS = list(range(10))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def log(m):
    print(m, flush=True)


def make_head(kind):
    if kind == "linear":
        return torch.nn.Linear(512, 1)
    return torch.nn.Sequential(
        torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(64, 1))


@torch.no_grad()
def score(model, X):
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + 65536]).squeeze(1)) for i in range(0, len(X), 65536)]).cpu().numpy()


def fit(kind, seed, X, y, Xv, yv, others, epochs=30, patience=5):
    """Train one head; return scores for Xv and each tensor in `others` at the best-val-AP epoch."""
    torch.manual_seed(seed)
    model = make_head(kind).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_out, bad, best_ep = -1.0, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), 4096):
            idx = perm[i:i + 4096]
            opt.zero_grad()
            loss_fn(model(X[idx]).squeeze(1), y[idx]).backward()
            opt.step()
        pv = score(model, Xv)
        ap = average_precision_score(yv, pv)
        if ap > best:
            best, bad, best_ep = ap, 0, ep + 1
            best_out = (pv, [score(model, o) for o in others])
        else:
            bad += 1
            if bad >= patience:
                break
    return best_out[0], best_out[1], best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", nargs="+", required=True, help="NAME=DIR")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    embeds = {k: Path(p).resolve() for k, p in (s.split("=", 1) for s in a.embed)}

    first = next(iter(embeds.values()))
    rid = {s: np.load(first / f"{s}_row_ids.npy") for s in SPLITS}
    lbl = {s: np.load(first / f"{s}_labels.npy") for s in SPLITS}
    for d in embeds.values():
        for s in SPLITS:
            assert np.array_equal(np.load(d / f"{s}_row_ids.npy"), rid[s]), f"{d} {s} rows differ"
    y, yv, yt = lbl["train"], lbl["val"], lbl["test"]
    log(f"train {len(y):,} ({y.sum():,} fraud), val {yv.sum()} fraud, test {yt.sum()} fraud, device {DEV}")

    Rtr, Rva, Rte = R.raw_features(rid["train"], rid["val"], rid["test"], len(y))
    raw_preds = [R.fit_predict(R.NB_PARAMS["raw"], s, Rtr, y, Rva, yv, Rte, "A")[1] for s in SEEDS]
    raw_aps = [average_precision_score(yt, p) for p in raw_preds]
    raw_mean = np.mean(raw_preds, axis=0)
    out = {"raw_A": {"ap_mean": float(np.mean(raw_aps)), "ap_std": float(np.std(raw_aps))}, "models": {}}
    log(f"raw (XGBoost A): AP {np.mean(raw_aps):.4f}±{np.std(raw_aps):.4f}")

    y_t = torch.tensor(y, dtype=torch.float32, device=DEV)
    folds = np.random.default_rng(0).integers(0, 5, len(y))
    for name, d in embeds.items():
        log(f"== {name}")
        E = {s: np.load(d / f"{s}_embeddings.npy").astype(np.float32) for s in SPLITS}
        mu, sd = E["train"].mean(0), E["train"].std(0) + 1e-6
        X, Xv, Xt = (torch.tensor((E[s] - mu) / sd, device=DEV) for s in SPLITS)
        m = {}
        mlp_val, mlp_test = [], []
        for kind in ("linear", "mlp"):
            aps, aucs, eps = [], [], []
            for s in SEEDS:
                pv, (pt,), ep = fit(kind, s, X, y_t, Xv, yv, [Xt])
                aps.append(average_precision_score(yt, pt)); aucs.append(roc_auc_score(yt, pt)); eps.append(ep)
                if kind == "mlp":
                    mlp_val.append(pv); mlp_test.append(pt)
            m[kind] = {"ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)),
                       "auc_mean": float(np.mean(aucs)), "aps": [float(v) for v in aps],
                       "epochs_median": float(np.median(eps))}
            log(f"  {kind}: AP {np.mean(aps):.4f}±{np.std(aps):.4f}  AUC {np.mean(aucs):.4f}  epochs~{np.median(eps):.0f}")

        # stack: out-of-fold MLP score for the training rows, seed-averaged score for val/test
        oof = np.zeros(len(y), dtype=np.float32)
        for k in range(5):
            tr = torch.tensor(np.where(folds != k)[0], device=DEV)
            ho = torch.tensor(np.where(folds == k)[0], device=DEV)
            _, (ph,), _ = fit("mlp", 100 + k, X[tr], y_t[tr], Xv, yv, [X[ho]])
            oof[folds == k] = ph
        sv, st = np.mean(mlp_val, axis=0), np.mean(mlp_test, axis=0)
        Str, Sva, Ste = (np.hstack([r, c[:, None]]) for r, c in ((Rtr, oof), (Rva, sv), (Rte, st)))
        preds = [R.fit_predict(R.NB_PARAMS["raw"], s, Str, y, Sva, yv, Ste, "A")[1] for s in SEEDS]
        aps = [average_precision_score(yt, p) for p in preds]
        m["raw_plus_mlp_score"] = {"ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)),
                                   "aps": [float(v) for v in aps],
                                   "oof_train_ap": float(average_precision_score(y, oof)),
                                   "minus_raw": R.paired_boot(yt, np.mean(preds, axis=0), raw_mean)}
        log(f"  raw + MLP score: AP {np.mean(aps):.4f}±{np.std(aps):.4f}  minus raw {m['raw_plus_mlp_score']['minus_raw']}")
        out["models"][name] = m
        json.dump(out, open(a.out, "w"), indent=2)
        del X, Xv, Xt, E
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
