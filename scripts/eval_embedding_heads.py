"""Score decoder embeddings with a linear head and an MLP in place of XGBoost.

  eval_embedding_heads.py heads --embed shipped=DIR run1=DIR run2=DIR --out FILE.json
  eval_embedding_heads.py stack --embed shipped=DIR run1=DIR run2=DIR --out FILE.json

Run `heads` first, then `stack` with the same arguments. They are separate
processes because PyTorch and XGBoost crash when loaded together on macOS
(each brings its own OpenMP runtime).

Embeddings only: 10 seeds per head. Combined: the MLP's out-of-fold fraud score
is stacked as one extra column beside the raw features for XGBoost (notebook
05's raw settings, 10 seeds). See docs/plans/embedding-heads.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_embedding_robustness as R

SPLITS = ["train", "val", "test"]
SEEDS = list(range(10))
CACHE = R.ROOT / "data" / "embeddings_heads"     # MLP scores passed from `heads` to `stack`


def log(m):
    print(m, flush=True)


def make_head(kind):
    import torch
    if kind == "linear":
        return torch.nn.Linear(512, 1)
    return torch.nn.Sequential(
        torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(64, 1))


def score(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(X[i:i + 65536]).squeeze(1)) for i in range(0, len(X), 65536)]).cpu().numpy()


def fit(kind, seed, X, y, Xv, yv, others, epochs=30, patience=5):
    """Train one head; return scores for Xv and each tensor in `others` at the best-val-AP epoch."""
    import torch
    DEV = X.device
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


def load_rows(embeds):
    first = next(iter(embeds.values()))
    rid = {s: np.load(first / f"{s}_row_ids.npy") for s in SPLITS}
    lbl = {s: np.load(first / f"{s}_labels.npy") for s in SPLITS}
    for d in embeds.values():
        for s in SPLITS:
            assert np.array_equal(np.load(d / f"{s}_row_ids.npy"), rid[s]), f"{d} {s} rows differ"
    return rid, lbl


def heads(embeds, out_file):
    import torch
    DEV = "mps" if torch.backends.mps.is_available() else "cpu"
    _, lbl = load_rows(embeds)
    y, yv, yt = lbl["train"], lbl["val"], lbl["test"]
    log(f"train {len(y):,} ({y.sum():,} fraud), val {yv.sum()} fraud, test {yt.sum()} fraud, device {DEV}")
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {"models": {}}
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
        # out-of-fold MLP score for the training rows, seed-averaged score for val/test
        oof = np.zeros(len(y), dtype=np.float32)
        for k in range(5):
            tr = torch.tensor(np.where(folds != k)[0], device=DEV)
            ho = torch.tensor(np.where(folds == k)[0], device=DEV)
            _, (ph,), _ = fit("mlp", 100 + k, X[tr], y_t[tr], Xv, yv, [X[ho]])
            oof[folds == k] = ph
        m["mlp_oof_train_ap"] = float(average_precision_score(y, oof))
        m["mlp_ensemble_test_ap"] = float(average_precision_score(yt, np.mean(mlp_test, axis=0)))
        np.save(CACHE / f"{name}_train.npy", oof)
        np.save(CACHE / f"{name}_val.npy", np.mean(mlp_val, axis=0))
        np.save(CACHE / f"{name}_test.npy", np.mean(mlp_test, axis=0))
        out["models"][name] = m
        json.dump(out, open(out_file, "w"), indent=2)
        del X, Xv, Xt, E
    log(f"wrote {out_file}")


def stack(embeds, out_file):
    rid, lbl = load_rows(embeds)
    y, yv, yt = lbl["train"], lbl["val"], lbl["test"]
    out = json.load(open(out_file))
    Rtr, Rva, Rte = R.raw_features(rid["train"], rid["val"], rid["test"], len(y))
    raw_preds = [R.fit_predict(R.NB_PARAMS["raw"], s, Rtr, y, Rva, yv, Rte, "A")[1] for s in SEEDS]
    raw_aps = [average_precision_score(yt, p) for p in raw_preds]
    raw_mean = np.mean(raw_preds, axis=0)
    out["raw_A"] = {"ap_mean": float(np.mean(raw_aps)), "ap_std": float(np.std(raw_aps))}
    log(f"raw (XGBoost A): AP {np.mean(raw_aps):.4f}±{np.std(raw_aps):.4f}")
    for name in embeds:
        cols = [np.load(CACHE / f"{name}_{s}.npy") for s in SPLITS]
        Str, Sva, Ste = (np.hstack([r, c[:, None]]) for r, c in zip((Rtr, Rva, Rte), cols))
        preds = [R.fit_predict(R.NB_PARAMS["raw"], s, Str, y, Sva, yv, Ste, "A")[1] for s in SEEDS]
        aps = [average_precision_score(yt, p) for p in preds]
        res = {"ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)), "aps": [float(v) for v in aps],
               "minus_raw": R.paired_boot(yt, np.mean(preds, axis=0), raw_mean)}
        out["models"][name]["raw_plus_mlp_score"] = res
        log(f"  {name} raw + MLP score: AP {res['ap_mean']:.4f}±{res['ap_std']:.4f}  minus raw {res['minus_raw']}")
    json.dump(out, open(out_file, "w"), indent=2)
    log(f"wrote {out_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["heads", "stack"])
    ap.add_argument("--embed", nargs="+", required=True, help="NAME=DIR")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    embeds = {k: Path(p).resolve() for k, p in (s.split("=", 1) for s in a.embed)}
    (heads if a.stage == "heads" else stack)(embeds, a.out)


if __name__ == "__main__":
    main()
