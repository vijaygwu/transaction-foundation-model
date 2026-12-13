"""Fraud evaluation on all val/test frauds, with weighted legitimate samples.

Notebook 05's 100k eval samples keep ~4% of the frauds, which makes feature
comparisons noise (docs/results/history-embeddings.md). Here val/test are every
fraud in the full split plus a 10% sample of legitimate rows weighted 10, so
weighted AP estimates full-split AP. Train is notebook 04's balanced 1M sample.

  eval_full.py sample
  eval_full.py embed-single --name run1 --model DIR [--old-vocab]
  eval_full.py embed-hist   --name run1 --model DIR [--old-vocab] [--k 20]
  eval_full.py evaluate --cells raw raw_hist ... --out FILE.json [--seeds 5]

Cell names: raw, raw_hist, and for each embedding set E (single_<name>,
hist_<name>): E, raw+E, raw_hist+E.  See docs/plans/full-split-evaluation.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_history_embeddings import (CACHE, LIKE, MONTH_HI, MONTH_LO, ROOT,  # noqa: E402
                                        TEMPORAL_DIR, windows)

OUT = ROOT / "data" / "full_eval"
LEGIT_FRAC = 0.10
FEATURE_COLS = ['User', 'Card', 'Year', 'Month', 'Day', 'Hour', 'Amount', 'Use Chip',
                'Merchant Name', 'Merchant City', 'Merchant State', 'Zip', 'MCC']
XGB = dict(n_estimators=2000, learning_rate=0.05, max_depth=6, min_child_weight=1.0,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)


def log(m):
    print(m, flush=True)


def is_fraud(col):
    return ((col == "Yes") | (col == "1")).astype(int).to_numpy()


# ----------------------------------------------------------------------------
def sample():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(CACHE / "meta.json"))
    pos_of = np.load(CACHE / "pos_of.npy")
    rng = np.random.default_rng(0)
    for s in ("val", "test"):
        y = is_fraud(pd.read_parquet(TEMPORAL_DIR / f"{s}.parquet", columns=["Is Fraud?"])["Is Fraud?"])
        fraud = np.flatnonzero(y == 1)
        legit = np.flatnonzero(y == 0)
        keep = rng.random(len(legit)) < LEGIT_FRAC
        idx = np.sort(np.concatenate([fraud, legit[keep]]))
        w = np.where(y[idx] == 1, 1.0, 1.0 / LEGIT_FRAC)
        np.save(OUT / f"{s}_idx.npy", idx)
        np.save(OUT / f"{s}_labels.npy", y[idx])
        np.save(OUT / f"{s}_weights.npy", w)
        np.save(OUT / f"{s}_pos.npy", pos_of[meta["split_offset"][s] + idx])
        log(f"{s}: {len(idx):,} rows, {y[idx].sum():,} frauds (all), legit weight {1/LEGIT_FRAC:g}")


def load_ids(old_vocab):
    ids = np.load(CACHE / "ids.npy")
    if old_vocab:
        m = (ids >= MONTH_LO) & (ids <= MONTH_HI)
        ids[m] += 1
    return ids


def model(model_dir):
    from src.tokenizer import FinancialTabularTokenizer
    from src.decoder_inference import HuggingFaceDecoderInference
    tok = FinancialTabularTokenizer(merchant_hash_size=2000, category_hierarchy=True, temporal_encoding=True)
    return HuggingFaceDecoderInference(model_path=model_dir, tokenizer=tok, pooling="last_token"), tok


def embed_single(name, model_dir, old_vocab):
    """Notebook 04 format: <bos> 12 fields <eos>, padded to 16."""
    ids = load_ids(old_vocab)
    inf, tok = model(model_dir)
    for s in ("val", "test"):
        t0 = time.time()
        pos = np.load(OUT / f"{s}_pos.npy")
        w = np.full((len(pos), 16), tok.pad_token_id, dtype=np.int64)
        w[:, 0] = tok.vocab["<bos>"]
        w[:, 1:13] = ids[pos]
        w[:, 13] = tok.vocab["<eos>"]
        emb = inf.extract_embeddings_batched(w, batch_size=1024, show_progress=False)
        np.save(OUT / f"emb_single_{name}_{s}.npy", emb)
        log(f"  single {name} {s}: {emb.shape} in {time.time()-t0:.0f}s")


def embed_hist(name, model_dir, old_vocab, k):
    meta = json.load(open(CACHE / "meta.json"))
    ids = load_ids(old_vocab)
    gs = np.load(CACHE / "group_start.npy")
    inf, _ = model(model_dir)
    for s in ("val", "test"):
        t0 = time.time()
        pos = np.load(OUT / f"{s}_pos.npy")
        parts = []
        for i in range(0, len(pos), 8192):
            parts.append(inf.extract_embeddings_batched(
                windows(pos[i:i + 8192], ids, gs, k, meta["sep"], meta["bos"], meta["pad"]),
                batch_size=128, show_progress=False))
            if (i // 8192) % 10 == 0:
                log(f"  hist {name} {s}: {i + len(parts[-1]):,}/{len(pos):,}")
        emb = np.concatenate(parts)
        np.save(OUT / f"emb_hist_{name}_{s}.npy", emb)
        log(f"  hist {name} {s}: {emb.shape} in {time.time()-t0:.0f}s")


# ----------------------------------------------------------------------------
def raw_matrices():
    from sklearn.compose import make_column_transformer, make_column_selector
    from sklearn.preprocessing import OrdinalEncoder

    def prep(df):
        df = df.copy()
        df['Hour'] = df['Time'].str.split(':', n=1, expand=True)[0].astype(int)
        df['Amount'] = df['Amount'].str.replace('$', '', regex=False).str.replace(',', '').astype(float)
        return df[FEATURE_COLS]

    tr = pd.read_parquet(TEMPORAL_DIR / "train.parquet")
    lab = is_fraud(tr["Is Fraud?"])
    fi, ni = np.where(lab == 1)[0].tolist(), np.where(lab == 0)[0].tolist()
    np.random.seed(42)
    nf = min(len(fi), 100_000)
    smp = np.concatenate([np.random.choice(fi, nf, replace=False), np.random.choice(ni, 1_000_000 - nf, replace=False)])
    np.random.shuffle(smp)
    rid = np.load(LIKE / "train_row_ids.npy")
    Xtr = prep(tr.iloc[smp[rid]])
    ytr = lab[smp[rid]]
    assert np.array_equal(ytr, np.load(LIKE / "train_labels.npy"))
    del tr
    X = {"train": Xtr}
    for s in ("val", "test"):
        X[s] = prep(pd.read_parquet(TEMPORAL_DIR / f"{s}.parquet").iloc[np.load(OUT / f"{s}_idx.npy")])
    pre = make_column_transformer(
        (OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
         make_column_selector(dtype_include=['object', 'category'])), remainder='passthrough')
    out = {"train": pre.fit_transform(X["train"])}
    for s in ("val", "test"):
        out[s] = pre.transform(X[s])
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    return out, ytr, names


def wap(y, p, w):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p, sample_weight=w))


def fit(X, y, Xv, yv, wv, Xt, seed):
    import xgboost as xgb
    clf = xgb.XGBClassifier(**XGB, random_state=seed, tree_method="hist", device="cpu", n_jobs=-1,
                            early_stopping_rounds=100, eval_metric="aucpr")
    clf.fit(X, y, eval_set=[(Xv, yv)], sample_weight_eval_set=[wv], verbose=False)
    return clf.predict_proba(Xt)[:, 1], int(clf.best_iteration)


def paired_boot(y, w, pa, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(wap(y[i], pa[i], w[i]) - wap(y[i], pb[i], w[i]))
    d = np.array(d)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}


def evaluate(cells, out_file, seeds):
    from sklearn.decomposition import PCA
    from sklearn.metrics import roc_auc_score

    R, y, _ = raw_matrices()
    yv, yt = np.load(OUT / "val_labels.npy"), np.load(OUT / "test_labels.npy")
    wv, wt = np.load(OUT / "val_weights.npy"), np.load(OUT / "test_weights.npy")
    hall = np.load(CACHE / "hist_all.npy")
    H = {"train": hall[np.load(CACHE / "train_pos.npy")],
         "val": hall[np.load(OUT / "val_pos.npy")], "test": hall[np.load(OUT / "test_pos.npy")]}
    del hall
    log(f"train {len(y):,} ({y.sum():,} fraud) | val {len(yv):,} ({yv.sum():,}) | test {len(yt):,} ({yt.sum():,})")

    emb_cache = {}

    def emb(e):  # e = single_run1 / hist_run2 ...
        if e not in emb_cache:
            kind, name = e.split("_", 1)
            src = ROOT / "data" / ("embeddings_" + name if kind == "single" else "embeddings_hist_" + name)
            tr = np.load(src / "train_embeddings.npy")
            assert np.array_equal(np.load(src / "train_row_ids.npy"), np.load(LIKE / "train_row_ids.npy"))
            pca = PCA(n_components=64, random_state=42).fit(tr)
            emb_cache.clear()
            emb_cache[e] = {"train": pca.transform(tr),
                            "val": pca.transform(np.load(OUT / f"emb_{e}_val.npy")),
                            "test": pca.transform(np.load(OUT / f"emb_{e}_test.npy"))}
        return emb_cache[e]

    def features(cell):
        parts = cell.split("+")
        mats = {s: [] for s in ("train", "val", "test")}
        for p in parts:
            for s in mats:
                if p == "raw":
                    mats[s].append(R[s])
                elif p == "raw_hist":
                    mats[s] += [R[s], H[s]]
                else:
                    mats[s].append(emb(p)[s])
        return {s: np.hstack(v).astype(np.float32) for s, v in mats.items()}

    res = json.load(open(out_file)) if out_file.exists() else {"cells": {}, "preds": {}}
    preds = {}
    for cell in cells:
        if cell in res["cells"]:
            preds[cell] = np.load(OUT / f"pred_{cell}.npy")
            log(f"{cell}: cached")
            continue
        t0 = time.time()
        F = features(cell)
        ps, aps, aucs, its = [], [], [], []
        for sd in range(seeds):
            p, it = fit(F["train"], y, F["val"], yv, wv, F["test"], sd)
            ps.append(p); its.append(it)
            aps.append(wap(yt, p, wt)); aucs.append(float(roc_auc_score(yt, p, sample_weight=wt)))
        preds[cell] = np.mean(ps, axis=0)
        np.save(OUT / f"pred_{cell}.npy", preds[cell])
        res["cells"][cell] = {"ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)), "aps": aps,
                              "auc_mean": float(np.mean(aucs)), "iters": its,
                              "ensemble_ap": wap(yt, preds[cell], wt), "n_features": int(F["train"].shape[1])}
        c = res["cells"][cell]
        log(f"{cell:28s} AP {c['ap_mean']:.4f} ± {c['ap_std']:.4f}  ens {c['ensemble_ap']:.4f}  "
            f"AUC {c['auc_mean']:.4f}  trees {its}  ({time.time()-t0:.0f}s)")
        json.dump(res, open(out_file, "w"), indent=2)

    # paired comparisons: X+E vs X, for every pair present
    res.setdefault("diffs", {})
    if "raw_hist" in preds and "raw" in preds:
        res["diffs"]["raw_hist - raw"] = paired_boot(yt, wt, preds["raw_hist"], preds["raw"])
        log(f"{'raw_hist - raw':45s} {res['diffs']['raw_hist - raw']}")
    for cell in cells:
        if "+" in cell:
            base = cell.rsplit("+", 1)[0]
            if base in preds:
                key = f"{cell} - {base}"
                res["diffs"][key] = paired_boot(yt, wt, preds[cell], preds[base])
                log(f"{key:45s} {res['diffs'][key]}")
    json.dump(res, open(out_file, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    for c in ("embed-single", "embed-hist"):
        e = sub.add_parser(c)
        e.add_argument("--name", required=True)
        e.add_argument("--model", required=True, type=Path)
        e.add_argument("--old-vocab", action="store_true")
        e.add_argument("--k", type=int, default=20)
    v = sub.add_parser("evaluate")
    v.add_argument("--cells", nargs="+", required=True)
    v.add_argument("--out", required=True, type=Path)
    v.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample()
    elif a.cmd == "embed-single":
        embed_single(a.name, a.model.resolve(), a.old_vocab)
    elif a.cmd == "embed-hist":
        embed_hist(a.name, a.model.resolve(), a.old_vocab, a.k)
    else:
        evaluate(a.cells, a.out, a.seeds)


if __name__ == "__main__":
    main()
