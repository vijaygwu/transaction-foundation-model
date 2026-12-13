"""Test whether decoder embeddings really improve XGBoost fraud detection.

Two subcommands:

  extract  --model DIR --out DIR [--old-vocab]
      Last-token embeddings for the train (balanced 1M), val and test splits,
      sampled exactly as in notebook 04. --old-vocab reproduces the
      pre-fix vocabulary (MONTH_m id shifted up by one, so MONTH_12 == CARD_0),
      which checkpoints trained before the fix expect.

  evaluate --embed NAME=DIR [NAME=DIR ...] --out FILE.json
      For each model: raw / embeddings / combined feature sets, scored on
      test AUC and AP under
        A) notebook 05's hyperparameters, early stopping on AUC (patience 20),
           10 seeds;
        B) a 12-config random search per feature set chosen on val AP, early
           stopping on AP (patience 50), then 10 seeds of the best config.
      Also bootstrap CIs on the seed-averaged predictions and a paired
      bootstrap of combined - raw AP.

See docs/plans/embedding-robustness-eval.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEMPORAL_DIR = ROOT / "data" / "TabFormer" / "temporal_split"
MERCHANT_HASH_SIZE = 2000
BALANCED_TRAIN_SIZE = 1_000_000
SPLIT_FILES = {"train": "train.parquet", "val": "val_eval.parquet", "test": "test_eval.parquet"}


# ----------------------------------------------------------------------------
# extract
# ----------------------------------------------------------------------------
def labels_from(df):
    import pandas as pd
    lbl = df["Is Fraud?"]
    if not pd.api.types.is_numeric_dtype(lbl):
        return ((lbl == "Yes") | (lbl == "1")).astype(int).values
    return lbl.astype(int).values


def extract(model_dir: Path, out_dir: Path, old_vocab: bool, max_length: int = 16, batch_size: int = 1024):
    import pandas as pd
    from src.tokenizer import FinancialTokenizerPipeline, FinancialTabularTokenizer
    from src.decoder_inference import HuggingFaceDecoderInference

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = FinancialTabularTokenizer(
        merchant_hash_size=MERCHANT_HASH_SIZE, category_hierarchy=True, temporal_encoding=True
    )
    inference = HuggingFaceDecoderInference(model_path=model_dir, tokenizer=tokenizer, pooling="last_token")
    print(f"model {model_dir} on {inference.device}, old_vocab={old_vocab}", flush=True)

    for split, fname in SPLIT_FILES.items():
        t0 = time.time()
        df = pd.read_parquet(TEMPORAL_DIR / fname)
        labels = labels_from(df)
        if split == "train":
            fraud_idx = np.where(labels == 1)[0].tolist()
            normal_idx = np.where(labels == 0)[0].tolist()
            np.random.seed(42)
            n_fraud = min(len(fraud_idx), int(BALANCED_TRAIN_SIZE * 0.1))
            n_normal = min(len(normal_idx), BALANCED_TRAIN_SIZE - n_fraud)
            sampled = np.concatenate([
                np.random.choice(fraud_idx, n_fraud, replace=False),
                np.random.choice(normal_idx, n_normal, replace=False),
            ])
            np.random.shuffle(sampled)
            df = df.iloc[sampled].reset_index(drop=True)
            labels = labels[sampled]
        df["__row_id__"] = np.arange(len(df), dtype=np.int64)

        pip = FinancialTokenizerPipeline(merchant_hash_size=MERCHANT_HASH_SIZE)
        df = pip.preprocess(df)
        row_ids = df["__row_id__"].to_numpy(dtype=np.int64)
        labels = labels[row_ids]
        pip.fit(df)
        if old_vocab:
            for tok in [t for t in pip._vocab if t.startswith("MONTH_")]:
                pip._vocab[tok] += 1
            assert pip._vocab["MONTH_12"] == pip._vocab["CARD_0"] == 2179, "old-vocab shift is wrong"
        else:
            assert pip._vocab["MONTH_12"] == 2178 and pip._vocab["CARD_0"] == 2179
        token_df = pip.transform(df)
        ids = pip.encode(token_df, max_length=max_length)
        emb = inference.extract_embeddings_batched(ids, batch_size=batch_size, show_progress=False)
        np.save(out_dir / f"{split}_embeddings.npy", emb)
        np.save(out_dir / f"{split}_labels.npy", labels)
        np.save(out_dir / f"{split}_row_ids.npy", row_ids)
        print(f"  {split}: {emb.shape}, {labels.sum():,} fraud, {time.time()-t0:.0f}s", flush=True)

    json.dump({"model_path": str(model_dir), "old_vocab": old_vocab, "pooling": "last_token",
               "max_length": max_length}, open(out_dir / "metadata.json", "w"), indent=2)


# ----------------------------------------------------------------------------
# evaluate
# ----------------------------------------------------------------------------
FEATURE_COLS = ['User', 'Card', 'Year', 'Month', 'Day', 'Hour', 'Amount', 'Use Chip',
                'Merchant Name', 'Merchant City', 'Merchant State', 'Zip', 'MCC']

NB_PARAMS = {
    "raw": dict(n_estimators=400, max_depth=8, learning_rate=0.0023, colsample_bytree=0.95,
                min_child_weight=12, subsample=0.673, reg_alpha=0.01, reg_lambda=0.001),
    "emb": dict(n_estimators=435, max_depth=12, learning_rate=0.03774, colsample_bytree=0.587,
                min_child_weight=2.61, subsample=0.569, reg_alpha=0.01364, reg_lambda=9.7e-05, gamma=1.7),
    "comb": dict(n_estimators=512, max_depth=12, learning_rate=0.00305, colsample_bytree=0.768,
                 min_child_weight=25.85, subsample=0.65, reg_alpha=0.01, reg_lambda=0.0001, gamma=4.8),
}
SEEDS = list(range(10))


def raw_features(train_row_ids, val_row_ids, test_row_ids, n_train):
    import pandas as pd
    from sklearn.compose import make_column_transformer, make_column_selector
    from sklearn.preprocessing import OrdinalEncoder

    dfs = {s: pd.read_parquet(TEMPORAL_DIR / f) for s, f in SPLIT_FILES.items()}
    for df in dfs.values():
        df['Hour'] = df['Time'].str.split(':', n=1, expand=True)[0].astype(int)
        df['Amount'] = df['Amount'].str.replace('$', '', regex=False).str.replace(',', '').astype(float)
    tr = dfs["train"]
    fraud_mask = (tr["Is Fraud?"] == "Yes") | (tr["Is Fraud?"] == "1")
    fraud_idx, normal_idx = tr.index[fraud_mask].tolist(), tr.index[~fraud_mask].tolist()
    np.random.seed(42)
    nf = min(len(fraud_idx), int(n_train * 0.1))
    nn = min(len(normal_idx), n_train - nf)
    bal = np.concatenate([np.random.choice(fraud_idx, nf, replace=False),
                          np.random.choice(normal_idx, nn, replace=False)])
    np.random.shuffle(bal)
    Xtr = tr.loc[bal, FEATURE_COLS].reset_index(drop=True).iloc[train_row_ids].reset_index(drop=True)
    Xva = dfs["val"].iloc[val_row_ids][FEATURE_COLS].reset_index(drop=True)
    Xte = dfs["test"].iloc[test_row_ids][FEATURE_COLS].reset_index(drop=True)
    pre = make_column_transformer(
        (OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
         make_column_selector(dtype_include=['object', 'category'])), remainder='passthrough')
    return pre.fit_transform(Xtr), pre.transform(Xva), pre.transform(Xte)


def fit_predict(params, seed, X, y, Xv, yv, Xt, mode):
    import xgboost as xgb
    if mode == "A":
        kw = dict(early_stopping_rounds=20, eval_metric="auc")
    else:
        kw = dict(early_stopping_rounds=50, eval_metric="aucpr")
    clf = xgb.XGBClassifier(**params, random_state=seed, tree_method="hist", device="cpu", n_jobs=-1, **kw)
    clf.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    return clf.predict_proba(Xv)[:, 1], clf.predict_proba(Xt)[:, 1], int(clf.best_iteration)


def sample_configs(n, rng):
    out = []
    for _ in range(n):
        out.append(dict(
            n_estimators=2000,
            learning_rate=float(10 ** rng.uniform(-2, -0.7)),   # 0.01 .. 0.2
            max_depth=int(rng.integers(4, 11)),
            min_child_weight=float(10 ** rng.uniform(0, 2)),
            subsample=float(rng.uniform(0.6, 1.0)),
            colsample_bytree=float(rng.uniform(0.5, 1.0)),
            reg_lambda=float(10 ** rng.uniform(-2, 1)),
            gamma=float(rng.uniform(0, 2)),
        ))
    return out


def boot_ci(y, p, n=1000, seed=0):
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):  # stratified: keep the fraud count fixed
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(average_precision_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_boot(y, p_a, p_b, n=1000, seed=0):
    """CI of AP(p_a) - AP(p_b) over shared bootstrap resamples."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx]))
    d = np.array(d)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}


def summarize(test_aucs, test_aps, iters):
    return {"auc_mean": float(np.mean(test_aucs)), "auc_std": float(np.std(test_aucs)),
            "ap_mean": float(np.mean(test_aps)), "ap_std": float(np.std(test_aps)),
            "ap_min": float(np.min(test_aps)), "ap_max": float(np.max(test_aps)),
            "iters_median": float(np.median(iters)), "aps": [float(a) for a in test_aps]}


def run_cell(name, X, y, Xv, yv, Xt, yt, nb_key, rng, log):
    from sklearn.metrics import roc_auc_score, average_precision_score
    res = {}
    # Protocol A: notebook params, 10 seeds, plus notebook's own seed 42
    aucs, aps, its, preds = [], [], [], []
    for s in SEEDS:
        _, pt, it = fit_predict(NB_PARAMS[nb_key], s, X, y, Xv, yv, Xt, "A")
        aucs.append(roc_auc_score(yt, pt)); aps.append(average_precision_score(yt, pt)); its.append(it); preds.append(pt)
    _, pt42, _ = fit_predict(NB_PARAMS[nb_key], 42, X, y, Xv, yv, Xt, "A")
    res["A"] = summarize(aucs, aps, its) | {"seed42_ap": float(average_precision_score(yt, pt42)),
                                            "seed42_auc": float(roc_auc_score(yt, pt42))}
    pA = np.mean(preds, axis=0)
    log(f"  {name} A: AP {res['A']['ap_mean']:.4f}±{res['A']['ap_std']:.4f} "
        f"(seed42 {res['A']['seed42_ap']:.4f}), iters~{res['A']['iters_median']:.0f}")

    # Protocol B: random search on val AP, then 10 seeds
    best, best_cfg = -1, None
    for cfg in sample_configs(12, rng):
        pv, _, it = fit_predict(cfg, 0, X, y, Xv, yv, Xt, "B")
        ap = average_precision_score(yv, pv)
        if ap > best:
            best, best_cfg = ap, cfg
    aucs, aps, its, preds = [], [], [], []
    for s in SEEDS:
        _, pt, it = fit_predict(best_cfg, s, X, y, Xv, yv, Xt, "B")
        aucs.append(roc_auc_score(yt, pt)); aps.append(average_precision_score(yt, pt)); its.append(it); preds.append(pt)
    pB = np.mean(preds, axis=0)
    res["B"] = summarize(aucs, aps, its) | {"config": best_cfg, "val_ap_search": float(best),
                                            "ensemble_ap": float(average_precision_score(yt, pB)),
                                            "ensemble_ci95": boot_ci(yt, pB)}
    log(f"  {name} B: AP {res['B']['ap_mean']:.4f}±{res['B']['ap_std']:.4f}, "
        f"ensemble {res['B']['ensemble_ap']:.4f} CI {res['B']['ensemble_ci95']}, iters~{res['B']['iters_median']:.0f}")
    return res, pA, pB


def evaluate(embeds: dict, out_file: Path):
    from sklearn.decomposition import PCA

    out = {"models": {}}
    log = lambda m: print(m, flush=True)
    first = next(iter(embeds.values()))
    rid = {s: np.load(first / f"{s}_row_ids.npy") for s in SPLIT_FILES}
    lbl = {s: np.load(first / f"{s}_labels.npy") for s in SPLIT_FILES}
    for d in embeds.values():  # every model must use identical rows
        for s in SPLIT_FILES:
            assert np.array_equal(np.load(d / f"{s}_row_ids.npy"), rid[s]), f"{d} {s} row ids differ"
            assert np.array_equal(np.load(d / f"{s}_labels.npy"), lbl[s]), f"{d} {s} labels differ"
    y, yv, yt = lbl["train"], lbl["val"], lbl["test"]
    log(f"train {len(y):,} ({y.sum():,} fraud), val {yv.sum()} fraud, test {yt.sum()} fraud")

    Rtr, Rva, Rte = raw_features(rid["train"], rid["val"], rid["test"], len(y))
    rng = np.random.default_rng(1234)
    log("== raw features")
    raw_res, raw_pA, raw_pB = run_cell("raw", Rtr, y, Rva, yv, Rte, yt, "raw", np.random.default_rng(1234), log)
    out["raw"] = raw_res

    for name, d in embeds.items():
        log(f"== {name} ({d})")
        E = {s: np.load(d / f"{s}_embeddings.npy") for s in SPLIT_FILES}
        pca = PCA(n_components=64, random_state=42)
        Etr = pca.fit_transform(E["train"]); Eva = pca.transform(E["val"]); Ete = pca.transform(E["test"])
        del E
        m = {}
        m["emb"], _, _ = run_cell("emb", Etr, y, Eva, yv, Ete, yt, "emb", np.random.default_rng(1234), log)
        Ctr, Cva, Cte = np.hstack([Rtr, Etr]), np.hstack([Rva, Eva]), np.hstack([Rte, Ete])
        m["comb"], cA, cB = run_cell("comb", Ctr, y, Cva, yv, Cte, yt, "comb", np.random.default_rng(1234), log)
        m["comb_minus_raw_A"] = paired_boot(yt, cA, raw_pA)
        m["comb_minus_raw_B"] = paired_boot(yt, cB, raw_pB)
        log(f"  comb-raw AP, A: {m['comb_minus_raw_A']}")
        log(f"  comb-raw AP, B: {m['comb_minus_raw_B']}")
        out["models"][name] = m
        json.dump(out, open(out_file, "w"), indent=2)
    json.dump(out, open(out_file, "w"), indent=2)
    log(f"wrote {out_file}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--old-vocab", action="store_true")
    v = sub.add_parser("evaluate")
    v.add_argument("--embed", nargs="+", required=True, help="NAME=DIR")
    v.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.model.resolve(), a.out.resolve(), a.old_vocab)
    else:
        evaluate({k: Path(p).resolve() for k, p in (s.split("=", 1) for s in a.embed)}, a.out)


if __name__ == "__main__":
    main()
