"""Embed each evaluation transaction together with its card's recent history.

Notebook 04 embeds a transaction alone. Here each evaluation row is fed as
    <bos> t_{-K} <sep> ... <sep> t_{-1} <sep> t_now <sep>
using the card's previous K transactions (the pretraining format), and the
embedding is the last-layer hidden state at the final <sep>. Rows and order
match an existing notebook-04 embedding dir (--like), so
scripts/eval_embedding_robustness.py-style evaluation can align raw features.

Also writes hand-made history features over the same window, as a fair
baseline (history can help without any model).

Usage:
  extract_history_embeddings.py timeline              # tokenize + index, once
  extract_history_embeddings.py embed --model DIR --out DIR [--old-vocab] [--k 20]

See docs/plans/history-context-embeddings.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEMPORAL_DIR = ROOT / "data" / "TabFormer" / "temporal_split"
CACHE = ROOT / "data" / "history_cache"
LIKE = ROOT / "data" / "embeddings_run1"          # rows/order to reproduce
SPLITS = ["train", "val", "test"]
EVAL_FILES = {"val": "val_eval.parquet", "test": "test_eval.parquet"}
MONTH_LO, MONTH_HI = 2167, 2178                     # fixed-vocab MONTH_1..MONTH_12
KEY = ["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
       "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC", "Errors?", "Is Fraud?"]


def log(m):
    print(m, flush=True)


# ----------------------------------------------------------------------------
# timeline: token ids for every transaction, card grouping, eval-row mapping
# ----------------------------------------------------------------------------
def build_timeline(k_hist: int = 20):
    from src.tokenizer import FinancialTokenizerPipeline

    CACHE.mkdir(parents=True, exist_ok=True)
    ids_parts, frames = [], []
    offset = 0
    split_offset = {}
    for split in SPLITS:
        t0 = time.time()
        df = pd.read_parquet(TEMPORAL_DIR / f"{split}.parquet")
        raw = df[["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Merchant Name",
                  "Zip", "Use Chip"]].copy()
        pip = FinancialTokenizerPipeline(merchant_hash_size=2000)
        work = df.copy()
        work["__rid"] = np.arange(len(df), dtype=np.int64)
        proc = pip.preprocess(work)          # sorts by (user, card, time), not stably
        pip.fit(proc)
        assert pip._vocab["MONTH_12"] == MONTH_HI and pip._vocab["CARD_0"] == MONTH_HI + 1
        tok = pip.transform(proc)
        assert tok.shape[1] == 12
        enc = pip.encode(tok, max_length=14)[:, 1:13].astype(np.int16)  # drop <bos>/<eos>
        ids = np.empty_like(enc)
        ids[proc["__rid"].to_numpy()] = enc  # back to the split's original row order
        del enc, work
        sep, bos, pad = (pip.special_token_ids[t] for t in ("<sep>", "<bos>", "<pad>"))
        split_offset[split] = offset
        offset += len(df)
        ids_parts.append(ids)
        frames.append(raw)
        log(f"  tokenized {split}: {len(df):,} rows in {time.time()-t0:.0f}s")
        del df, proc, tok

    ids = np.concatenate(ids_parts)
    meta = pd.concat(frames, ignore_index=True)
    del ids_parts, frames
    # Global order: by card, then time. Splits are consecutive in time and each is
    # sorted by (User, Card, time), so a stable sort on (User, Card) keeps time order.
    order = np.lexsort((np.arange(len(meta)), meta["Card"].to_numpy(), meta["User"].to_numpy()))
    meta = meta.iloc[order].reset_index(drop=True)
    ids = ids[order]
    pos_of = np.empty(len(order), dtype=np.int64)          # original concat index -> timeline position
    pos_of[order] = np.arange(len(order))
    card = meta["User"].to_numpy(np.int64) * 16 + meta["Card"].to_numpy(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(card)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, len(card)]))
    ts = pd.to_datetime(dict(year=meta.Year, month=meta.Month, day=meta.Day)) + \
        pd.to_timedelta(meta.Time.fillna("00:00") + ":00")
    assert (np.diff(ts.values.astype("datetime64[s]").astype(np.int64))[np.diff(card) == 0] >= 0).all(), \
        "timeline not time-ordered within cards"

    # --- history features over the previous k_hist txns of the card -------------
    t = ts.values.astype("datetime64[s]").astype(np.int64).astype(np.float64)
    amt = meta["Amount"].str.replace("$", "", regex=False).str.replace(",", "").astype(float).to_numpy()
    merch = meta["Merchant Name"].astype(str).to_numpy()
    zipc = meta["Zip"].fillna(-1).to_numpy()
    chip = meta["Use Chip"].astype(str).to_numpy()
    n = len(meta)
    rank = np.arange(n) - group_start
    has_prev = rank > 0
    prev = np.maximum(np.arange(n) - 1, 0)
    dt_prev = np.where(has_prev, np.log1p(np.maximum(t - t[prev], 0)), np.nan)
    zip_chg = np.where(has_prev, (zipc != zipc[prev]).astype(float), np.nan)
    chip_chg = np.where(has_prev, (chip != chip[prev]).astype(float), np.nan)
    g = pd.Series(card)
    amt_mean = pd.Series(amt).groupby(g).transform(
        lambda s: s.shift(1).rolling(k_hist, min_periods=1).mean()).to_numpy()
    amt_ratio = amt / np.where(amt_mean == 0, np.nan, amt_mean)
    # merchant seen in previous k_hist txns, txns in previous 24h (within the window)
    seen = np.zeros(n, dtype=float)
    cnt24 = np.zeros(n, dtype=float)
    for lag in range(1, k_hist + 1):
        j = np.arange(n) - lag
        ok = rank >= lag
        jj = np.where(ok, j, 0)
        seen = np.maximum(seen, (ok & (merch[jj] == merch)).astype(float))
        cnt24 += (ok & (t - t[jj] <= 86400)).astype(float)
    hist = np.stack([dt_prev, amt_ratio, seen, cnt24, zip_chg, chip_chg,
                     np.log1p(rank).astype(float)], axis=1).astype(np.float32)
    hist_names = ["log_dt_prev", "amt_ratio_k", "merch_seen_k", "n_prev_24h", "zip_changed",
                  "chip_changed", "log_card_rank"]

    # --- map evaluation rows (order of LIKE dir) to timeline positions --------
    rid = {s: np.load(LIKE / f"{s}_row_ids.npy") for s in SPLITS}
    # train: notebook 04's balanced sample of train.parquet
    tr = pd.read_parquet(TEMPORAL_DIR / "train.parquet", columns=["Is Fraud?"])
    lab = ((tr["Is Fraud?"] == "Yes") | (tr["Is Fraud?"] == "1")).astype(int).values
    fraud_idx, normal_idx = np.where(lab == 1)[0].tolist(), np.where(lab == 0)[0].tolist()
    np.random.seed(42)
    nf = min(len(fraud_idx), int(1_000_000 * 0.1)); nn = min(len(normal_idx), 1_000_000 - nf)
    sampled = np.concatenate([np.random.choice(fraud_idx, nf, replace=False),
                              np.random.choice(normal_idx, nn, replace=False)])
    np.random.shuffle(sampled)
    eval_pos = {"train": pos_of[split_offset["train"] + sampled[rid["train"]]]}
    assert np.array_equal(lab[sampled[rid["train"]]], np.load(LIKE / "train_labels.npy")), "train label mismatch"
    for s, f in EVAL_FILES.items():
        full = pd.read_parquet(TEMPORAL_DIR / f"{s}.parquet")
        full["__i"] = np.arange(len(full))
        ev = pd.read_parquet(TEMPORAL_DIR / f).iloc[rid[s]].reset_index(drop=True)
        ev["__j"] = np.arange(len(ev))
        m = ev.merge(full.drop_duplicates(KEY), on=KEY, how="left")
        assert len(m) == len(ev) and m["__i"].notna().all(), f"{s}: eval rows not found in full split"
        m = m.sort_values("__j")
        eval_pos[s] = pos_of[split_offset[s] + m["__i"].to_numpy(np.int64)]
        n_dup = len(full) - len(full.drop_duplicates(KEY))
        log(f"  {s}: matched {len(ev):,} eval rows ({n_dup} duplicate rows in full split)")

    np.save(CACHE / "ids.npy", ids)
    np.save(CACHE / "group_start.npy", group_start)
    np.save(CACHE / "hist_all.npy", hist)        # every timeline position
    np.save(CACHE / "pos_of.npy", pos_of)        # concat(train, val, test) index -> position
    for s in SPLITS:
        np.save(CACHE / f"{s}_pos.npy", eval_pos[s])
        np.save(CACHE / f"{s}_hist.npy", hist[eval_pos[s]])
    json.dump({"sep": int(sep), "bos": int(bos), "pad": int(pad), "hist_names": hist_names,
               "k_hist_features": k_hist, "n": int(n), "split_offset": split_offset}, open(CACHE / "meta.json", "w"), indent=2)
    log(f"timeline: {n:,} txns, {len(starts):,} cards -> {CACHE}")


# ----------------------------------------------------------------------------
# embed
# ----------------------------------------------------------------------------
def windows(pos, ids, group_start, k, sep, bos, pad):
    """Token windows <bos> t.. <sep> t_now <sep> for positions pos, right-padded."""
    L = 1 + 13 * (k + 1)
    out = np.full((len(pos), L), pad, dtype=np.int64)
    out[:, 0] = bos
    start = np.maximum(group_start[pos], pos - k)
    n_ctx = pos - start + 1                                   # txns in window, 1..k+1
    for slot in range(k + 1):                                 # slot 0 = oldest possible
        j = pos - k + slot
        ok = j >= start
        cols = 1 + 13 * (slot - (k + 1 - n_ctx))              # left-align real txns
        rows = np.flatnonzero(ok)
        c = cols[rows]
        tok = ids[j[rows]].astype(np.int64)
        for f in range(12):
            out[rows, c + f] = tok[:, f]
        out[rows, c + 12] = sep
    return out


def embed(model_dir: Path, out_dir: Path, old_vocab: bool, k: int, batch_size: int):
    import torch
    from src.tokenizer import FinancialTabularTokenizer
    from src.decoder_inference import HuggingFaceDecoderInference

    meta = json.load(open(CACHE / "meta.json"))
    ids = np.load(CACHE / "ids.npy")
    if old_vocab:
        ids = ids.copy()
        m = (ids >= MONTH_LO) & (ids <= MONTH_HI)
        ids[m] += 1                                           # MONTH_12 -> 2179 == CARD_0
    group_start = np.load(CACHE / "group_start.npy")
    tok = FinancialTabularTokenizer(merchant_hash_size=2000, category_hierarchy=True, temporal_encoding=True)
    assert tok.pad_token_id == meta["pad"]
    inf = HuggingFaceDecoderInference(model_path=model_dir, tokenizer=tok, pooling="last_token")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"model {model_dir} on {inf.device}, old_vocab={old_vocab}, K={k}")
    for s in SPLITS:
        t0 = time.time()
        pos = np.load(CACHE / f"{s}_pos.npy")
        embs = []
        step = batch_size * 64
        for i in range(0, len(pos), step):
            w = windows(pos[i:i + step], ids, group_start, k, meta["sep"], meta["bos"], meta["pad"])
            embs.append(inf.extract_embeddings_batched(w, batch_size=batch_size, show_progress=False))
            if i // step % 10 == 0:
                done = i + len(w)
                log(f"  {s}: {done:,}/{len(pos):,} ({done/(time.time()-t0):,.0f} rows/s)")
        emb = np.concatenate(embs)
        np.save(out_dir / f"{s}_embeddings.npy", emb)
        for f in ("labels", "row_ids"):
            np.save(out_dir / f"{s}_{f}.npy", np.load(LIKE / f"{s}_{f}.npy"))
        log(f"  {s}: {emb.shape} in {time.time()-t0:.0f}s")
    json.dump({"model_path": str(model_dir), "old_vocab": old_vocab, "k_context": k,
               "pooling": "last <sep> of <bos> t_-K <sep> ... t_now <sep>"},
              open(out_dir / "metadata.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("timeline")
    e = sub.add_parser("embed")
    e.add_argument("--model", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--old-vocab", action="store_true")
    e.add_argument("--k", type=int, default=20)
    e.add_argument("--batch-size", type=int, default=128)
    a = ap.parse_args()
    if a.cmd == "timeline":
        build_timeline()
    else:
        embed(a.model.resolve(), a.out.resolve(), a.old_vocab, a.k, a.batch_size)


if __name__ == "__main__":
    main()
