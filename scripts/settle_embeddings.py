"""Settle whether pretrained embeddings beat raw features. See docs/plans/settle-embedding-result.md.

Rows are those of scripts/eval_full.py: notebook 04's balanced 1M training rows,
and for val/test every fraud plus 10% of legitimate rows weighted 10.

  settle_embeddings.py random-init --out DIR [--seed 0]  # untrained decoder, same architecture
  settle_embeddings.py embed --name N --model DIR [--old-vocab]
  settle_embeddings.py heads --names N [N ...] [--tokens] [--seeds 10] --out FILE.json
  settle_embeddings.py compare --out FILE.json           # bootstrap against raw XGBoost and tokens-from-scratch
  settle_embeddings.py pairs --out FILE.json A-B [A-B ...]  # paired bootstrap between two MLP heads
  settle_embeddings.py combine --name N --from A B [...] --how cat|avg --out FILE.json
      cat: join the runs' embeddings (each standardised) into one input; then run `heads --names N`
      avg: average the runs' MLP-head test scores (no new head)

`heads` uses PyTorch only and `compare` uses neither PyTorch models nor XGBoost,
so the two never load in one process (they crash together on macOS).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_full as F

EMB = F.ROOT / "data" / "embeddings_full"
SPLITS = ("train", "val", "test")
log = F.log


def positions(split):
    return np.load(F.CACHE / "train_pos.npy") if split == "train" else np.load(F.OUT / f"{split}_pos.npy")


def random_init(out, seed=0):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(seed)
    cfg = AutoConfig.from_pretrained(F.ROOT / "models" / "decoder-mac-3k-fixed")
    AutoModelForCausalLM.from_config(cfg).save_pretrained(out)
    log(f"wrote untrained model (seed {seed}) to {out}")


def embed(name, model_dir, old_vocab):
    EMB.mkdir(parents=True, exist_ok=True)
    ids = F.load_ids(old_vocab)
    inf, tok = F.model(model_dir)
    for s in SPLITS:
        t0 = time.time()
        pos = positions(s)
        w = np.full((len(pos), 16), tok.pad_token_id, dtype=np.int64)
        w[:, 0] = tok.vocab["<bos>"]
        w[:, 1:13] = ids[pos]
        w[:, 13] = tok.vocab["<eos>"]
        emb = inf.extract_embeddings_batched(w, batch_size=1024, show_progress=False)
        np.save(EMB / f"{name}_{s}.npy", emb.astype(np.float16))
        log(f"  {name} {s}: {emb.shape} in {time.time()-t0:.0f}s")


# ----------------------------------------------------------------------------
def make(kind, d=512):
    import torch
    nn = torch.nn
    body = lambda d: nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    if kind == "linear":
        return nn.Linear(d, 1)
    if kind == "mlp":
        return body(d)
    # tokens from scratch: a learned 32-number vector per token, then the same MLP
    return nn.Sequential(nn.Embedding(6251, 32), nn.Flatten(), body(12 * 32))


def score(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(X[i:i + 65536]).squeeze(1)) for i in range(0, len(X), 65536)]).cpu().numpy()


def fit(kind, seed, X, y, Xv, yv, wv, Xt, epochs=30, patience=5):
    """Train one model; return test scores at the epoch with the best weighted validation AP."""
    import torch
    torch.manual_seed(seed)
    model = make(kind, X.shape[1] if kind != "tok" else 512).to(X.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_pt, bad, best_ep = -1.0, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=X.device)
        for i in range(0, len(X), 4096):
            idx = perm[i:i + 4096]
            opt.zero_grad()
            loss_fn(model(X[idx]).squeeze(1), y[idx]).backward()
            opt.step()
        ap = F.wap(yv, score(model, Xv), wv)
        if ap > best:
            best, bad, best_ep, best_pt = ap, 0, ep + 1, score(model, Xt)
        else:
            bad += 1
            if bad >= patience:
                break
    return best_pt, best_ep


def heads(names, tokens, seeds, out_file, save_preds=True):
    import torch
    from sklearn.metrics import roc_auc_score
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    y = np.load(F.LIKE / "train_labels.npy")
    yv, yt = np.load(F.OUT / "val_labels.npy"), np.load(F.OUT / "test_labels.npy")
    wv, wt = np.load(F.OUT / "val_weights.npy"), np.load(F.OUT / "test_weights.npy")
    y_t = torch.tensor(y, dtype=torch.float32, device=dev)
    log(f"train {len(y):,} ({y.sum():,} fraud) | val {yv.sum():,} frauds | test {yt.sum():,} frauds | {dev}")
    res = json.load(open(out_file)) if out_file.exists() else {"heads": {}}

    def run(key, kind, X, Xv, Xt):
        if key in res["heads"]:
            log(f"  {key}: cached")
            return
        ps, aps, aucs, eps = [], [], [], []
        for s in range(seeds):
            pt, ep = fit(kind, s, X, y_t, Xv, yv, wv, Xt)
            ps.append(pt); eps.append(ep)
            aps.append(F.wap(yt, pt, wt)); aucs.append(float(roc_auc_score(yt, pt, sample_weight=wt)))
        ens = np.mean(ps, axis=0)
        if save_preds:  # compare reads these; a sweep with fewer seeds must not overwrite them
            np.save(EMB / f"pred_{key}.npy", ens)
        res["heads"][key] = {"ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps)), "aps": aps,
                             "auc_mean": float(np.mean(aucs)), "ensemble_ap": F.wap(yt, ens, wt), "epochs": eps}
        r = res["heads"][key]
        log(f"  {key:28s} AP {r['ap_mean']:.4f} ± {r['ap_std']:.4f}  ens {r['ensemble_ap']:.4f}  "
            f"AUC {r['auc_mean']:.4f}  epochs~{np.median(eps):.0f}")
        json.dump(res, open(out_file, "w"), indent=2)

    if tokens:
        ids = F.load_ids(False)
        T = [torch.tensor(ids[positions(s)].astype(np.int64), device=dev) for s in SPLITS]
        run("tokens_scratch", "tok", *T)
        del T, ids
    for name in names:
        kinds = [k for k in ("linear", "mlp") if f"{name}_{k}" not in res["heads"]]
        if not kinds:
            log(f"  {name}: cached")
            continue
        E = [np.load(EMB / f"{name}_{s}.npy").astype(np.float32) for s in SPLITS]
        mu, sd = E[0].mean(0), E[0].std(0) + 1e-6
        X, Xv, Xt = (torch.tensor((e - mu) / sd, device=dev) for e in E)
        del E
        for kind in kinds:
            run(f"{name}_{kind}", kind, X, Xv, Xt)
        del X, Xv, Xt


def compare(out_file):
    res = json.load(open(out_file))
    yt, wt = np.load(F.OUT / "test_labels.npy"), np.load(F.OUT / "test_weights.npy")
    raw = np.load(F.OUT / "pred_raw.npy")
    res["raw_xgboost_ensemble_ap"] = F.wap(yt, raw, wt)
    log(f"raw XGBoost (5-seed average) AP {res['raw_xgboost_ensemble_ap']:.4f}")
    res["diffs"] = {}
    tok = np.load(EMB / "pred_tokens_scratch.npy") if (EMB / "pred_tokens_scratch.npy").exists() else None
    for key in res["heads"]:
        p = np.load(EMB / f"pred_{key}.npy")
        d = {"minus_raw": F.paired_boot(yt, wt, p, raw)}
        if tok is not None and key != "tokens_scratch":
            d["minus_tokens_scratch"] = F.paired_boot(yt, wt, p, tok)
        res["diffs"][key] = d
        fmt = lambda v: f"{v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
        log(f"  {key:28s} " + "  ".join(f"{k}: {fmt(v)}" for k, v in d.items()))
    json.dump(res, open(out_file, "w"), indent=2)


def pairs(out_file, specs):
    """Paired bootstrap of MLP-head test AP between two models, e.g. run1_seed1-random."""
    res = json.load(open(out_file))
    yt, wt = np.load(F.OUT / "test_labels.npy"), np.load(F.OUT / "test_weights.npy")
    res.setdefault("mlp_pairs", {})
    for spec in specs:
        a, b = spec.split("-")
        d = F.paired_boot(yt, wt, np.load(EMB / f"pred_{a}_mlp.npy"), np.load(EMB / f"pred_{b}_mlp.npy"))
        res["mlp_pairs"][f"{a}_minus_{b}"] = d
        log(f"  {a} minus {b}: {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]  p(<=0) {d['p_le_0']:.3f}")
    json.dump(res, open(out_file, "w"), indent=2)


def combine(name, sources, how, out_file):
    if how == "cat":
        for s in SPLITS:
            if s == "train":
                stats = []
            parts = []
            for i, src in enumerate(sources):
                e = np.load(EMB / f"{src}_{s}.npy").astype(np.float32)
                if s == "train":
                    stats.append((e.mean(0), e.std(0) + 1e-6))
                mu, sd = stats[i]
                parts.append((e - mu) / sd)
            np.save(EMB / f"{name}_{s}.npy", np.concatenate(parts, axis=1).astype(np.float16))
            log(f"  {name} {s}: {len(sources)} x 512 -> {sum(p.shape[1] for p in parts)}")
        return
    yt, wt = np.load(F.OUT / "test_labels.npy"), np.load(F.OUT / "test_weights.npy")
    p = np.mean([np.load(EMB / f"pred_{src}_mlp.npy") for src in sources], axis=0)
    np.save(EMB / f"pred_{name}_mlp.npy", p)
    res = json.load(open(out_file))
    ap = F.wap(yt, p, wt)
    res["heads"][f"{name}_mlp"] = {"ensemble_ap": ap, "averaged_from": sources}
    json.dump(res, open(out_file, "w"), indent=2)
    log(f"  {name}_mlp (average of {', '.join(sources)}): ensemble AP {ap:.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("random-init"); r.add_argument("--out", required=True, type=Path)
    r.add_argument("--seed", type=int, default=0, help="initialisation seed (0 made the committed baseline)")
    e = sub.add_parser("embed")
    e.add_argument("--name", required=True); e.add_argument("--model", required=True, type=Path)
    e.add_argument("--old-vocab", action="store_true")
    h = sub.add_parser("heads")
    h.add_argument("--names", nargs="*", default=[]); h.add_argument("--tokens", action="store_true")
    h.add_argument("--seeds", type=int, default=10); h.add_argument("--out", required=True, type=Path)
    h.add_argument("--no-preds", action="store_true", help="don't write pred_*.npy (use for sweeps)")
    c = sub.add_parser("compare"); c.add_argument("--out", required=True, type=Path)
    m = sub.add_parser("combine"); m.add_argument("--name", required=True)
    m.add_argument("--from", dest="sources", nargs="+", required=True)
    m.add_argument("--how", choices=["cat", "avg"], required=True); m.add_argument("--out", required=True, type=Path)
    q = sub.add_parser("pairs"); q.add_argument("--out", required=True, type=Path); q.add_argument("specs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "random-init":
        random_init(a.out, a.seed)
    elif a.cmd == "embed":
        embed(a.name, a.model.resolve(), a.old_vocab)
    elif a.cmd == "heads":
        heads(a.names, a.tokens, a.seeds, a.out, not a.no_preds)
    elif a.cmd == "combine":
        combine(a.name, a.sources, a.how, a.out)
    elif a.cmd == "pairs":
        pairs(a.out, a.specs)
    else:
        compare(a.out)


if __name__ == "__main__":
    main()
