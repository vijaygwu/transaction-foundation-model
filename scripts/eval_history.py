"""Score history-context embeddings against raw and raw+history baselines.

Usage:
  eval_history.py --embed run1=data/embeddings_hist_run1 [...] --out FILE.json

Reuses the protocols in eval_embedding_robustness.py (A: notebook 05 settings;
B: AP-tuned search; 10 seeds each). Hand-made history features come from
data/history_cache/<split>_hist.npy (scripts/extract_history_embeddings.py).
See docs/plans/history-context-embeddings.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_embedding_robustness as R  # noqa: E402
from extract_history_embeddings import CACHE, LIKE, SPLITS  # noqa: E402


def main():
    from sklearn.decomposition import PCA

    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", nargs="+", required=True, help="NAME=DIR")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    embeds = {k: Path(p).resolve() for k, p in (s.split("=", 1) for s in a.embed)}
    log = lambda m: print(m, flush=True)

    rid = {s: np.load(LIKE / f"{s}_row_ids.npy") for s in SPLITS}
    lbl = {s: np.load(LIKE / f"{s}_labels.npy") for s in SPLITS}
    for d in embeds.values():
        for s in SPLITS:
            assert np.array_equal(np.load(d / f"{s}_row_ids.npy"), rid[s])
    y, yv, yt = lbl["train"], lbl["val"], lbl["test"]
    Rtr, Rva, Rte = R.raw_features(rid["train"], rid["val"], rid["test"], len(y))
    Htr, Hva, Hte = (np.load(CACHE / f"{s}_hist.npy") for s in SPLITS)
    RHtr, RHva, RHte = np.hstack([Rtr, Htr]), np.hstack([Rva, Hva]), np.hstack([Rte, Hte])

    out = {"models": {}}
    log("== raw")
    out["raw"], raw_pA, raw_pB = R.run_cell("raw", Rtr, y, Rva, yv, Rte, yt, "raw", np.random.default_rng(1234), log)
    log("== raw + history features")
    out["raw_hist"], rh_pA, rh_pB = R.run_cell("raw+hist", RHtr, y, RHva, yv, RHte, yt, "raw", np.random.default_rng(1234), log)
    out["raw_hist_minus_raw_A"] = R.paired_boot(yt, rh_pA, raw_pA)
    out["raw_hist_minus_raw_B"] = R.paired_boot(yt, rh_pB, raw_pB)
    log(f"  raw+hist - raw: A {out['raw_hist_minus_raw_A']}  B {out['raw_hist_minus_raw_B']}")
    json.dump(out, open(a.out, "w"), indent=2)

    for name, d in embeds.items():
        log(f"== {name} ({d})")
        E = {s: np.load(d / f"{s}_embeddings.npy") for s in SPLITS}
        pca = PCA(n_components=64, random_state=42)
        Etr = pca.fit_transform(E["train"]); Eva = pca.transform(E["val"]); Ete = pca.transform(E["test"])
        del E
        m = {}
        m["emb"], _, _ = R.run_cell("emb", Etr, y, Eva, yv, Ete, yt, "emb", np.random.default_rng(1234), log)
        m["raw_emb"], re_pA, re_pB = R.run_cell(
            "raw+emb", np.hstack([Rtr, Etr]), y, np.hstack([Rva, Eva]), yv, np.hstack([Rte, Ete]), yt, "comb", np.random.default_rng(1234), log)
        m["raw_hist_emb"], rhe_pA, rhe_pB = R.run_cell(
            "raw+hist+emb", np.hstack([RHtr, Etr]), y, np.hstack([RHva, Eva]), yv, np.hstack([RHte, Ete]), yt,
            "comb", np.random.default_rng(1234), log)
        m["raw_emb_minus_raw_A"] = R.paired_boot(yt, re_pA, raw_pA)
        m["raw_emb_minus_raw_B"] = R.paired_boot(yt, re_pB, raw_pB)
        m["raw_hist_emb_minus_raw_hist_A"] = R.paired_boot(yt, rhe_pA, rh_pA)
        m["raw_hist_emb_minus_raw_hist_B"] = R.paired_boot(yt, rhe_pB, rh_pB)
        for k in ("raw_emb_minus_raw", "raw_hist_emb_minus_raw_hist"):
            log(f"  {k}: A {m[k + '_A']}  B {m[k + '_B']}")
        out["models"][name] = m
        json.dump(out, open(a.out, "w"), indent=2)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
