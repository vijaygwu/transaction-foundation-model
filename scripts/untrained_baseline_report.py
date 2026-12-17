"""How solid is the untrained-decoder baseline? See docs/plans/untrained-baseline.md.

Needs MLP-head test predictions from `settle_embeddings.py heads` for the nine Mac runs, `random`
(seed 0, 10 heads), `random_s1`, `random_s2` (10 heads each) and `random30` (seed 0, 30 heads).
Writes into --out under "untrained_baseline".
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_full as F
from more_seeds_report import ALL9, FIXED, wilson

EMB = F.ROOT / "data" / "embeddings_full"
DRAWS = ["random", "random_s1", "random_s2"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path)
    out = ap.parse_args().out
    res = json.load(open(out))
    yt, wt = np.load(F.OUT / "test_labels.npy"), np.load(F.OUT / "test_weights.npy")
    P = {n: np.load(EMB / f"pred_{n}_mlp.npy") for n in ALL9 + DRAWS + ["random30"]}
    ap_ = lambda p: F.wap(yt, p, wt)
    boot = lambda a, b: F.paired_boot(yt, wt, a, b)
    fmt = lambda d: f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"

    draws = {n: {"ap": ap_(P[n])} for n in DRAWS}
    for n in DRAWS:
        F.log(f"  {n:10s} AP {draws[n]['ap']:.4f}")
    draw_pairs = {f"{a}_minus_{b}": boot(P[a], P[b]) for a, b in itertools.combinations(DRAWS, 2)}
    for k, d in draw_pairs.items():
        F.log(f"  {k}: {fmt(d)}")
    aps = [draws[n]["ap"] for n in DRAWS]

    heads30 = {"ap": ap_(P["random30"]), "minus_random10": boot(P["random30"], P["random"])}
    F.log(f"  random30 AP {heads30['ap']:.4f}, minus 10 heads {fmt(heads30['minus_random10'])}")

    runs, counts = {}, {n: 0 for n in DRAWS}
    for r in ALL9:
        runs[r] = {"ap": ap_(P[r])}
        for n in DRAWS:
            d = boot(P[r], P[n])
            runs[r][f"minus_{n}"] = d
            runs[r][f"good_vs_{n}"] = d["ci95"][0] > 0
            counts[n] += runs[r][f"good_vs_{n}"]
        runs[r]["good_vs_all"] = all(runs[r][f"good_vs_{n}"] for n in DRAWS)
        F.log(f"  {r:12s} AP {runs[r]['ap']:.4f}  " + "  ".join(
            f"{n}: {'good' if runs[r][f'good_vs_{n}'] else 'poor'}" for n in DRAWS))
    robust = sum(runs[r]["good_vs_all"] for r in ALL9)
    good = {n: {"good": counts[n], "runs": len(ALL9), "wilson95": wilson(counts[n], len(ALL9))} for n in DRAWS}
    F.log(f"  good runs per draw {counts}; good against all three {robust}/9")

    r3 = np.mean([P[n] for n in DRAWS], axis=0)
    random3 = {"ap": ap_(r3), "minus_random10": boot(r3, P["random"])}
    F.log(f"  random3_avg AP {random3['ap']:.4f}, minus seed-0 10 heads {fmt(random3['minus_random10'])}")
    singles = {}
    for r in ALL9:
        d = boot(P[r], r3)
        singles[r] = {"minus_random3_avg": d, "beats_random3_avg": d["ci95"][0] > 0}
        F.log(f"  {r:12s} minus random3_avg {fmt(d)}")
    subs = []
    for c in itertools.combinations(FIXED, 3):
        p = np.mean([P[x] for x in c], axis=0)
        d = boot(p, r3)
        subs.append({"from": list(c), "ap": ap_(p), "minus_random3_avg": d, "beats_random3_avg": d["ci95"][0] > 0})
    beat3 = sum(s["beats_random3_avg"] for s in subs)
    F.log(f"  3-run fixed-id averages beating random3_avg: {beat3}/{len(subs)}")

    res["untrained_baseline"] = {
        "draws": draws, "draw_pairs": draw_pairs,
        "draw_ap_range": [min(aps), max(aps)], "draw_ap_mean": float(np.mean(aps)),
        "random30": heads30, "runs": runs, "good_per_draw": good, "good_vs_all_three": robust,
        "random3_avg": random3, "runs_vs_random3_avg": singles,
        "fixed_3run_subsets_vs_random3_avg": {"count": len(subs), "beat": beat3, "each": subs}}
    json.dump(res, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
