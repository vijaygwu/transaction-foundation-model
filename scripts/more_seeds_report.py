"""Seeds 3-5 summary: good-run rate over 9 runs, and averaging fixed-id runs. See docs/plans/more-seeds.md.

Reads MLP-head test predictions written by `settle_embeddings.py heads`; writes into --out.
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_full as F

EMB = F.ROOT / "data" / "embeddings_full"
ALL9 = ["run1", "run1_seed1", "run1_seed2", "run2", "run2_seed1", "run2_seed2",
        "run2_seed3", "run2_seed4", "run2_seed5"]
FIXED = ["run2", "run2_seed1", "run2_seed2", "run2_seed3", "run2_seed4", "run2_seed5"]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def good_rate(runs, names):
    k, n = sum(runs[x]["good"] for x in names), len(names)
    lo, hi = wilson(k, n)
    return {"good": k, "runs": n, "rate": k / n, "wilson95": [lo, hi],
            "p_three_all_poor": (1 - k / n) ** 3, "p_three_all_poor_range": [(1 - hi) ** 3, (1 - lo) ** 3]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path)
    out = ap.parse_args().out
    res = json.load(open(out))
    yt, wt = np.load(F.OUT / "test_labels.npy"), np.load(F.OUT / "test_weights.npy")
    P = {n: np.load(EMB / f"pred_{n}_mlp.npy") for n in ALL9 + ["random"]}
    rnd = P["random"]

    runs = {}
    for n in ALL9:
        d = F.paired_boot(yt, wt, P[n], rnd)
        runs[n] = {"ap": F.wap(yt, P[n], wt), "minus_random": d, "good": d["ci95"][0] > 0}
        F.log(f"  {n:12s} AP {runs[n]['ap']:.4f}  minus random {d['mean']:+.4f} "
              f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]  {'good' if runs[n]['good'] else 'poor'}")
    rate = good_rate(runs, ALL9)
    k, n, (lo, hi) = rate["good"], rate["runs"], rate["wilson95"]
    F.log(f"good runs {k}/{n} = {k/n:.2f}, Wilson [{lo:.2f}, {hi:.2f}]; "
          f"P(3 all poor) {rate['p_three_all_poor']:.3f} [{rate['p_three_all_poor_range'][0]:.3f}, "
          f"{rate['p_three_all_poor_range'][1]:.3f}]")

    def avg(names):
        p = np.mean([P[x] for x in names], axis=0)
        d = F.paired_boot(yt, wt, p, rnd)
        return {"from": list(names), "ap": F.wap(yt, p, wt), "minus_random": d, "beats_random": d["ci95"][0] > 0}

    all6 = avg(FIXED)
    best = max(FIXED, key=lambda x: runs[x]["ap"])
    all6["minus_best_single"] = {"best": best, **F.paired_boot(yt, wt, np.mean([P[x] for x in FIXED], 0), P[best])}
    F.log(f"all six fixed averaged: AP {all6['ap']:.4f}, minus random {all6['minus_random']['mean']:+.4f}, "
          f"minus {best} {all6['minus_best_single']['mean']:+.4f}")
    subs = [avg(c) for c in itertools.combinations(FIXED, 3)]
    aps = [s["ap"] for s in subs]
    summary = {"count": len(subs), "mean_ap": float(np.mean(aps)), "min_ap": min(aps), "max_ap": max(aps),
               "beat_random": sum(s["beats_random"] for s in subs)}
    F.log(f"3-run averages: {summary}")
    poor = [x for x in FIXED if not runs[x]["good"]]
    rate_fixed = good_rate(runs, FIXED)
    rate_fixed["observed_all_poor_sets_of_3"] = [len(list(itertools.combinations(poor, 3))),
                                                 len(list(itertools.combinations(FIXED, 3)))]
    F.log(f"fixed ids only: {rate_fixed}")
    res["more_seeds"] = {"runs": runs, "good_rate": rate, "good_rate_fixed_ids": rate_fixed, "fixed6_avg": all6,
                         "fixed_3run_subsets": {"summary": summary, "each": subs}}
    json.dump(res, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
