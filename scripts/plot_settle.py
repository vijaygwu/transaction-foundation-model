"""Draw the checkpoint curve for docs/results/settle-embedding-result.md.

  .venv/bin/python scripts/plot_settle.py

Reads docs/results/settle-checkpoints.json (5 head seeds per checkpoint),
settle-embedding-result.json and more-seeds.json (10 head seeds). Writes
docs/results/settle-checkpoint-curve-{light,dark}.png and the README's
assets/fraud-heads-{light,dark}.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230"]),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624"]),
}
STEPS = [500, 1000, 1500, 2000, 2500, 3000]
# (checkpoint keys, label, colour index, line style, label nudge)
RUNS = [([f"r1_{s}_mlp" for s in STEPS[:-1]] + ["run1_mlp"], "Run 1 (old ids, seed 42)", 0, "-", 0),
        ([f"o2_{s}_mlp" for s in STEPS], "Old ids, seed 2", 0, "--", 0),
        ([f"o1_{s}_mlp" for s in STEPS], "Old ids, seed 1", 0, ":", 0.001),
        ([f"r2_{s}_mlp" for s in STEPS[:-1]] + ["run2_mlp"], "Run 2 (fixed ids, seed 42)", 1, "-", -0.015)]


def main():
    ck = json.loads((RES / "settle-checkpoints.json").read_text())["heads"]
    full = json.loads((RES / "settle-embedding-result.json").read_text())
    refs = [("Untrained decoder", full["heads"]["random_mlp"]["ap_mean"]),
            ("Tokens from scratch", full["heads"]["tokens_scratch"]["ap_mean"]),
            ("Raw XGBoost", full["raw_xgboost_ensemble_ap"])]
    for name, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=200)
        fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
        for label, v in refs:
            ax.axhline(v, color=t["ink2"], lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(3060, v + (0.010 if label.startswith("Untrained") else 0), f"{label} {v:.3f}",
                    color=t["ink2"], fontsize=8.5, va="center")
        for keys, label, ci, ls, dy in RUNS:
            c = t["series"][ci]
            m = [ck[k]["ap_mean"] for k in keys]; sd = [ck[k]["ap_std"] for k in keys]
            ax.errorbar(STEPS, m, yerr=sd, color=c, lw=2, ls=ls, marker="o", ms=6, capsize=3, elinewidth=1,
                        mec=t["surface"], mew=1.5, zorder=3)
            ax.text(3060, m[-1] + dy, f"{label} {m[-1]:.3f}", color=t["ink"], fontsize=9, va="center",
                    fontweight="bold")
        ax.set_xlim(350, 3050); ax.set_ylim(0, 0.36); ax.set_xticks(STEPS)
        ax.set_xlabel("Pretraining step", color=t["ink2"], fontsize=9)
        ax.set_title("Embeddings-only fraud AP by pretraining step (MLP head, full-split test rows)",
                     color=t["ink"], fontsize=10.5, loc="left", pad=10)
        ax.grid(axis="y", color=t["grid"], lw=0.8, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(colors=t["ink2"], labelsize=8.5, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(t["axis"])
        fig.text(0.012, 0.012, "Points: mean of 5 head seeds; bars: ±1 SD. Dashed lines: 10-seed means "
                 "(raw XGBoost: 5-seed ensemble).", color=t["ink2"], fontsize=7.5)
        fig.subplots_adjust(left=0.065, right=0.70, top=0.9, bottom=0.14)
        fig.savefig(RES / f"settle-checkpoint-curve-{name}.png", facecolor=t["surface"])
        plt.close(fig)


BARS = [("run1_mlp", "Mac, old ids, seed 42 (run 1)", 0), ("run1_seed2_mlp", "Mac, old ids, seed 2", 0),
        ("run1_seed1_mlp", "Mac, old ids, seed 1", 0),
        ("run2_seed3_mlp", "Mac, fixed ids, seed 3", 0), ("run2_seed2_mlp", "Mac, fixed ids, seed 2", 0),
        ("run2_seed4_mlp", "Mac, fixed ids, seed 4", 0), ("run2_seed1_mlp", "Mac, fixed ids, seed 1", 0),
        ("run2_mlp", "Mac, fixed ids, seed 42 (run 2)", 0), ("run2_seed5_mlp", "Mac, fixed ids, seed 5", 0),
        ("random_mlp", "Untrained decoder", 1), ("tokens_scratch", "Tokens, no decoder", 1),
        ("shipped_mlp", "Shipped (NVIDIA)", 1), (None, "Raw features, XGBoost", 1)]


def bars():
    full = json.loads((RES / "settle-embedding-result.json").read_text())
    full["heads"].update(json.loads((RES / "more-seeds.json").read_text())["heads"])  # fixed-id seeds 3-5
    for name, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(8.6, 6.2), dpi=200)
        fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
        cols = [t["series"][0], t["ink2"]]
        for i, (key, label, grp) in enumerate(BARS):
            h = full["heads"].get(key)
            v = h["ap_mean"] if h else full["raw_xgboost_ensemble_ap"]
            ax.barh(i, v, height=0.62, color=cols[grp], zorder=2)
            end = v
            if h:
                ax.errorbar(v, i, xerr=h["ap_std"], color=t["ink"], lw=1, capsize=2.5, zorder=3)
                end = v + h["ap_std"]
            ax.text(end + 0.006, i, f"{v:.3f}", color=t["ink"], fontsize=9, va="center")
        ax.set_yticks(range(len(BARS))); ax.set_yticklabels([b[1] for b in BARS], fontsize=9, color=t["ink"])
        ax.invert_yaxis(); ax.set_xlim(0, 0.36)
        ax.set_title("Fraud AP from embeddings alone, small neural-network head", color=t["ink"],
                     fontsize=10.5, loc="left", pad=22, x=-0.3)
        fig.text(0.012, 0.858, "■ Mac-pretrained decoder", color=cols[0], fontsize=8.5)
        fig.text(0.24, 0.858, "■ Baselines", color=cols[1], fontsize=8.5)
        ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(colors=t["ink2"], labelsize=8.5, length=0)
        for lab in ax.get_yticklabels():
            lab.set_color(t["ink"])
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(t["axis"])
        fig.text(0.012, 0.015, "Full-split test rows (2,724 frauds). Bars: mean of 10 head seeds; whiskers: ±1 SD. "
                 "Raw features: 5-seed XGBoost ensemble.", color=t["ink2"], fontsize=7.5)
        fig.subplots_adjust(left=0.235, right=0.97, top=0.83, bottom=0.10)
        fig.savefig(ROOT / "assets" / f"fraud-heads-{name}.png", facecolor=t["surface"])
        plt.close(fig)


if __name__ == "__main__":
    main()
    bars()
