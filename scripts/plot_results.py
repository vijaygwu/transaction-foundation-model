"""Draw assets/results.png, the results chart in README.md.

  .venv/bin/python scripts/plot_results.py

Fraud AP comes from docs/results/embedding-robustness.json (10 XGBoost seeds per
model). Next-token accuracy is from the Mac training logs and notebook 03's
check on the shipped checkpoint; it is not stored in a results file.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("shipped", "Shipped\n(NVIDIA)", "#257de0"),
          ("run1", "Mac run 1", "#f47230"),
          ("run2", "Mac run 2", "#00b894")]
NEXT_TOKEN_ACC = {"shipped": 0.008, "run1": 0.851, "run2": 0.854}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def panel(ax, title, means, fmt, seeds=None, ymax=None):
    x = np.arange(len(MODELS))
    ax.bar(x, means, width=0.56, color=[c for _, _, c in MODELS], zorder=2)
    top = list(means)
    if seeds is not None:
        rng = np.random.default_rng(0)
        for i, s in enumerate(seeds):
            jitter = rng.uniform(-0.16, 0.16, len(s))
            ax.scatter(i + jitter, s, s=14, color=INK, alpha=0.55, linewidths=0, zorder=3)
            top[i] = max(means[i], max(s))
    ymax = ymax or max(top) * 1.22
    for i, m in enumerate(means):
        ax.text(i, top[i] + ymax * 0.025, fmt(m), ha="center", va="bottom",
                fontsize=11, color=INK, fontweight="bold")
    ax.set_ylim(0, ymax)
    ax.set_xticks(x, [label for _, label, _ in MODELS], fontsize=10, color=INK)
    ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=10)
    ax.tick_params(axis="y", labelsize=9, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def main():
    res = json.loads((ROOT / "docs/results/embedding-robustness.json").read_text())["models"]
    keys = [k for k, _, _ in MODELS]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), dpi=200)
    fig.patch.set_facecolor("white")

    panel(axes[0], "Next-token accuracy", [NEXT_TOKEN_ACC[k] for k in keys],
          lambda v: f"{v:.1%}", ymax=1.0)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])

    for ax, proto, name in ((axes[1], "A", "notebook 05 settings"), (axes[2], "B", "tuned settings")):
        cells = [res[k]["emb"][proto] for k in keys]
        panel(ax, f"Fraud AP, embeddings only\n{name}", [c["ap_mean"] for c in cells],
              lambda v: f"{v:.3f}", seeds=[c["aps"] for c in cells], ymax=0.095)

    fig.text(0.008, 0.012, "Bars are means. Dots are the 10 XGBoost seeds. "
             "AP = average precision on the 100k test sample (112 frauds).",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    out = ROOT / "assets" / "results.png"
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
