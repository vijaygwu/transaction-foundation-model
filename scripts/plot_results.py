"""Draw the README results chart in a light and a dark version.

  .venv/bin/python scripts/plot_results.py

Writes assets/results-{light,dark}.png. The pipeline diagram is drawn by
scripts/draw_pipeline.py.

Fraud average precision comes from docs/results/embedding-robustness.json (10
XGBoost seeds per model). Next-token accuracy is from the Mac training logs and
notebook 03's check on the shipped checkpoint; it is not stored in a results file.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("shipped", "Shipped\n(NVIDIA)"), ("run1", "Mac run 1"), ("run2", "Mac run 2")]
NEXT_TOKEN_ACC = {"shipped": 0.008, "run1": 0.851, "run2": 0.854}
THEMES = {
    # surface matches GitHub's page colour in each mode
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894"], dot="#191919", box="#f4f6f8", edge="#c2c2c2"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888"], dot="#efefef", box="#1b222c", edge="#474747"),
}


def panel(ax, t, title, means, fmt, seeds=None, ymax=None):
    x = np.arange(len(MODELS))
    ax.set_facecolor(t["surface"])
    ax.bar(x, means, width=0.56, color=t["series"], zorder=2)
    top = list(means)
    if seeds is not None:
        rng = np.random.default_rng(0)
        for i, s in enumerate(seeds):
            jitter = rng.uniform(-0.16, 0.16, len(s))
            ax.scatter(i + jitter, s, s=14, color=t["dot"], alpha=0.6, linewidths=0, zorder=3)
            top[i] = max(means[i], max(s))
    ymax = ymax or max(top) * 1.22
    for i, m in enumerate(means):
        ax.text(i, top[i] + ymax * 0.025, fmt(m), ha="center", va="bottom",
                fontsize=11, color=t["ink"], fontweight="bold")
    ax.set_ylim(0, ymax)
    ax.set_xticks(x, [label for _, label in MODELS], fontsize=10, color=t["ink"])
    ax.set_title(title, fontsize=10.5, color=t["ink"], loc="left", pad=10)
    ax.tick_params(axis="y", labelsize=9, colors=t["ink2"], length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])


def results(name, t):
    res = json.loads((ROOT / "docs/results/embedding-robustness.json").read_text())["models"]
    keys = [k for k, _ in MODELS]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), dpi=200)

    panel(axes[0], t, "Next-token accuracy", [NEXT_TOKEN_ACC[k] for k in keys],
          lambda v: f"{v:.1%}", ymax=1.0)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])

    for ax, proto, setting in ((axes[1], "A", "notebook 05 settings"),
                               (axes[2], "B", "tuned settings")):
        cells = [res[k]["emb"][proto] for k in keys]
        panel(ax, t, f"Fraud average precision\nembeddings only, {setting}",
              [c["ap_mean"] for c in cells], lambda v: f"{v:.3f}",
              seeds=[c["aps"] for c in cells], ymax=0.095)

    fig.text(0.008, 0.012, "Bars are means. Dots are the 10 XGBoost seeds. Scored on the 100k test "
             "sample (112 frauds).\nThis does not show whether embeddings add to raw features; "
             "the benchmark can't measure that.", fontsize=8.5, color=t["ink2"], linespacing=1.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=3)
    save(fig, f"results-{name}.png", t)


def save(fig, filename, t):
    out = ROOT / "assets" / filename
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    for name, theme in THEMES.items():
        results(name, theme)
