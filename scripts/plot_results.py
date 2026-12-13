"""Draw the README figures, each in a light and a dark version.

  .venv/bin/python scripts/plot_results.py

Writes assets/results-{light,dark}.png and assets/pipeline-{light,dark}.png.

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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


STEPS = [  # title, what runs on the Mac, where, what NVIDIA's original uses
    ("Transactions", "TabFormer data,\nsplit by date", "notebook 01", "same data"),
    ("Tokenizer", "pandas + NumPy", "notebook 02", "RAPIDS (cuDF, CuPy)"),
    ("Pretraining", "PyTorch on the Mac\nGPU (MPS), ~7 hours", "train_decoder_model_mac.py", "NeMo AutoModel"),
    ("Decoder model", "~29M parameters", "models/", "same architecture"),
    ("Embeddings", "512 numbers per\ntransaction", "notebook 04", "same, on CUDA"),
    ("Fraud detection", "XGBoost on CPU", "notebook 05", "XGBoost on CUDA"),
]


def pipeline(name, t):
    w, gap, h = 2.2, 0.42, 1.45
    total = len(STEPS) * w + (len(STEPS) - 1) * gap
    fig, ax = plt.subplots(figsize=(total * 0.78, 3.1), dpi=200)
    ax.set_xlim(-0.1, total + 0.1)
    ax.set_ylim(-1.45, h + 0.1)
    ax.axis("off")
    arrow = dict(arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color=t["ink2"])
    xs = [i * (w + gap) for i in range(len(STEPS))]
    for i, (x, (title, what, where, nvidia)) in enumerate(zip(xs, STEPS)):
        ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=t["box"], edgecolor=t["edge"], linewidth=1))
        ax.text(x + w / 2, h - 0.25, title, ha="center", va="center", fontsize=11,
                fontweight="bold", color=t["ink"])
        ax.text(x + w / 2, h / 2 - 0.02, what, ha="center", va="center", fontsize=9, color=t["ink"])
        ax.text(x + w / 2, 0.2, where, ha="center", va="center", fontsize=6.6,
                color=t["ink2"], family="monospace")
        ax.text(x + w / 2, -1.1, f"NVIDIA original:\n{nvidia}", ha="center", va="center",
                fontsize=8, color=t["ink2"])
        if i:
            ax.add_patch(FancyArrowPatch((xs[i - 1] + w + 0.04, h / 2), (x - 0.04, h / 2), **arrow))
    # tokenized transactions also go straight to embedding extraction
    x1, x4, low = xs[1] + w / 2, xs[4] + w / 2, -0.45
    ax.plot([x1, x1, x4], [-0.04, low, low], color=t["ink2"], linewidth=1.4, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((x4, low), (x4, -0.04), shrinkA=0, shrinkB=0, **arrow))
    ax.text((x1 + x4) / 2, low, "tokenized transactions to embed", ha="center",
            va="center", fontsize=8.5, color=t["ink2"],
            bbox=dict(facecolor=t["surface"], edgecolor="none", pad=2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, f"pipeline-{name}.png", t)


def save(fig, filename, t):
    out = ROOT / "assets" / filename
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    for name, theme in THEMES.items():
        results(name, theme)
        pipeline(name, theme)
