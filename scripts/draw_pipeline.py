"""Draw the README pipeline diagram as SVG, in a light and a dark version.

  python3 scripts/draw_pipeline.py        # writes assets/pipeline-{light,dark}.svg

Standard library only. The layout is five column panels (data, tokenizer,
foundation model, embeddings, use case) with a training path on top and an
inference path below.
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H = 1600, 760
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": dict(page="#ffffff", panel="#f4f6f8", panel_edge="#e3e6ea", ink="#191919", ink2="#5f6670",
                  train="#191919", infer="#8b929b", icon="#ffffff", chip="#ffffff", chip_edge="#d5d9de",
                  blue="#257de0", aqua="#00a888", orange="#f47230", violet="#6a4ce2", red="#dc3c3d"),
    "dark": dict(page="#0d1117", panel="#161b22", panel_edge="#262d36", ink="#efefef", ink2="#9aa3ad",
                 train="#efefef", infer="#6e7681", icon="#ffffff", chip="#0d1117", chip_edge="#30363d",
                 blue="#338ced", aqua="#00a888", orange="#e76624", violet="#9887ef", red="#eb6263"),
}

# columns: title, x, width
COLS = [("Data", 40, 300), ("Tokenizer", 360, 280), ("Foundation model", 660, 300),
        ("Embeddings", 980, 280), ("Use case", 1280, 280)]
TOP, BOT, MID = 250, 520, 385      # tile centre lines: training lane, inference lane, shared
TILE = 92


def icon(kind, cx, cy, c):
    s = f'stroke="{c}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" fill="none"'
    if kind == "db":
        return (f'<ellipse cx="{cx}" cy="{cy-20}" rx="24" ry="9" {s}/>'
                f'<path d="M{cx-24} {cy-20}v40a24 9 0 0 0 48 0v-40M{cx-24} {cy}a24 9 0 0 0 48 0" {s}/>')
    if kind == "gear":
        teeth = "".join(
            f'<line x1="{cx+19*math.cos(a):.1f}" y1="{cy+19*math.sin(a):.1f}" '
            f'x2="{cx+28*math.cos(a):.1f}" y2="{cy+28*math.sin(a):.1f}" stroke="{c}" stroke-width="9" stroke-linecap="round"/>'
            for a in (i * math.pi / 4 for i in range(8)))
        return teeth + f'<circle cx="{cx}" cy="{cy}" r="17" {s}/><circle cx="{cx}" cy="{cy}" r="5" fill="{c}"/>'
    if kind == "net":
        left, right = [(cx - 24, cy + d) for d in (-22, 0, 22)], [(cx + 24, cy + d) for d in (-12, 12)]
        lines = "".join(f'<line x1="{a}" y1="{b}" x2="{p}" y2="{q}" stroke="{c}" stroke-width="2.5"/>'
                        for a, b in left for p, q in right)
        dots = "".join(f'<circle cx="{a}" cy="{b}" r="7" fill="{c}"/>' for a, b in left + right)
        return lines + dots
    if kind == "train":   # a falling loss curve
        return (f'<path d="M{cx-28} {cy-28}v56h56" {s}/>'
                f'<path d="M{cx-18} {cy-20}c6 26 16 32 42 34" {s}/>')
    if kind == "more":
        return "".join(f'<circle cx="{cx+d}" cy="{cy}" r="6" fill="{c}"/>' for d in (-20, 0, 20))
    if kind == "dots":
        pts = [(-20, 14, 6), (-6, -4, 7), (10, 10, 5), (20, -16, 7), (-18, -18, 5), (4, -22, 4)]
        axes = f'<path d="M{cx-28} {cy-28}v56h56" {s}/>'
        return axes + "".join(f'<circle cx="{cx+a}" cy="{cy+b}" r="{r}" fill="{c}"/>' for a, b, r in pts)
    if kind == "shield":
        return (f'<path d="M{cx} {cy-28}l24 9v17c0 16-10 26-24 31c-14-5-24-15-24-31v-17z" {s}/>'
                f'<path d="M{cx-11} {cy}l8 9l14-17" {s}/>')
    return ""


def tile(t, cx, cy, kind, color, title, lines, tag):
    x, y = cx - TILE / 2, cy - TILE / 2
    if color is None:     # not part of the tested pipeline: outline only
        box = (f'<rect x="{x+1.5}" y="{y+1.5}" width="{TILE-3}" height="{TILE-3}" rx="16" fill="none" '
               f'stroke="{t["infer"]}" stroke-width="3" stroke-dasharray="7 7"/>')
        out = [box, icon(kind, cx, cy, t["infer"]),
               f'<text x="{cx}" y="{y+TILE+30}" text-anchor="middle" font-size="21" font-weight="600" fill="{t["ink2"]}">{title}</text>']
    else:
        out = [f'<rect x="{x}" y="{y}" width="{TILE}" height="{TILE}" rx="16" fill="{t[color]}"/>',
               icon(kind, cx, cy, t["icon"]),
               f'<text x="{cx}" y="{y+TILE+30}" text-anchor="middle" font-size="21" font-weight="600" fill="{t["ink"]}">{title}</text>']
    for i, line in enumerate(lines):
        out.append(f'<text x="{cx}" y="{y+TILE+56+i*23}" text-anchor="middle" font-size="17" fill="{t["ink2"]}">{line}</text>')
    if tag:
        ty = y + TILE + 56 + len(lines) * 23 + 8
        tw = len(tag) * 10 + 26
        out.append(f'<rect x="{cx-tw/2}" y="{ty-20}" width="{tw}" height="29" rx="14.5" fill="{t["chip"]}" stroke="{t["chip_edge"]}"/>'
                   f'<text x="{cx}" y="{ty}" text-anchor="middle" font-size="16" font-family="{MONO}" fill="{t["ink2"]}">{tag}</text>')
    return "".join(out)


def path(d, color, marker, dash=""):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" '
            f'stroke-linejoin="round" marker-end="url(#{marker})"{extra}/>')


def draw(name, t):
    cx = [x + w / 2 for _, x, w in COLS]
    g = TILE / 2 + 10                      # gap between a tile centre and an arrow end
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="{t["page"]}"/>',
         '<defs>' + "".join(
             f'<marker id="{m}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">'
             f'<path d="M0 0L10 5L0 10z" fill="{t[m]}"/></marker>' for m in ("train", "infer")) + '</defs>']
    for title, x, w in COLS:
        o.append(f'<rect x="{x}" y="40" width="{w}" height="{H-110}" rx="18" fill="{t["panel"]}" stroke="{t["panel_edge"]}"/>'
                 f'<text x="{x+w/2}" y="88" text-anchor="middle" font-size="24" font-weight="700" fill="{t["ink"]}">{title}</text>')

    # arrows first, so tiles sit on top of them
    r = 14
    A = []
    # training path: data -> tokenizer -> pretraining -> trained model
    A.append(path(f"M{cx[0]+g} {TOP-52}H{cx[1]-128}a{r} {r} 0 0 1 {r} {r}V{MID-70}a{r} {r} 0 0 0 {r} {r}H{cx[1]-g}", t["train"], "train"))
    A.append(path(f"M{cx[1]+g} {MID-56}H{cx[1]+128-14}a{r} {r} 0 0 0 {r} -{r}V{TOP-38}a{r} {r} 0 0 1 {r} -{r}H{cx[2]-g}", t["train"], "train"))
    A.append(path(f"M{cx[2]} {TOP+118}V{BOT-108}", t["train"], "train"))
    # inference path: data -> tokenizer -> trained model -> embeddings -> fraud detection
    A.append(path(f"M{cx[0]+g} {BOT-52}H{cx[1]-128}a{r} {r} 0 0 0 {r} -{r}V{MID-30}a{r} {r} 0 0 1 {r} -{r}H{cx[1]-g}", t["infer"], "infer"))
    A.append(path(f"M{cx[1]+g} {MID-44}H{cx[1]+128-14}a{r} {r} 0 0 1 {r} {r}V{BOT-66}a{r} {r} 0 0 0 {r} {r}H{cx[2]-g}", t["infer"], "infer"))
    xa, xb = cx[3] - 150, cx[4] - 150      # vertical runs sit in the gaps between panels
    A.append(path(f"M{cx[2]+g} {BOT-52}H{xa-r}a{r} {r} 0 0 0 {r} -{r}V{MID-50+r}a{r} {r} 0 0 1 {r} -{r}H{cx[3]-g}", t["infer"], "infer"))
    A.append(path(f"M{cx[3]+g} {MID-58}H{xb-r}a{r} {r} 0 0 0 {r} -{r}V{TOP-52+r}a{r} {r} 0 0 1 {r} -{r}H{cx[4]-g}", t["infer"], "infer"))
    A.append(path(f"M{cx[3]+g} {MID-42}H{xb-r}a{r} {r} 0 0 1 {r} {r}V{BOT-52-r}a{r} {r} 0 0 0 {r} {r}H{cx[4]-g}", t["infer"], "infer", "7 7"))
    o += A
    o.append(tile(t, cx[0], TOP - 52, "db", "blue", "Past transactions", ["TabFormer, split by date"], "notebook 01"))
    o.append(tile(t, cx[0], BOT - 52, "db", "blue", "Transactions to score", ["later months, held out"], "notebook 01"))
    o.append(tile(t, cx[1], MID - 50, "gear", "aqua", "Tokenizer", ["pandas + NumPy", "13 tokens per transaction"], "notebook 02"))
    o.append(tile(t, cx[2], TOP - 52, "train", "orange", "Pretraining", ["PyTorch on the Mac GPU", "about 7 hours"], ""))
    o.append(tile(t, cx[2], BOT - 52, "net", "orange", "Trained decoder", ["29M parameters"], "models/"))
    o.append(tile(t, cx[3], MID - 50, "dots", "violet", "Extract embeddings", ["512 numbers per transaction"], "notebook 04"))
    o.append(tile(t, cx[4], TOP - 52, "shield", "red", "Fraud detection", ["XGBoost on CPU"], "notebook 05"))
    o.append(tile(t, cx[4], BOT - 52, "more", None, "Other uses", ["anomaly scoring, segmentation", "not tested here"], ""))

    ly = H - 34
    for k, (key, word) in enumerate((("train", "Training"), ("infer", "Inference"))):
        x0 = 52 + k * 170
        o.append(f'<path d="M{x0} {ly}h44" stroke="{t[key]}" stroke-width="3" stroke-linecap="round" marker-end="url(#{key})"/>'
                 f'<text x="{x0+58}" y="{ly+6}" font-size="16" font-weight="600" fill="{t["ink"]}">{word}</text>')
    o.append(f'<text x="{W-44}" y="{ly+6}" text-anchor="end" font-size="16" fill="{t["ink2"]}">'
             "On an NVIDIA GPU: RAPIDS for the tokenizer, NeMo AutoModel for pretraining, "
             "XGBoost on CUDA.</text></svg>")
    o.insert(-1, f'<path d="M392 {ly}h44" stroke="{t["infer"]}" stroke-width="3" stroke-linecap="round" stroke-dasharray="7 7"/>'
                 f'<text x="450" y="{ly+6}" font-size="16" font-weight="600" fill="{t["ink"]}">Not tested here</text>')
    out = ROOT / "assets" / f"pipeline-{name}.svg"
    out.write_text("".join(o))
    print(f"wrote {out}")


if __name__ == "__main__":
    for name, theme in THEMES.items():
        draw(name, theme)
