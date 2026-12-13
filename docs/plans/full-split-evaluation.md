# A fraud evaluation that can measure features

## Problem

Notebook 05 scores on 100k-row samples, which keep 87 of 2,109 validation
frauds and 112 of 2,724 test frauds. Early stopping on 87 frauds keeps 1–14
trees. In that harness, adding any informative feature lowers AP
(`docs/results/history-embeddings.md`), so it can't rank feature sets.

## Harness

- **Train:** unchanged. Notebook 04's balanced 1M sample, so the existing train
  embeddings are reused.
- **Val and test:** *every* fraud in the full split, plus a 10% random sample of
  legitimate rows with weight 10. That gives about 2.1k + 243k (val) and
  2.7k + 244k (test). Weighted AP estimates full-split AP, and the fraud count
  goes up by about 24×.
- **XGBoost:** one sensible fixed config (lr 0.05, depth 6, subsample and colsample
  0.8, up to 2,000 trees). Early stopping on *weighted* validation AP with
  patience 100. 5 seeds per cell.
- **Statistics:** mean ± std over seeds, and a paired bootstrap of AP
  differences on seed-averaged test predictions. The bootstrap is stratified:
  frauds and legitimate rows are resampled separately, keeping the weights.

## Gate

Raw + hand-made history features must beat raw alone (the 95% CI is above
zero). If not, the harness is still broken and we stop.

## Then

- Per-transaction embeddings (notebook 04 format) for the shipped model, run 1
  and run 2, on the new val/test rows: about 2 minutes each.
- History-context embeddings (K=20) for run 1 and run 2: about 35 minutes each.
- Cells:
  - raw, raw + hist
  - emb, raw + emb, raw + hist + emb (each embedding type)
- Key comparisons:
  - (raw + emb) − raw
  - (raw + hist + emb) − (raw + hist)

## Outputs

- `scripts/eval_full.py`
- `docs/results/full-split-evaluation.md`
- Corrected README and class page.
