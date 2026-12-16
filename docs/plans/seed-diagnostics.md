# Plan: what makes a good pretraining seed?

## Question
Three of six 3,000-step Mac runs give good fraud embeddings (run1, run1_seed2,
run2_seed2) and three give poor ones (run1_seed1, run2, run2_seed1). Final loss
and next-token accuracy don't separate them, and nor does the step-1,000 fraud
score. Is there a **label-free** property of the embeddings that does?

## Data
Embeddings already in `data/embeddings_full/` (no new training, no new embedding):
- 6 final models (above).
- 10 checkpoints: `r1_{500..2500}`, `r2_{500..2500}`.
- References: `random` (untrained decoder), `shipped`.

Fraud AP: `ap_mean` of the MLP head from `docs/results/settle-embedding-result.json`
(finals) and `docs/results/settle-checkpoints.json` (checkpoints).

## Metrics (no fraud labels used)
On a fixed random 50,000-row sample of the train split (seed 0), float32:
1. **Effective rank**: exp(entropy of normalised singular values of the centred matrix).
2. **Participation ratio**: (Σλ)² / Σλ² of the covariance eigenvalues.
3. **Top-PC share**: fraction of variance in the first principal component.
4. **Anisotropy**: mean cosine similarity of 20,000 random row pairs (uncentred).
5. **Norm spread**: coefficient of variation of row norms.
6. **Dead dimensions**: share of dimensions whose SD is below 1% of the median SD.

## Decision rule (fixed before looking)
- A metric is a **candidate** if it perfectly separates the 3 good from the 3 poor
  final models (every good value above every poor value, or every one below).
  By chance, one metric does this 10% of the time; with six metrics, roughly a
  47% chance at least one does, so a split alone is not enough.
- A candidate is **confirmed** if, across all 16 trained points (6 finals + 10
  checkpoints), its Spearman correlation with fraud AP has |ρ| ≥ 0.7 and p < 0.01.
  The checkpoints are not independent of the finals (same runs), so even a
  confirmed metric is a lead to test on new seeds, not a proven rule.
- If nothing is confirmed, report that, and the next step is training more seeds.

## Output
`scripts/seed_diagnostics.py`, `docs/results/seed-diagnostics.{md,json}`.
