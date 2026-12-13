# Do the decoder embeddings help XGBoost catch fraud?

**No, not in this setup.** For all three models, adding the embeddings to the 13
raw features made test average precision (AP) *worse*, and every paired
bootstrap CI for the difference is below zero. Run 1's headline result (combined
AP 0.139 against raw 0.059) came from a lucky XGBoost seed on the combined model
and an unlucky one on the baseline.

The embeddings do carry some fraud signal on their own: run 1's tuned
embeddings-only AP is 0.072, against 0.016 for NVIDIA's shipped (input-copying)
model. That signal adds nothing the raw columns don't already provide.

Method: [`docs/plans/embedding-robustness-eval.md`](../plans/embedding-robustness-eval.md).
Script: `scripts/eval_embedding_robustness.py`. Raw numbers:
[`embedding-robustness.json`](embedding-robustness.json).

## Setup

- **Data:** 1M balanced training rows (24,924 frauds), a 100k validation sample
  with **87** frauds, and a 100k test sample with **112** frauds. The splits are
  by time, as in notebooks 04 and 05.
- **Features:** embeddings are reduced to 64d with PCA, as in notebook 05.
- **Protocol A:** notebook 05's hyperparameters, early stopping on validation
  AUC (patience 20), 10 XGBoost seeds.
- **Protocol B:** a 12-config random search per cell, picked on validation AP,
  with early stopping on AP (patience 50), then 10 seeds of the best config.
- **Check:** protocol A with the notebook's seed 42 reproduces every notebook
  number (raw 0.0594; combined 0.124 / 0.139 / 0.042), so the extraction and
  feature pipeline match. The script's embeddings equal notebook 04's exactly
  (max abs diff 0.0).

## Test AP, mean ± std over 10 seeds

| Features | Shipped | Run 1 | Run 2 |
|---|---|---|---|
| Raw only, A | 0.114 ± 0.027 | (same) | (same) |
| Raw only, B | 0.084 ± 0.031 | (same) | (same) |
| Embeddings only, A | 0.015 ± 0.002 | 0.034 ± 0.008 | 0.021 ± 0.001 |
| Embeddings only, B | 0.016 ± 0.002 | **0.072 ± 0.005** | 0.029 ± 0.004 |
| Raw + embeddings, A | 0.078 ± 0.027 | 0.060 ± 0.020 | 0.046 ± 0.020 |
| Raw + embeddings, B | 0.055 ± 0.041 | 0.063 ± 0.048 | 0.042 ± 0.010 |
| *Seed 42, as in notebook 05: combined* | *0.124* | *0.139* | *0.042* |
| *Seed 42, as in notebook 05: raw* | *0.059* | *0.059* | *0.059* |

## Combined − raw AP, paired bootstrap on seed-averaged predictions (1,000 resamples)

| | Shipped | Run 1 | Run 2 |
|---|---|---|---|
| A | −0.020 [−0.047, −0.000] | −0.034 [−0.062, −0.011] | −0.046 [−0.079, −0.019] |
| B | −0.055 [−0.096, −0.022] | −0.050 [−0.092, −0.016] | −0.077 [−0.128, −0.035] |

## What this says

1. **The notebook's single-seed numbers are unreliable.** Over XGBoost seeds,
   raw-only AP ranges about ±0.03 around 0.114. The 0.059 baseline every
   comparison used was near the bottom of that range.
2. **The embeddings hurt the combined model.** A likely reason: with 64
   embedding columns next to 13 raw ones, some splits go to embedding noise.
   Early stopping can't guard against that well. Median stopping points are
   1–2 trees for raw and 2–38 for combined, and only 87 validation frauds are
   available to choose them.
3. **Fixing the training objective helped the embeddings themselves.** Both Mac
   runs beat the shipped model on embeddings-only AP. Run 1's tuned 95% CI,
   [0.055, 0.111], does not overlap the shipped model's, [0.011, 0.045].
4. **Run 1 vs run 2 is unresolved.** Run 1's embeddings are better on their own
   (0.072 vs 0.029). With one pretraining run each, that can't be put down to
   the vocabulary fix rather than training randomness.

## Caveats

- **Tuning on validation does not transfer.** Protocol B was tuned on 87
  validation frauds, and it does *worse* than A on raw features (0.084 vs 0.114).
  The tuned numbers are not clearly better estimates.
- **Bootstrap CIs cover test-sample noise only.** They don't cover pretraining
  randomness.
- **One pooling choice tested.** The embeddings describe one transaction, using
  last-token pooling over a 14-token sequence. A customer's history, the thing
  sequence pretraining should be good at, never reaches the model in notebook 04.
  Feeding each transaction with its preceding transactions as context is the
  experiment most likely to change this conclusion.
