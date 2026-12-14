# Plan: score the embeddings with models other than XGBoost

## Question

XGBoost splits on one column at a time, which suits raw columns better than
embeddings, where the signal is spread across all 512 numbers. Do the
embeddings look better when the model on top can combine columns?

## What "another model" means here

A transformer needs a sequence as input, and each embedding is a single vector
of 512 numbers, so a transformer on top of one embedding has nothing to attend
over. The two models that fit this input are:

- **Linear head:** logistic regression on the 512 numbers.
- **MLP head:** a small neural network, 512 → 256 → 64 → 1, with dropout.

The transformer version of this test is to fine-tune the pretrained decoder
itself on fraud labels over each card's history. That is a larger experiment
and is not part of this plan.

## Method

- **Data:** the same rows as `docs/results/embedding-robustness.md`: 1M balanced
  training rows (24,924 frauds), a 100k validation sample (87 frauds) and a
  100k test sample (112 frauds). Embeddings from the shipped model, run 1 and
  run 2, already extracted in `data/embeddings_*`.
- **Input:** all 512 numbers, standardized on the training rows. No PCA.
- **Training:** Adam, batch 4,096, up to 30 epochs, keeping the epoch with the
  best validation AP (patience 5). 10 seeds per head and model.
- **Embeddings only:** test AP, mean ± std over seeds, set beside XGBoost's
  published numbers (protocol A and B).
- **Combined with raw features, by stacking:** the MLP's fraud score becomes
  one extra column next to the 13 raw columns, and XGBoost runs with notebook
  05's raw settings over 10 seeds. Training-row scores are out-of-fold (5
  folds), so the score column isn't fitted to its own labels. Paired bootstrap
  of (raw + score) − raw.

## Reading the result

The same limits apply as before: 87 validation and 112 test frauds, and a
benchmark that could not rank features in three earlier evaluations. A clear
gain for embeddings-only would show that XGBoost was underusing them. The
stacked comparison is reported but can't settle whether embeddings add to raw
features.

## Outputs

- `scripts/eval_embedding_heads.py`
- `docs/results/embedding-heads.{md,json}`
