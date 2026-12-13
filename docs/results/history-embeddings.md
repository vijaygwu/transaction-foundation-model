# Embeddings with transaction history: inconclusive, because the harness can't measure it

Each evaluation transaction was embedded together with its card's previous 20
transactions, in the pretraining format. The scoring added a raw + hand-made
history-feature baseline and used the same XGBoost protocols as
[`embedding-robustness.md`](embedding-robustness.md), 10 seeds each. Plan:
[`docs/plans/history-context-embeddings.md`](../plans/history-context-embeddings.md).
Raw numbers: [`history-embeddings.json`](history-embeddings.json).

## Test AP, mean ± std over 10 seeds

| Features | A (notebook settings) | B (AP-tuned) |
|---|---|---|
| Raw | 0.114 ± 0.027 | 0.084 ± 0.031 |
| Raw + history features | 0.037 ± 0.008 | 0.085 ± 0.038 |
| Run 1 history embeddings only | 0.018 ± 0.005 | 0.024 ± 0.003 |
| Run 1 raw + emb | 0.094 ± 0.046 | 0.071 ± 0.046 |
| Run 1 raw + history + emb | 0.074 ± 0.016 | 0.083 ± 0.042 |
| Run 2 history embeddings only | 0.007 ± 0.002 | 0.007 ± 0.001 |
| Run 2 raw + emb | 0.086 ± 0.035 | 0.058 ± 0.038 |
| Run 2 raw + history + emb | 0.071 ± 0.015 | 0.076 ± 0.029 |

Paired bootstrap, (raw + history + emb) − (raw + history):

| | A | B |
|---|---|---|
| Run 1 | +0.029 [+0.014, +0.042] | −0.023 [−0.037, −0.008] |
| Run 2 | +0.029 [+0.014, +0.042] | −0.001 [−0.011, +0.006] |

The two protocols disagree in sign, so the decision rule in the plan is not met:
**no evidence that history embeddings help.** History did not make the
embeddings better on their own either. Run 1's embeddings-only AP fell from
0.072 (alone, tuned) to 0.024, and run 2's fell to 0.007.

## Why these numbers can't be trusted

Adding **any** single hand-made history feature lowers the raw baseline's AP
under protocol A, even though each feature clearly separates fraud in training.
For example, fraud is 2.8× the card's recent mean amount, against 1.1× for
legitimate rows. Test AP with one feature added:

| raw + | AP |
|---|---|
| (nothing) | 0.114 |
| n_prev_24h | 0.102 |
| amt_ratio_k | 0.089 |
| log_card_rank | 0.085 |
| merch_seen_k | 0.082 |
| zip_changed | 0.069 |
| log_dt_prev | 0.067 |
| chip_changed | 0.033 |

A feature set that gets worse with every informative feature is measuring the
harness, not the features. The causes are in notebook 05's evaluation design:

1. **About 4% of the evaluation frauds are used.** The full val and test
   splits hold **2,109** and **2,724** frauds. The 100k `*_eval` samples keep
   87 and 112.
2. **Early stopping on 87 validation frauds.** Models stop after 1–14 trees, so
   each result is close to one tree's luck. Adding a column changes that tree.
3. **Drift in the test months.** The test months come later and drift (for
   example, chip-mode changes rise from 19% to 29% of rows), and a 1–2 tree
   model can't average that out.

## What would settle it

Rebuild the evaluation before drawing more conclusions about the model:

- Score on the **full** val and test splits, or on all frauds plus a weighted
  sample of legitimate rows (weighted AP).
- Use a fixed, reasonable number of trees, or early stopping on the full
  validation split.
- Recheck raw vs raw + history first. That baseline needs no embeddings and
  runs in minutes. If informative features then help, as they should, the harness
  works and the embeddings can be retested on it.
