# Embeddings scored by a neural network instead of XGBoost

**XGBoost was underusing the embeddings.** A small neural network on the same
embeddings scores 2 to 5 times higher than XGBoost did, for all three models.
With Mac run 1's embeddings it reaches test AP 0.173, above XGBoost on the raw
features (0.114). Run 2 does not repeat that margin, so this is one positive
result that needs replication, not a settled finding.

Plan: [`docs/plans/embedding-heads.md`](../plans/embedding-heads.md).
Script: `scripts/eval_embedding_heads.py`. Raw numbers:
[`embedding-heads.json`](embedding-heads.json).

## Setup

- **Rows:** the same as [`embedding-robustness.md`](embedding-robustness.md):
  1M balanced training rows (24,924 frauds), 87 validation frauds and 112 test
  frauds in 100k samples each.
- **Input:** all 512 embedding numbers, standardized. No PCA.
- **Linear head:** logistic regression. **MLP head:** 512 → 256 → 64 → 1 with
  dropout 0.2.
- **Training:** Adam, batch 4,096, up to 30 epochs, keeping the epoch with the
  best validation AP. 10 seeds each.

## Test AP from embeddings alone, mean ± std over 10 seeds

| Model on top | Shipped | Run 1 | Run 2 |
|---|---|---|---|
| XGBoost, notebook settings (earlier result) | 0.015 ± 0.002 | 0.034 ± 0.008 | 0.021 ± 0.001 |
| XGBoost, tuned (earlier result) | 0.016 ± 0.002 | 0.072 ± 0.005 | 0.029 ± 0.004 |
| Linear head | 0.054 ± 0.010 | 0.062 ± 0.002 | 0.038 ± 0.006 |
| MLP head | 0.059 ± 0.008 | **0.173 ± 0.018** | 0.096 ± 0.020 |

For reference, XGBoost on the 13 raw columns scores 0.114 ± 0.027 with notebook
settings.

## MLP on embeddings alone against XGBoost on raw features

Seed-averaged predictions, paired bootstrap over test rows (1,000 resamples).

| | Shipped | Run 1 | Run 2 |
|---|---|---|---|
| MLP, 10-seed average, test AP | 0.064 [0.034, 0.120] | 0.200 [0.143, 0.279] | 0.111 [0.065, 0.184] |
| Minus raw XGBoost (0.083) | −0.015 [−0.053, +0.028] | **+0.120 [+0.062, +0.185]** | +0.031 [−0.009, +0.084] |

Between models, with the MLP head: run 1 − shipped is +0.135 [+0.068, +0.206],
run 2 − shipped is +0.046 [−0.002, +0.102], and run 1 − run 2 is +0.089
[+0.031, +0.153].

## Raw features plus the MLP's score as one extra column (XGBoost, 10 seeds)

| | Shipped | Run 1 | Run 2 |
|---|---|---|---|
| Test AP | 0.076 ± 0.029 | 0.136 ± 0.025 | 0.114 ± 0.034 |
| Minus raw | −0.021 [−0.052, +0.013] | +0.038 [+0.005, +0.076] | +0.009 [−0.021, +0.049] |

## What this says

1. **The model on top matters more than expected.** XGBoost splits on one
   column at a time, and the fraud signal in an embedding is spread across many
   columns. A network that combines columns finds much more of it.
2. **Run 1's embeddings alone beat the raw-feature baseline here.** The ten MLP
   seeds range from 0.137 to 0.202. Nine of them beat the raw baseline's best
   seed (0.143), and the paired interval excludes zero.
3. **Correct pretraining helps, most clearly for run 1.** Run 1 beats the
   shipped model with the interval well clear of zero. Run 2's lead over the
   shipped model is smaller and its interval touches zero.
4. **Even the shipped model's embeddings carry signal for the MLP** (0.059).
   That model copies its input, so its embedding still encodes the
   transaction's fields, and the MLP can read them back.

## Caveats

- **Run 1 and run 2 disagree, and nothing explains it.** They differ by the
  token id fix and by training randomness, with one pretraining run each. Run
  1 is significantly better than run 2 here, as it was under tuned XGBoost.
  Until more pretraining seeds are run, the run 1 result may be partly luck.
- **Small test set.** 112 test frauds, and the best epoch is chosen on 87
  validation frauds. The bootstrap covers test-row noise only.
- **Large gap between training and test.** The MLP's out-of-fold AP on the
  balanced training rows is about 0.84 for every model, against 0.06 to 0.20 on
  test. Test is later in time and has 0.11% fraud against 2.5% in training.
- **The stacked comparison uses the XGBoost harness** that could not rank
  features in the earlier evaluations, so its small differences carry little
  weight.
- **Not a transformer.** The transformer version of this test is fine-tuning
  the pretrained decoder on fraud labels over each card's history. It has not
  been run.
