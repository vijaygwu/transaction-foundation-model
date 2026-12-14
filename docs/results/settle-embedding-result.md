# Settling the embedding-heads result: Stages 1 and 2

Plan: [docs/plans/settle-embedding-result.md](../plans/settle-embedding-result.md).
Stage 3 (two more fixed-vocab pretraining runs) is in progress; this file will
be updated when it finishes.

**Summary:** run 1's gain is real and grows with pretraining. Run 2 does not
beat an untrained decoder, so "pretraining helps" is shown for one run out of
two.

## Setup

- Train: the 1,000,000 notebook-04 rows (24,924 frauds).
- Test: the full-split rows, 2,724 frauds plus 10% of legitimate rows weighted
  ×10. Validation (2,109 frauds) picks the stopping epoch.
- Metric: weighted average precision (AP) on test, embeddings only.
- Heads: linear, and an MLP (512→256→64→1), 10 seeds each.
- Comparisons: paired stratified bootstrap of the seed-ensemble scores, 1,000
  resamples, 95% interval.

## Stage 1: full-split rows and baselines

| Input to the MLP head | Mean AP ± SD | Minus raw XGBoost (0.086) | Minus tokens from scratch |
|---|---|---|---|
| Run 1 embeddings (Mac, old ids) | 0.287 ± 0.025 | +0.241 [+0.216, +0.270] | +0.191 [+0.168, +0.218] |
| Untrained decoder embeddings | 0.171 ± 0.012 | +0.106 [+0.082, +0.128] | +0.055 [+0.035, +0.076] |
| Run 2 embeddings (Mac, fixed ids) | 0.157 ± 0.017 | +0.086 [+0.071, +0.101] | +0.035 [+0.024, +0.048] |
| Tokens from scratch (no decoder) | 0.116 ± 0.040 | +0.050 [+0.042, +0.060] | n/a |
| Shipped NVIDIA embeddings | 0.105 ± 0.010 | +0.033 [+0.018, +0.048] | −0.018 [−0.031, −0.004] |

Against the untrained decoder:

| Comparison | Difference in AP |
|---|---|
| Run 1 minus untrained | +0.126 [+0.099, +0.155] |
| Run 2 minus untrained | −0.027 [−0.050, −0.002] |
| Shipped minus untrained | −0.073 [−0.097, −0.048] |
| Run 1 minus run 2 | +0.153 [+0.129, +0.179] |

- **The gate passes.** Run 1 beats both raw XGBoost and the tokens-from-scratch
  baseline with intervals well above zero.
- **Run 2's pretraining shows no benefit.** Its embeddings score slightly below
  those of a decoder with random weights.
- **The decoder's structure carries much of the gain.** The untrained decoder
  beats raw XGBoost and the tokens-from-scratch network.
- **The linear head is below raw XGBoost for every model** (0.037 to 0.070), so
  the fraud signal in the embeddings is not linearly readable.

## Stage 2: checkpoint curve

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="settle-checkpoint-curve-dark.png">
  <img src="settle-checkpoint-curve-light.png" alt="Embeddings-only fraud AP by pretraining step. Run 1 rises from 0.16 at step 500 to 0.28 at step 3,000. Run 2 stays between 0.14 and 0.18, around the untrained-decoder line at 0.171">
</picture>

MLP head, 5 seeds per checkpoint:

| Step | Run 1 | Run 2 |
|---|---|---|
| 500 | 0.162 ± 0.046 | 0.142 ± 0.008 |
| 1,000 | 0.219 ± 0.017 | 0.162 ± 0.015 |
| 1,500 | 0.228 ± 0.016 | 0.180 ± 0.017 |
| 2,000 | 0.271 ± 0.025 | 0.140 ± 0.005 |
| 2,500 | 0.294 ± 0.028 | 0.162 ± 0.015 |
| 3,000 | 0.276 ± 0.022 | 0.153 ± 0.013 |

- Run 1 rises with pretraining: 0.16 at step 500 to about 0.28 from step 2,000.
- Run 2 is flat, between 0.14 and 0.18, at about the untrained level
  throughout.
- Both runs reach the same next-token accuracy (0.851 and 0.854), so next-token
  accuracy does not predict embedding quality here.

## What is still open

Why run 1 and run 2 differ. They differ in two ways at once: the token ids
(run 1 has the MONTH_12/CARD_0 collision) and the training run itself. Stage 3
adds two fixed-vocab runs with new seeds to see how much runs vary; an
old-vocab arm would be needed to separate the two causes.

## Limits

- All data is synthetic TabFormer.
- Each embedding sees one transaction, not the card's history.
- The untrained decoder is one random initialisation (seed 0).
- The checkpoint curve uses 5 head seeds; the Stage 1 table uses 10.

## Reproduce

```bash
S=scripts/settle_embeddings.py
.venv/bin/python $S random-init --out data/embeddings_full/random_model
.venv/bin/python $S embed --name run1 --model models/decoder-mac-3k --old-vocab
.venv/bin/python $S embed --name run2 --model models/decoder-mac-3k-fixed
.venv/bin/python $S embed --name shipped --model models/decoder-foundation-model --old-vocab
.venv/bin/python $S embed --name random --model data/embeddings_full/random_model
.venv/bin/python $S heads --tokens --names run1 run2 shipped random --out docs/results/settle-embedding-result.json
.venv/bin/python $S compare --out docs/results/settle-embedding-result.json
.venv/bin/python scripts/plot_settle.py
```

The checkpoint curve needs the saved checkpoints
(`models/*/checkpoints/epoch_0_step_*`), which are not published. Each `embed`
takes 5 to 9 minutes on an M5 Pro.
