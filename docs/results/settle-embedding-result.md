# Settling the embedding-heads result

Plan: [docs/plans/settle-embedding-result.md](../plans/settle-embedding-result.md).
All three stages are done.

**Summary:**

- Embeddings with an MLP head beat raw XGBoost for every Mac run (4 of 4).
- All three fixed-vocab runs beat the tokens-from-scratch baseline, which is
  the plan's rule for "pretraining helps".
- That rule was too weak. An untrained decoder also beats tokens-from-scratch,
  and only one of the three fixed-vocab runs beats the untrained decoder.
- Pretraining seed alone moves the score from 0.157 to 0.219.
- Run 1 (old ids) is above all three fixed-vocab runs. With one old-vocab run,
  whether the id fix lowered embedding quality is not shown.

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
| Run 1 minus untrained | +0.136 [+0.108, +0.165] |
| Run 2 minus untrained | −0.020 [−0.043, +0.005] |
| Shipped minus untrained | −0.073 [−0.097, −0.048] |
| Run 1 minus run 2 | +0.156 [+0.132, +0.182] |

- **The gate passes.** Run 1 beats both raw XGBoost and the tokens-from-scratch
  baseline with intervals well above zero.
- **Run 2's pretraining shows no benefit.** Its embeddings score about the same
  as those of a decoder with random weights; the interval includes zero.
- **The decoder's structure carries much of the gain.** The untrained decoder
  beats raw XGBoost and the tokens-from-scratch network.
- **The linear head is below raw XGBoost for every model** (0.021 to 0.070, including the Stage 3 runs), so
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

## Stage 3: two more fixed-vocab pretraining runs

Same config and data as run 2, with `rng.seed` 1 and 2 (run 2 used 42). Each
took about 6 hours 50 minutes on an M5 Pro. Next-token accuracy: 0.851 and
0.848.

| Pretraining run | Mean AP ± SD | Minus raw XGBoost | Minus tokens from scratch | Minus untrained decoder |
|---|---|---|---|---|
| Run 1 (old ids, seed 42) | 0.287 ± 0.025 | +0.241 [+0.216, +0.270] | +0.191 [+0.168, +0.218] | +0.136 [+0.108, +0.165] |
| Fixed ids, seed 2 | 0.219 ± 0.008 | +0.159 [+0.137, +0.182] | +0.108 [+0.090, +0.129] | +0.053 [+0.029, +0.078] |
| Fixed ids, seed 1 | 0.180 ± 0.023 | +0.115 [+0.095, +0.137] | +0.065 [+0.048, +0.083] | +0.010 [−0.015, +0.034] |
| Fixed ids, seed 42 (run 2) | 0.157 ± 0.017 | +0.086 [+0.071, +0.101] | +0.035 [+0.024, +0.048] | −0.020 [−0.043, +0.005] |

Run 1 minus each fixed-vocab run: +0.156 [+0.132, +0.182] (seed 42), +0.126
[+0.101, +0.153] (seed 1), +0.083 [+0.057, +0.111] (seed 2).

### Against the decision rules

| Rule | Verdict |
|---|---|
| Embeddings beat raw features (all three fixed-vocab runs beat raw XGBoost) | **Shown** |
| Pretraining helps (all three fixed-vocab runs beat tokens from scratch) | **Shown as written**, but see below |
| The token id fix changed embedding quality (arms' ranges don't overlap, three runs each) | **Not shown**: the old-vocab arm has one run |

The "pretraining helps" rule was fixed before the untrained-decoder result was
known. Against that stricter baseline, one fixed-vocab run of three is clearly
better, and two are indistinguishable from it. The fair reading is that the
decoder's structure accounts for most of the gain over raw features, and
pretraining adds to it in some runs and not in others.

## What is still open

- **Why run 1 is best.** It beats all three fixed-vocab runs, so the gap is
  larger than the seed-to-seed spread seen so far (0.157 to 0.219). The cause
  could be the old ids or an unusually good run. Two more old-vocab runs from
  commit `148aa2d` (about 14 hours) would test this.
- **Why pretraining helps only sometimes.** Next-token accuracy is the same in
  every run (0.848 to 0.854) and does not predict embedding quality.

## Limits

- All data is synthetic TabFormer.
- Each embedding sees one transaction, not the card's history.
- The untrained decoder is one random initialisation (seed 0).
- Three fixed-vocab runs and one old-vocab run: only large effects are detectable.
- The checkpoint curve uses 5 head seeds; the Stage 1 table uses 10.

## Reproduce

```bash
S=scripts/settle_embeddings.py
.venv/bin/python $S random-init --out data/embeddings_full/random_model
.venv/bin/python $S embed --name run1 --model models/decoder-mac-3k --old-vocab
.venv/bin/python $S embed --name run2 --model models/decoder-mac-3k-fixed
.venv/bin/python $S embed --name shipped --model models/decoder-foundation-model --old-vocab
.venv/bin/python $S embed --name random --model data/embeddings_full/random_model
.venv/bin/python $S heads --tokens --names run1 run2 shipped random run2_seed1 run2_seed2 --out docs/results/settle-embedding-result.json
.venv/bin/python $S compare --out docs/results/settle-embedding-result.json
.venv/bin/python scripts/plot_settle.py
```

The Stage 3 models (`run2_seed1`, `run2_seed2`) are not published; train them
with `--rng.seed 1` and `--rng.seed 2` and embed them the same way. The
checkpoint curve needs the saved checkpoints
(`models/*/checkpoints/epoch_0_step_*`), which are not published. Each `embed`
takes 5 to 9 minutes on an M5 Pro.
