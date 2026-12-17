# Settling the embedding-heads result

Plan: [docs/plans/settle-embedding-result.md](../plans/settle-embedding-result.md).
All three stages and the old-vocab arm
([plan](../plans/old-vocab-arm.md)) are done.

**Summary:**

- Embeddings with an MLP head beat raw XGBoost for every Mac run (6 of 6).
- All three fixed-vocab runs beat the tokens-from-scratch baseline, which is
  the plan's rule for "pretraining helps".
- That rule was too weak. An untrained decoder also beats tokens-from-scratch,
  and only one of the three fixed-vocab runs beats the untrained decoder.
- Pretraining seed alone moves the score a lot: 0.157 to 0.219 with fixed
  ids, 0.148 to 0.287 with old ids.
- Whether the id fix changed embedding quality is **not shown**. Two more
  old-id runs scored 0.262 (above every fixed-id run) and 0.148 (below every
  fixed-id run). Run 1's 0.287 is the top of a wide seed-to-seed spread, not
  a result the old ids reliably produce.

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
| Run 2 minus untrained | −0.020 [−0.043, +0.004] |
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
  <img src="settle-checkpoint-curve-light.png" alt="Embeddings-only fraud AP by pretraining step. Run 1 rises from 0.16 at step 500 to 0.28 at step 3,000, and old-id seed 2 from 0.13 to 0.25. Run 2 stays between 0.14 and 0.18, around the untrained-decoder line at 0.171. Old-id seed 1 starts at 0.08 and ends at 0.16">
</picture>

MLP head, 5 seeds per checkpoint:

| Step | Run 1 | Run 2 | Old ids, seed 2 | Old ids, seed 1 |
|---|---|---|---|---|
| 500 | 0.162 ± 0.046 | 0.142 ± 0.008 | 0.127 ± 0.018 | 0.085 ± 0.010 |
| 1,000 | 0.219 ± 0.017 | 0.162 ± 0.015 | 0.213 ± 0.018 | 0.107 ± 0.012 |
| 1,500 | 0.228 ± 0.016 | 0.180 ± 0.017 | 0.224 ± 0.032 | 0.107 ± 0.016 |
| 2,000 | 0.271 ± 0.025 | 0.140 ± 0.005 | 0.236 ± 0.010 | 0.147 ± 0.012 |
| 2,500 | 0.294 ± 0.028 | 0.162 ± 0.015 | 0.242 ± 0.031 | 0.142 ± 0.015 |
| 3,000 | 0.276 ± 0.022 | 0.153 ± 0.013 | 0.246 ± 0.026 | 0.155 ± 0.020 |

The two old-id seed columns were added with the
[old-vocab arm](#old-vocab-arm-two-more-runs-with-the-old-token-ids).

- Run 1 rises with pretraining: 0.16 at step 500 to about 0.28 from step 2,000.
- Run 2 is flat, between 0.14 and 0.18, at about the untrained level
  throughout.
- Both runs reach the same next-token accuracy (0.851 and 0.854), so next-token
  accuracy does not predict embedding quality here.
- **Runs split early and keep their order.** By step 1,000 the four curves
  are in two groups: run 1 and old-id seed 2 (0.21 to 0.22), and run 2 and
  old-id seed 1 (0.11 to 0.16). Neither group changes after that. Old-id seed
  1 is never good; it is the weakest run at every step.
  *Later: this did not hold on more seeds.* Fixed-id seed 2 ends good but
  scored below run 2 at step 1,000, so step 1,000 does not reliably predict the
  final result ([`early-check.md`](early-check.md)).
- **At step 500 every run is at or below the untrained decoder** (0.085 to
  0.162, against 0.171). Early pretraining first loses the untrained decoder's
  fraud signal; only some seeds then build more.

## Stage 3: two more fixed-vocab pretraining runs

Same config and data as run 2, with `rng.seed` 1 and 2 (run 2 used 42). Each
took about 6 hours 50 minutes on an M5 Pro. Next-token accuracy: 0.851 and
0.848.

| Pretraining run | Mean AP ± SD | Minus raw XGBoost | Minus tokens from scratch | Minus untrained decoder |
|---|---|---|---|---|
| Run 1 (old ids, seed 42) | 0.287 ± 0.025 | +0.241 [+0.216, +0.270] | +0.191 [+0.168, +0.218] | +0.136 [+0.108, +0.165] |
| Fixed ids, seed 2 | 0.219 ± 0.008 | +0.159 [+0.137, +0.182] | +0.108 [+0.090, +0.129] | +0.053 [+0.029, +0.078] |
| Fixed ids, seed 1 | 0.180 ± 0.023 | +0.115 [+0.095, +0.137] | +0.065 [+0.048, +0.083] | +0.010 [−0.015, +0.034] |
| Fixed ids, seed 42 (run 2) | 0.157 ± 0.017 | +0.086 [+0.071, +0.101] | +0.035 [+0.024, +0.048] | −0.020 [−0.043, +0.004] |

Run 1 minus each fixed-vocab run: +0.156 [+0.132, +0.182] (seed 42), +0.126
[+0.101, +0.153] (seed 1), +0.083 [+0.057, +0.111] (seed 2).

### Against the decision rules

| Rule | Verdict |
|---|---|
| Embeddings beat raw features (all three fixed-vocab runs beat raw XGBoost) | **Shown** |
| Pretraining helps (all three fixed-vocab runs beat tokens from scratch) | **Shown as written**, but see below |
| The token id fix changed embedding quality (arms' ranges don't overlap, three runs each) | **Not shown**: the ranges overlap (old ids 0.148 to 0.287, fixed ids 0.157 to 0.219; see the old-vocab arm below) |

The "pretraining helps" rule was fixed before the untrained-decoder result was
known. Against that stricter baseline, one fixed-vocab run of three is clearly
better, and two are indistinguishable from it. The fair reading is that the
decoder's structure accounts for most of the gain over raw features, and
pretraining adds to it in some runs and not in others.

## Old-vocab arm: two more runs with the old token ids

Plan: [old-vocab-arm.md](../plans/old-vocab-arm.md). Run 1's setup (commit
`148aa2d`, where `MONTH_12` and `CARD_0` share id 2179) with `rng.seed` 1 and
2. Before training, 20 steps with seed 42 reproduced run 1's losses exactly
(8.9268, 7.0970, 6.3679 at steps 1, 10, 20). Each run took about 6 hours 50
minutes on an M5 Pro. Final validation loss 0.492 and 0.494 (run 1: 0.484);
next-token accuracy 0.848 and 0.847.

| Pretraining run | Mean AP ± SD | Minus raw XGBoost | Minus tokens from scratch | Minus untrained decoder |
|---|---|---|---|---|
| Old ids, seed 42 (run 1) | 0.287 ± 0.025 | +0.241 [+0.216, +0.270] | +0.191 [+0.168, +0.218] | +0.136 [+0.108, +0.165] |
| Old ids, seed 2 | 0.262 ± 0.029 | +0.208 [+0.184, +0.233] | +0.157 [+0.137, +0.178] | +0.102 [+0.077, +0.131] |
| Old ids, seed 1 | 0.148 ± 0.018 | +0.078 [+0.063, +0.096] | +0.028 [+0.015, +0.042] | −0.028 [−0.051, −0.005] |
| Fixed ids, seed 2 | 0.219 ± 0.008 | +0.159 [+0.137, +0.182] | +0.108 [+0.090, +0.129] | +0.053 [+0.029, +0.078] |
| Fixed ids, seed 1 | 0.180 ± 0.023 | +0.115 [+0.095, +0.137] | +0.065 [+0.048, +0.083] | +0.010 [−0.015, +0.034] |
| Fixed ids, seed 42 (run 2) | 0.157 ± 0.017 | +0.086 [+0.071, +0.101] | +0.035 [+0.024, +0.048] | −0.020 [−0.043, +0.004] |

Within the old-id arm: run 1 minus seed 1 +0.163 [+0.138, +0.190], run 1
minus seed 2 +0.034 [+0.008, +0.060], seed 2 minus seed 1 +0.130 [+0.108,
+0.152]. Across arms: old seed 2 minus fixed seed 2 +0.049 [+0.025, +0.072];
fixed seed 1 minus old seed 1 +0.037 [+0.017, +0.057].

- **The verdict, by the rule fixed in advance, is "not shown".** One new run
  is above the fixed-id range (0.157 to 0.219) and one is below it.
- **Arm means differ, but the ranges overlap completely.** Old ids: 0.148 to
  0.287 (mean 0.232). Fixed ids: 0.157 to 0.219 (mean 0.185). The old-id range
  contains the fixed-id range.
- **Seed matters more than the ids.** The gap between two old-id seeds (0.130)
  is larger than the gap between the arm means (0.047).
- **Pretraining beats an untrained decoder in three of six runs.** Two are
  indistinguishable from it, and old-id seed 1 is below it.
- **Training loss doesn't predict any of it.** All six runs end with
  next-token accuracy 0.847 to 0.854.

## What is still open

- **Whether the old ids matter.** Three runs per arm can't separate a
  difference of about 0.05 in mean AP from seed noise this large. Settling it
  would take many more runs per arm (each about 7 hours).
- **Why pretraining helps only sometimes.** Next-token accuracy is the same in
  every run (0.847 to 0.854) and does not predict embedding quality. Something
  in the seed (initial weights or data order) decides whether the embeddings
  carry fraud signal, and it shows by step 1,000.
- **Whether step 1,000 is a usable early check.** In all four runs with a
  checkpoint curve, the score at step 1,000 put the runs in the same order as
  the score at step 3,000. Four runs aren't enough to rely on it, but if it
  holds, a poor seed could be dropped after a third of the training time.
  **Tested: it doesn't hold.** Fixed-id seed 2 scores 0.140 at step 1,000
  and ends good; run 2 scores 0.162 and ends poor. See
  [early-check.md](early-check.md).

## Limits

- All data is synthetic TabFormer.
- Each embedding sees one transaction, not the card's history.
- The untrained decoder is one random initialisation (seed 0).
- Three runs per arm: only large effects are detectable.
- The two new old-id models are in the repo as `models/decoder-mac-3k-seed1`
  and `-seed2` (added later); their training checkpoints are not.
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

Old-vocab arm (training commands in [old-vocab-arm.md](../plans/old-vocab-arm.md)):

```bash
for s in 1 2; do
  .venv/bin/python $S embed --name run1_seed$s --model models/decoder-mac-3k-seed$s --old-vocab
done
.venv/bin/python $S heads --tokens --names run1 run2 shipped random run2_seed1 run2_seed2 run1_seed1 run1_seed2 --out docs/results/settle-embedding-result.json
.venv/bin/python $S compare --out docs/results/settle-embedding-result.json
.venv/bin/python $S pairs --out docs/results/settle-embedding-result.json \
  run1_seed1-random run1_seed2-random run1-run1_seed1 run1-run1_seed2 run1_seed2-run1_seed1 \
  run1_seed2-run2_seed2 run2_seed1-run1_seed1
# checkpoint curves for the two old-id runs (5 head seeds each)
for s in 1 2; do for st in 500 1000 1500 2000 2500 3000; do
  .venv/bin/python $S embed --name o${s}_$st --model models/decoder-mac-3k-seed$s/checkpoints/epoch_0_step_$st --old-vocab
  .venv/bin/python $S heads --names o${s}_$st --seeds 5 --no-preds --out docs/results/settle-checkpoints.json
done; done
.venv/bin/python scripts/plot_settle.py
```

The Stage 3 models are `models/decoder-mac-3k-fixed-seed1` and `-seed2`
(`embed --name run2_seed1` and `run2_seed2`, no `--old-vocab`). The
checkpoint curve needs the saved checkpoints
(`models/*/checkpoints/epoch_0_step_*`), which are not published. Each `embed`
takes 5 to 9 minutes on an M5 Pro.
