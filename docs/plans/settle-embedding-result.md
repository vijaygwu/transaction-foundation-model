# Plan: settle whether pretrained embeddings beat raw features

## What is unsettled

`docs/results/embedding-heads.md` found that a small neural network (MLP) on
Mac run 1's embeddings scores test AP 0.173, above XGBoost on raw features
(0.114). Run 2 scores 0.096. Three things could explain the result, and the
current data can't separate them:

1. **Evaluation noise.** The test sample has 112 frauds.
2. **Pretraining luck.** There is one pretraining run per setting. Run 1 and
   run 2 differ by the token id fix *and* by training randomness.
3. **An unfair baseline.** The embeddings got a neural network; the raw
   features got XGBoost. The gain may come from the network, not from
   pretraining.

## Questions, in order

- **Q1.** Does run 1's lead survive a test set with 24× more frauds?
- **Q2.** Does pretraining add anything over the same network trained on the
  same tokens from scratch?
- **Q3.** Is the run 1 vs run 2 gap bigger than the wobble between checkpoints
  of a single run?
- **Q4.** Does the result hold across pretraining seeds?

Q1–Q3 use models that already exist and take about 2 hours in total. Q4 needs
new 7-hour training runs, and is only worth it if Q1 and Q2 pass.

## Stage 1: bigger test set and fair baselines (about 45 minutes)

- **Rows:** the full-split rows from `scripts/eval_full.py sample`: every
  validation and test fraud (2,109 and 2,724) plus 10% of legitimate rows
  weighted ×10. Metric: weighted test AP.
- **Embeddings:** `eval_full.py embed-single` for the shipped model, run 1 and
  run 2 (about 2 minutes each).
- **Heads:** the linear and MLP heads from `eval_embedding_heads.py`, 10 seeds,
  extended to take row weights for validation and test.
- **Baselines:**
  - **Raw XGBoost** on the same rows (already measured: 0.074 ± 0.014).
  - **Untrained decoder:** embeddings from the same architecture with random
    weights, scored by the same MLP. This shows what the architecture gives
    without any training.
  - **Tokens from scratch:** an MLP with a learned embedding table over the
    same 12 field tokens, trained only on the fraud labels. This is the fair
    "no pretraining" baseline: same inputs, same kind of model.

## Stage 2: checkpoint curve (about 1 hour)

Both runs saved a checkpoint every 500 steps (6 each). Extract embeddings from
all 12 and score each with the MLP head (5 seeds). Plot test AP against
training step for both runs.

- If AP moves between neighbouring checkpoints by as much as the run 1 vs
  run 2 gap, the gap is training wobble and the token id fix is not implicated.
- If run 1 sits above run 2 at every step, the fix (or the seed) matters and
  Stage 3 needs both arms.

## Gate before Stage 3

Go on only if, on the full-split rows, the MLP on the better Mac run beats
**both** raw XGBoost and the tokens-from-scratch baseline, with paired bootstrap
intervals above zero. If not, stop and report that the earlier result was
evaluation noise or a baseline effect.

## Stage 3: more pretraining seeds (14 to 28 hours of training)

- **Fixed-vocab arm first:** two more runs with `rng.seed` 1 and 2, giving
  three with run 2. About 14 hours, run overnight one after the other. The Mac
  GPU can't train two at once without halving the speed of each.
- **Old-vocab arm, only if Stage 2 leaves the fix in question:** two more runs
  from a worktree at commit `148aa2d` with its own corpus. Another 14 hours.
- Each new model goes through Stage 1's embedding extraction and heads.

## Decision rules, fixed in advance

- **Primary metric:** full-split weighted test AP of the MLP head, averaged
  over 10 head seeds, one number per pretraining run.
- **"Pretraining helps":** all three fixed-vocab runs beat the
  tokens-from-scratch baseline, each with a paired bootstrap interval above
  zero.
- **"Embeddings beat raw features":** the same test against raw XGBoost.
- **"The token id fix changed embedding quality":** the two arms' ranges don't
  overlap (three runs each). With three runs per arm only a large effect is
  detectable, and the write-up will say so.
- Anything else is reported as "not shown".

## Limits that remain

- All data is synthetic TabFormer; nothing here speaks to real transactions.
- Each embedding still sees one transaction, not the card's history.
- The transformer version of the test, fine-tuning the decoder on fraud labels
  over card history, is out of scope.

## Outputs

- `scripts/eval_embedding_heads.py` extended (row weights, baselines,
  checkpoint sweep)
- `docs/results/settle-embedding-result.{md,json}`, with the checkpoint curve
- README results section updated to match whatever the outcome is
