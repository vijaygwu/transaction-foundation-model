# Plan: how solid is the untrained-decoder baseline?

## Why

Every "good run" verdict on Test B compares a trained run with one untrained
decoder: a single random initialisation (seed 0), scored by 10 MLP heads
(seed-averaged AP 0.190). Two caveats in the README rest on that:

1. The untrained decoder's own spread across initialisations is unmeasured. If
   it varies a lot, the 4-of-9 good-run count could move.
2. A 3-run average combines 30 heads (3 decoders x 10 heads) against the
   untrained decoder's 10, so part of the averaging gain may be ensemble size.

## What to run

1. **Two more untrained decoders.** Add `--seed` to `settle_embeddings.py
   random-init` (default 0, so the existing model is unchanged). Make seeds 1
   and 2, embed them as `random_s1` and `random_s2`, and score both with 10
   heads, as for every other model.
2. **A 30-head untrained baseline, same initialisation.** Link
   `random30_{train,val,test}.npy` to the seed-0 embeddings and score it with
   `heads --seeds 30` (head seeds 0 to 29). This separates head count from
   initialisation.
3. **A matched baseline for 3-run averages.** Average the MLP predictions of
   the three untrained decoders (`random3_avg`: 3 decoders x 10 heads, the same
   shape as a 3-run average).

Results go to a new `docs/results/untrained-baseline.json`, so the committed
files are not touched. `pred_random_*.npy` are not overwritten.

## Report (`scripts/untrained_baseline_report.py`)

- Seed-averaged AP of the three untrained decoders, and their pairwise paired
  differences.
- For each of the 9 Mac runs: minus each untrained draw, good or not, and the
  good-run count under each draw. A run counts as robustly good if it beats
  all three.
- 30 heads against 10 on seed 0: how much head count alone adds.
- The 20 three-run fixed-id averages against `random3_avg` instead of seed 0's
  10 heads: how many still beat it.

## Decision rules

- If the three untrained draws differ by less than about 0.02 seed-averaged AP
  and the good-run count is the same under each, the baseline caveat shrinks to
  a sentence; otherwise the README reports the range of good-run counts.
- If most of the 18 of 20 sets stop beating `random3_avg`, the README says the
  averaging gain is mostly ensemble size; if most still beat it, the "may"
  caveat is replaced by the measured number.

## Cost

About 2 hours on the M5 Pro: two random inits (seconds), two embeddings (5 to
9 min each), heads for two 10-head models and one 30-head model (about 40 min),
the report (a few minutes). About 3 GB more disk in `data/embeddings_full/`.

## Limits

Three initialisations are still few. All data is synthetic TabFormer.
