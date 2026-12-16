# Does the score at step 1,000 predict a good run?

Plan: [docs/plans/early-check.md](../plans/early-check.md).

**Result: no, on the runs we have.** The plan's Stage 1 found that good and
poor runs overlap at step 1,000, so by its own rule no cutoff was set and the
six new seeds (about 44 hours) were not trained.

## Stage 1: the six existing runs

Step 1,000: MLP head, 5 seeds. Final: MLP head, 10 seeds. "Good" means the
final score beats the untrained decoder (0.171) with the paired-bootstrap
interval above zero
([settle-embedding-result.md](settle-embedding-result.md)).

| Run | AP at step 1,000 | Final AP | Final minus untrained | Group |
|---|---|---|---|---|
| Old ids, seed 42 (run 1) | 0.219 ± 0.017 | 0.287 | +0.136 [+0.108, +0.165] | Good |
| Old ids, seed 2 | 0.213 ± 0.018 | 0.262 | +0.102 [+0.077, +0.131] | Good |
| Fixed ids, seed 42 (run 2) | 0.162 ± 0.015 | 0.157 | −0.020 [−0.043, +0.004] | Poor |
| Fixed ids, seed 2 | 0.140 ± 0.008 | 0.219 | +0.053 [+0.029, +0.078] | Good |
| Fixed ids, seed 1 | 0.132 ± 0.011 | 0.180 | +0.010 [−0.015, +0.034] | Poor |
| Old ids, seed 1 | 0.107 ± 0.012 | 0.148 | −0.028 [−0.051, −0.005] | Poor |

- **The groups overlap.** The lowest good run at step 1,000 (fixed seed 2,
  0.140) is below the highest poor run (run 2, 0.162). No cutoff sorts all six.
- **Fixed seed 2 is a late riser.** It is fourth of six at step 1,000 and the
  best fixed-id run at the end (0.140 to 0.219).
- **The very best runs do show early.** Both runs above 0.2 at step 1,000
  ended good, but a "keep above 0.2" rule would have dropped fixed seed 2.
- Rank correlation between step 1,000 and final: Spearman 0.83 over six runs.
  The order is roughly kept, but not well enough to sort good from poor.

The earlier observation that step 1,000 kept the final order held for four
runs that happened to be well separated. The two fixed-id seeds added here
break it.

## What this means

- Training all 3,000 steps is still needed to know whether a seed gives good
  fraud embeddings.
- A later check (step 1,500 or 2,000) might work, but with these runs it would
  save only a quarter to a half of a run, and it would need its own test.

## Reproduce

```bash
S=scripts/settle_embeddings.py
for s in 1 2; do
  .venv/bin/python $S embed --name f${s}_1000 --model models/decoder-mac-3k-fixed-seed$s/checkpoints/epoch_0_step_1000
  .venv/bin/python $S heads --names f${s}_1000 --seeds 5 --no-preds --out docs/results/settle-checkpoints.json
done
```
