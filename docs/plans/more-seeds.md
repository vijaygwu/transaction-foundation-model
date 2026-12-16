# Plan: three more fixed-id seeds

## Why
Good runs are 3 of 6 so far, a shaky base for the "1 in 8 chance that 3 seeds
are all poor" figure in `seed-ensemble.md`. More seeds firm up that rate and
let the averaging test run on 6 fixed-id runs instead of 3.

## Runs
Fixed ids (current `main`), run 2's config, 3,000 steps, checkpoints every 500,
training seeds 3, 4 and 5, one after another (parallel gives no speedup on one GPU).
About 6 h 50 m each, about 21 h in all. Outputs: `models/decoder-mac-3k-fixed-seed{3,4,5}`
(local only, not committed). Logs: `logs/train_mac_3k_fixed_seed{3,4,5}.log`.

## Scoring
For each new run: `settle_embeddings.py embed`, then `heads` (MLP and linear,
10 seeds), then `pairs` against `random`. Same rules as `settle-embedding-result.md`:
- **Good:** MLP minus random has a 95% interval above zero.
- **Poor:** the interval includes or is below zero.

## What gets reported
- The good-run rate over all 9 runs, with a 95% interval (Wilson), and the
  resulting chance that 3 seeds are all poor.
- Averaging all six fixed-id runs (`combine --how avg`), and every 3-run subset of
  them: mean, worst and best ensemble AP, and how often a 3-run average beats the
  untrained decoder (paired bootstrap interval above zero).
- README and `seed-ensemble.md` updated with the new numbers.
