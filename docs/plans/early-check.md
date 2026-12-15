# Plan: does the score at step 1,000 predict a good run?

Follows [settle-embedding-result.md](../results/settle-embedding-result.md).
In the four runs with a checkpoint curve, the fraud score at step 1,000 put
the runs in the same order as the score at step 3,000. If that holds, a poor
pretraining seed could be dropped after a third of the training time.

## Question

Does the embeddings-only fraud AP at step 1,000 tell a good run from a poor
one before training ends?

- **Good run:** final MLP-head AP above the untrained decoder (0.171), with
  the paired-bootstrap interval above zero.
- **Poor run:** anything else.

## Stage 1: score what exists (about 15 minutes, no training)

The fixed-id seeds 1 and 2 have step-1,000 checkpoints that were never scored.
Score them (MLP head, 5 seeds), the same as the other curves. With run 1, run 2
and the two old-id seeds, that gives six runs with a step-1,000 score and a
final score.

**Fix the cutoff here, before any new run is scored:** the midpoint between
the lowest step-1,000 score of the good runs and the highest of the poor runs.
If the two groups overlap at step 1,000, stop and report that the check
doesn't work on the runs we have.

## Stage 2: six new fixed-id seeds (about 7 hours each, about 44 hours in all)

Seeds 3 to 8 with the current (fixed) tokenizer, the same config and
data as run 2. Each run trains the full 3,000 steps so that its final score is
known. Scoring takes about 15 minutes per run, between runs.

| Seed | Output folder | Names |
|---|---|---|
| 3 to 8 | `models/decoder-mac-3k-fixed-seed$s` (own `checkpoints/`) | `f${s}_1000` (step 1,000, 5 head seeds), `run2_seed$s` (final, 10 head seeds) |

## Decision rules, fixed in advance

- **The check works:** the Stage 1 cutoff puts every new run in the right
  group (good or poor).
- **The check fails:** two or more new runs land in the wrong group.
- **One wrong:** reported as "not shown".
- Also reported, not used for the verdict: the rank correlation between the
  step-1,000 and final scores over all twelve runs.

## Limits

- Twelve runs, synthetic TabFormer data, one transaction per embedding.
- The cutoff comes from six runs, two of them with the old ids.
- A check that works here saves time only if poor seeds stay common.

## Outputs

- `docs/results/early-check.md`, and the new runs added to
  `docs/results/settle-embedding-result.{md,json}`.
- The new models stay local.
