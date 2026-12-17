# Reproducing the results

How to rerun the evaluations behind the [README](../README.md)'s results. All
commands run from the repo root.

| Goal | Steps | Time | Output |
|---|---|---|---|
| Test A and its follow-ups | Steps 1 to 3, just below | About 4 hours | `results-mine/embedding-robustness.json`, `results-mine/history-embeddings.json`, `results-mine/full-split-evaluation.json` |
| Test B for the first six models | [Test B](#test-b-the-neural-network-head-test) | About 1.75 hours, with its prerequisites and the combining block | `results-mine/settle-embedding-result.json`, `results-mine/seed-ensemble.json` |
| The other five runs and seed averaging | [The five extra runs](#the-five-extra-runs-and-seed-averaging) | About 1 hour with the committed models; about 35 more hours to retrain them | `results-mine/more-seeds.json` |
| Two more untrained decoders and their average | [`untrained-baseline.md`](results/untrained-baseline.md#reproduce), after the block above | About 1.5 hours | `results-mine/untrained-baseline.json` |

Runs go by these names in commands and JSON files:

| README row | Name |
|---|---|
| Run 1, old-id seeds 1 and 2 | `run1`, `run1_seed1`, `run1_seed2` |
| Run 2, fixed seeds 1 to 5 | `run2`, `run2_seed1` to `run2_seed5` |
| Untrained decoder, tokens with no decoder, shipped model, raw features | `random`, `tokens_scratch`, `shipped`, `raw` |

Before you start:

- Run notebooks 01 and 02, for the data splits and the tokenizer. Notebook 04
  isn't needed: the scripts extract their own embeddings.
- Run `git lfs pull` to get the models, or train your own.
- Checkpoints trained before the fix (NVIDIA's shipped one and run 1) need
  `--old-vocab`.
- Free disk space, on top of the quickstart's 15 GB: about 15 GB for steps 1
  to 3, about 1.5 GB per model embedded for Test B (about 30 GB for every run
  and combination), and about 1.5 GB per checkpoint for the checkpoint curve
  (about 36 GB for all 24).

The steps below take about 4 hours on an M5 Pro, most of it the two
history-embedding extractions. They write to a new folder, `results-mine/`;
compare its JSON files with the committed ones in `docs/results/`. Don't point
`--out` at the committed files: `eval_full.py evaluate` and `settle_embeddings.py
heads` skip every entry already in their output file, so they would reproduce
nothing (and the later steps would fail on missing prediction files).
Only the JSON files go to `results-mine/`. Embeddings, caches and predictions
go under `data/`: `data/embeddings_*` and `data/history_cache/` (steps 1 to 3),
and `data/embeddings_full/` and `data/full_eval/` (Test B). A rerun replaces
what an earlier run wrote there; rerunning step 1 also replaces
`data/embeddings_run1`, which Test B reuses.

**What a matching rerun looks like.** Reruns are not guaranteed bit-identical:
the heads train on the Mac GPU, and XGBoost depends on its seed and draws
different random numbers on CPU than on GPU (see the README's
[Known issues](../README.md#known-issues)). Retraining the heads on the same
embeddings, measured once for fixed seed 2 and the untrained decoder, moved the
per-seed mean AP by 0.001 at most and the seed-averaged AP by up to 0.005
(the untrained decoder: 0.190 to 0.195). How far re-extracting embeddings or
retraining a decoder moves them has not been measured. Check the verdicts first
(which runs beat the untrained decoder, and the signs of the intervals), then
the APs.

```bash
# Run every block in this file in one shell: later blocks reuse $PY, $R, $S, $J, $E and $M.
PY=.venv/bin/python; R=results-mine; mkdir -p $R

# 1. Ten-seed evaluation of single-transaction embeddings
#    extract: ~4 min per model; evaluate: ~35 min
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-foundation-model --out data/embeddings_shipped --old-vocab
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-mac-3k --out data/embeddings_run1 --old-vocab
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-mac-3k-fixed --out data/embeddings_run2
$PY scripts/eval_embedding_robustness.py evaluate \
  --embed shipped=data/embeddings_shipped run1=data/embeddings_run1 run2=data/embeddings_run2 \
  --out $R/embedding-robustness.json

# 2. Embeddings with card history
#    timeline: a few minutes; embed: ~80 min per model; eval_history: ~20 min
$PY scripts/extract_history_embeddings.py timeline
$PY scripts/extract_history_embeddings.py embed --model models/decoder-mac-3k --out data/embeddings_hist_run1 --old-vocab
$PY scripts/extract_history_embeddings.py embed --model models/decoder-mac-3k-fixed --out data/embeddings_hist_run2
$PY scripts/eval_history.py --embed run1=data/embeddings_hist_run1 run2=data/embeddings_hist_run2 \
  --out $R/history-embeddings.json

# 3. Every validation and test fraud (needs step 2's timeline): a few minutes
$PY scripts/eval_full.py sample
$PY scripts/eval_full.py evaluate --cells raw raw_hist --out $R/full-split-evaluation.json
```

## Test B, the neural-network head test

Most findings rest on Test B. You don't need step 2's history embeddings or
`eval_history` for it, only these, about 15 minutes in all:

- step 1's `extract` for run 1, which writes `data/embeddings_run1`; its rows
  and labels are reused, so keep that folder name;
- step 2's `timeline`;
- step 3's `sample`, and `evaluate`, which writes the raw-feature predictions
  that `compare` reads (`--cells raw` is enough:
  `$PY scripts/eval_full.py evaluate --cells raw --out $R/full-split-evaluation.json`).

Then the block below takes about 1 to 1.3 hours: six embeddings at 5 to 9
minutes each, then about 25 minutes for the heads and comparisons. It
reproduces the rows for run 1, run 2, fixed seeds 1 and 2, the shipped model
and the untrained decoder in the
[Test B table](../README.md#do-the-embeddings-help-with-fraud), with their comparisons
against the untrained decoder, raw features and tokens with no decoder:

```bash
S=scripts/settle_embeddings.py; J=$R/settle-embedding-result.json
$PY $S random-init --out data/embeddings_full/random_model
$PY $S embed --name random --model data/embeddings_full/random_model
$PY $S embed --name run1 --model models/decoder-mac-3k --old-vocab
$PY $S embed --name run2 --model models/decoder-mac-3k-fixed
$PY $S embed --name run2_seed1 --model models/decoder-mac-3k-fixed-seed1
$PY $S embed --name run2_seed2 --model models/decoder-mac-3k-fixed-seed2
$PY $S embed --name shipped --model models/decoder-foundation-model --old-vocab
$PY $S heads --tokens --names run1 run2 shipped random run2_seed1 run2_seed2 --out $J
$PY $S compare --out $J                        # against raw XGBoost and tokens, no decoder
$PY $S pairs --out $J run2_seed2-random run2_seed1-random run2-random run1-random shipped-random
```

Combining the fixed-id runs in the repo (0.236 joined, 0.231 averaged;
[`seed-ensemble.md`](results/seed-ensemble.md)) reuses those embeddings, in
about 15 minutes. This gives 6 of `seed-ensemble.json`'s 9 heads and 10 of its
14 comparisons; the rest need the old-id runs (next section).

```bash
E=$R/seed-ensemble.json
$PY $S combine --name fix3_cat --from run2 run2_seed1 run2_seed2 --how cat --out $E
$PY $S combine --name fixpoor_cat --from run2 run2_seed1 --how cat --out $E
$PY $S heads --names fix3_cat fixpoor_cat --out $E
$PY $S combine --name fix3_avg --from run2 run2_seed1 run2_seed2 --how avg --out $E
$PY $S combine --name fixpoor_avg --from run2 run2_seed1 --how avg --out $E
$PY $S pairs --out $E fix3_cat-random fix3_cat-run2_seed2 fix3_cat-run2_seed1 fix3_cat-run2 \
  fixpoor_cat-random fixpoor_cat-run2_seed1 fix3_avg-random fix3_avg-run2_seed2 \
  fixpoor_avg-random fix3_cat-fix3_avg
```

## The five extra runs, and seed averaging

The other five Test B rows, and the seed-averaging numbers (4 of 9 good, 18 of
20 sets, 0.244), need five more models. All five are in the repo (`git lfs
pull`), so you can skip to the block below. To retrain them instead, about 35
hours:

- **Old-id seeds 1 and 2:** run `mkdir -p logs` first (the plan writes its
  logs there, and the folder isn't tracked). Then train from a worktree at
  commit `148aa2d` (your
  clone must include that commit), as in
  [`docs/plans/old-vocab-arm.md`](plans/old-vocab-arm.md), into
  `models/decoder-mac-3k-seed1` and `-seed2`. The plan's commands run the old
  trainer from the worktree but give absolute paths (`$REPO`) for the config,
  notebook 02's corpus and the output folders, so the models land in your main
  checkout's `models/`. It checks the setup against
  run 1's log, which isn't tracked: with seed 42 the training loss should be
  8.9268 at step 1, 7.0970 at step 10 and 6.3679 at step 20.
- **Fixed seeds 3, 4 and 5:** train from the current code with the command in
  [Train a full model](../README.md#train-a-full-model), `--rng.seed 3` (4, 5) and
  `--output_dir models/decoder-mac-3k-fixed-seed3` and
  `--checkpoint.checkpoint_dir models/decoder-mac-3k-fixed-seed3/checkpoints`
  (and so on), so each run keeps its own checkpoints. To check the setup, the
  training loss at steps 1, 10 and 20 was 8.8590, 7.3017 and 6.2690 for seed
  3, 8.8611, 7.3887 and 6.4994 for seed 4, and 8.8351, 7.3295 and 6.3842 for
  seed 5; final metrics are in [`training.md`](results/training.md).

Then, after the block above (which leaves the untrained decoder's predictions
in place):

```bash
PY=.venv/bin/python; R=results-mine; S=scripts/settle_embeddings.py   # in case this is a new shell
J=$R/settle-embedding-result.json; E=$R/seed-ensemble.json
for s in 1 2; do $PY $S embed --name run1_seed$s --model models/decoder-mac-3k-seed$s --old-vocab; done
for s in 3 4 5; do $PY $S embed --name run2_seed$s --model models/decoder-mac-3k-fixed-seed$s; done
$PY $S heads --names run1_seed1 run1_seed2 --out $J
$PY $S compare --out $J                        # adds the two old-id seeds' baseline comparisons
$PY $S pairs --out $J run1_seed1-random run1_seed2-random \
  run1-run2 run1-run2_seed1 run1-run2_seed2 run2_seed2-run2 run2_seed2-run2_seed1 run2_seed1-run2 \
  run1-run1_seed1 run1-run1_seed2 run1_seed2-run1_seed1 run1_seed2-run2_seed2 run2_seed1-run1_seed1

M=$R/more-seeds.json
$PY $S heads --names run2_seed3 run2_seed4 run2_seed5 --out $M
$PY $S compare --out $M
$PY $S pairs --out $M run2_seed3-random run2_seed4-random run2_seed5-random run2_seed3-run2_seed2
$PY scripts/more_seeds_report.py --out $M     # needs all nine runs' predictions: rates, 20 sets, all six

# the rest of seed-ensemble.json: all six original runs combined
$PY $S combine --name all6_cat --from run1 run1_seed1 run1_seed2 run2 run2_seed1 run2_seed2 --how cat --out $E
$PY $S heads --names all6_cat --out $E
$PY $S combine --name all6_avg --from run1 run1_seed1 run1_seed2 run2 run2_seed1 run2_seed2 --how avg --out $E
$PY $S pairs --out $E all6_cat-random all6_cat-run1 all6_avg-random all6_avg-run1
```

That gives all 18 between-head comparisons in
[`settle-embedding-result.json`](results/settle-embedding-result.json). The
write-ups list the same commands, but write to the committed JSON files; use
these instead.

## Other notes

Step 3 stops at the raw and raw + history comparison on purpose. The plan
required history features to beat raw features before any embedding was scored
on the new rows, and they didn't, so the embedding steps
(`eval_full.py embed-single` and `embed-hist`) were never run.

The geometry and probe studies reuse Test B's embeddings; their commands are in
each write-up and plan.

The per-checkpoint curve and the early check need each run's intermediate
checkpoints, which aren't published (about 650 MB per run). The training
commands above save one every 500 steps: the README's
[training command](../README.md#train-a-full-model) for fixed-id runs, and
[`old-vocab-arm.md`](plans/old-vocab-arm.md) at commit `148aa2d` for run 1 and
old-id seeds 1 and 2. Run 1, run 2 and fixed seeds 1 and 2 are in the repo
without their checkpoints, so retrain them into new folders, which leaves the
shipped models alone:

- **Run 1:** as for the old-id seeds in
  [`old-vocab-arm.md`](plans/old-vocab-arm.md), at commit `148aa2d`, with
  `--rng.seed 42`, `--output_dir $REPO/models/retrain-run1` and
  `--checkpoint.checkpoint_dir $REPO/models/retrain-run1/checkpoints`.
- **Run 2 and fixed seeds 1 and 2:** the README's
  [training command](../README.md#train-a-full-model) with `--rng.seed 42`, `1`
  or `2`, `--output_dir models/retrain-run2` (or `retrain-fixed-seed1`,
  `retrain-fixed-seed2`) and `--checkpoint.checkpoint_dir` set to that folder
  plus `/checkpoints`.

Then, with 5 head seeds per checkpoint (about 10 minutes each):

```bash
PY=.venv/bin/python; R=results-mine; S=scripts/settle_embeddings.py   # in case this is a new shell
C=$R/settle-checkpoints.json
ck() { $PY $S embed --name $1 --model $2 $3; $PY $S heads --names $1 --seeds 5 --no-preds --out $C; }
for st in 500 1000 1500 2000 2500; do
  ck r1_$st models/retrain-run1/checkpoints/epoch_0_step_$st --old-vocab
  ck r2_$st models/retrain-run2/checkpoints/epoch_0_step_$st
done
for s in 1 2; do for st in 500 1000 1500 2000 2500 3000; do
  ck o${s}_$st models/decoder-mac-3k-seed$s/checkpoints/epoch_0_step_$st --old-vocab
done; ck f${s}_1000 models/retrain-fixed-seed$s/checkpoints/epoch_0_step_1000; done
$PY $S heads --names run1 run2 --seeds 5 --no-preds --out $C   # step 3,000 of runs 1 and 2
```

The step-3,000 points for runs 1 and 2 are the shipped models, not the
retrains, so those two curves join two trainings with the same settings.

`scripts/plot_settle.py` draws the curve and the README's fraud chart from the
committed JSON files in `docs/results/`, not from `results-mine/`.

Each script's docstring lists its other options. The plans behind each
evaluation are in [`docs/plans/`](plans/).

