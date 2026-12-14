# Plan: old-vocab arm (two more pretraining runs with the old token ids)

This is the last open step of
[settle-embedding-result.md](settle-embedding-result.md). Results so far:
[docs/results/settle-embedding-result.md](../results/settle-embedding-result.md).

## Question

Run 1 (old token ids) gives better fraud embeddings than all three fixed-id
runs: 0.287 against 0.157, 0.180 and 0.219. Is that because of the old ids, or
was run 1 an unusually good run?

## What "old ids" means

Before commit `730d4ca`, `MONTH_12` and `CARD_0` shared token id 2179. The fix
changed only the 12 month ids. Nothing else differs between the arms:

- The trainer, data loader and config are identical at `148aa2d` (the last
  commit before the fix) and today.
- The training corpus is text tokens (`MONTH_09 CARD_0 ...`), turned into ids
  when the trainer loads it. The same corpus files serve both arms; notebook 02
  does not need to be re-run.

## Runs

Two runs with the old ids, `rng.seed` 1 and 2, the same seeds as the new
fixed-id runs. With run 1 (seed 42) that makes three per arm.

| Run | Seed | Output folder | Embedding name |
|---|---|---|---|
| Old ids, seed 1 | 1 | `models/decoder-mac-3k-seed1` | `run1_seed1` |
| Old ids, seed 2 | 2 | `models/decoder-mac-3k-seed2` | `run1_seed2` |

Each takes about 6 hours 50 minutes on the M5 Pro, one after the other: about
14 hours in all. Keep the Mac on power with the lid open.

## Steps

### 1. Worktree with the old tokenizer

```bash
REPO=$PWD
git worktree add ../tfm-old-vocab 148aa2d
```

The trainer imports `src/` from its own checkout, so running the worktree's
copy of the script uses the old ids. Python comes from the main checkout's
`.venv`.

### 2. Check the setup before spending 14 hours

- **Old ids are in effect:** in the worktree, the tokenizer gives `MONTH_12`
  and `CARD_0` the same id (2179).
- **The setup reproduces run 1:** train 20 steps with seed 42 into a scratch
  folder. The losses at steps 1, 10 and 20 must match `logs/train_mac_3k.log`
  (about 3 minutes). If they don't, stop and find out why.

### 3. Train

```bash
for s in 1 2; do
  caffeinate -i $REPO/.venv/bin/python ../tfm-old-vocab/scripts/train_decoder_model_mac.py \
    -c $REPO/configs/pretrain_financial_decoder.yaml \
    --dataset.data_path $REPO/data/decoder_corpus/train_corpus.txt \
    --validation_dataset.data_path $REPO/data/decoder_corpus/val_corpus.txt \
    --step_scheduler.max_steps 3000 --step_scheduler.val_every_steps 250 \
    --step_scheduler.ckpt_every_steps 500 --val_batches 32 --log_every 10 \
    --rng.seed $s \
    --checkpoint.checkpoint_dir $REPO/models/decoder-mac-3k-seed$s/checkpoints \
    --output_dir $REPO/models/decoder-mac-3k-seed$s \
    > $REPO/logs/train_mac_3k_seed$s.log 2>&1
done
```

`--checkpoint.checkpoint_dir` is set per run. Without it both runs write
checkpoints to the same shared folder, which is what went wrong in Stage 3.

### 4. Score

From the main checkout, with `--old-vocab`:

```bash
S=scripts/settle_embeddings.py
for s in 1 2; do
  .venv/bin/python $S embed --name run1_seed$s --model models/decoder-mac-3k-seed$s --old-vocab
done
.venv/bin/python $S heads --tokens \
  --names run1 run2 shipped random run2_seed1 run2_seed2 run1_seed1 run1_seed2 \
  --out docs/results/settle-embedding-result.json
.venv/bin/python $S compare --out docs/results/settle-embedding-result.json
```

About 5 minutes per model to embed and 5 to score. Earlier results are cached
and not recomputed.

### 5. Clean up

`git worktree remove ../tfm-old-vocab`.

## Decision rules, fixed in advance

- **Metric:** full-split weighted test AP of the MLP head, mean of 10 head
  seeds, one number per pretraining run. Same as before.
- **"The id fix changed embedding quality":** the two arms' ranges don't
  overlap. The fixed-id range is already known: 0.157 to 0.219. So this is
  shown only if both new old-id runs score above 0.219.
- **"Run 1 was an unusually good run":** both new old-id runs score inside or
  below the fixed-id range.
- **Anything else** (one above, one inside) is reported as "not shown".
- Each new run is also compared with the untrained decoder (0.171) by paired
  bootstrap, as the fixed-id runs were.

## Limits

- Three runs per arm detect only a large effect.
- If the old ids do win, this doesn't say why. A collision between one month
  and one card is a small change, and a mechanism would need its own test.
- The old ids are still a bug. A win for them is not a reason to restore them
  without understanding the cause.
- Synthetic TabFormer data only; one transaction per embedding.

## Outputs

- `docs/results/settle-embedding-result.{md,json}` updated with the old-id arm
  and the verdict.
- README's fraud section and chart updated to match.
- The two models stay local unless publishing is asked for.
