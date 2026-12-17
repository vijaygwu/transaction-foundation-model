# Three more fixed-id seeds

Plan: [docs/plans/more-seeds.md](../plans/more-seeds.md). Fixed-id seeds 3, 4
and 5 were trained with run 2's config for 3,000 steps each, then scored on
Test B exactly as in [settle-embedding-result.md](settle-embedding-result.md).
Seed 3 is in the repo as `models/decoder-mac-3k-fixed-seed3` and is notebook 04's default; seeds 4 and 5 are in the repo too.

**Result:**

- **Good runs are 4 of 9**, a rate of 0.44 with a 95% interval of 0.19 to 0.73.
  Only seed 3 of the new three is good. It is also the best fixed-id run so far.
- **The chance that 3 seeds are all poor is about 1 in 6** (0.17). The interval
  is wide, from 0.02 to 0.53, because it rests on 9 runs.
- **Averaging three fixed-id runs beats the untrained decoder in 18 of the 20
  possible sets of three.** The two that don't are made only of poor runs.
- **Averaging is not as good as the best run.** Averaging all six fixed-id runs
  scores 0.252, below seed 3 alone (0.281) by −0.028 [−0.048, −0.009]. Seed 3
  was picked as best on the test set, so this flatters it slightly.

## The new runs

AP is the weighted test average precision of the MLP head. "Per-seed mean" is
the average over 10 head seeds; "seed-averaged" is the AP of the 10 heads'
averaged predictions, which is what the comparisons use. A run is **good** when
its interval against the untrained decoder is above zero.

| Run | Per-seed mean | Seed-averaged | Minus untrained | Verdict |
|---|---|---|---|---|
| Fixed seed 3 | 0.250 | 0.281 | +0.089 [+0.061, +0.118] | Good; +0.036 [+0.008, +0.062] over seed 2 |
| Fixed seed 4 | 0.186 | 0.211 | +0.021 [−0.004, +0.047] | Poor |
| Fixed seed 5 | 0.154 | 0.172 | −0.020 [−0.042, +0.003] | Poor |

Validation loss is 0.482 to 0.494 and next-token accuracy 0.847 to 0.850, in
the range of the first six runs; none copies its input (copy rate 0.215). See
[training.md](training.md).

Against the other baselines (from `compare`), all three beat XGBoost on raw
features by +0.086 to +0.195, and the same head on tokens with no decoder by
+0.036 to +0.145, with intervals above zero.

## All nine runs

| Run | Token ids | Seed-averaged AP | Minus untrained | Verdict |
|---|---|---|---|---|
| Run 1 | Old | 0.326 | +0.136 [+0.108, +0.165] | Good |
| Old-id seed 2 | Old | 0.294 | +0.102 [+0.077, +0.131] | Good |
| Fixed seed 3 | Current | 0.281 | +0.089 [+0.061, +0.118] | Good |
| Fixed seed 2 | Current | 0.244 | +0.053 [+0.029, +0.078] | Good |
| Fixed seed 4 | Current | 0.211 | +0.021 [−0.004, +0.047] | Poor |
| Fixed seed 1 | Current | 0.200 | +0.010 [−0.015, +0.034] | Poor |
| Run 2 | Current | 0.172 | −0.020 [−0.043, +0.004] | Poor |
| Fixed seed 5 | Current | 0.172 | −0.020 [−0.042, +0.003] | Poor |
| Old-id seed 1 | Old | 0.164 | −0.028 [−0.051, −0.005] | Poor |

The untrained decoder scores 0.190. Intervals for the first six runs are from
`settle-embedding-result.json`. The report script recomputes them with the same
bootstrap, and its values differ by 0.002 at most.

- **Rate:** 4 good of 9 = 0.44, Wilson 95% interval [0.19, 0.73].
- **Chance 3 seeds are all poor:** (1 − 0.44)³ = 0.17. With the ends of the rate's
  interval it ranges from 0.02 to 0.53.
- **Fixed ids alone:** 2 good of 6 (Wilson [0.10, 0.70]), against 2 of 3 with
  old ids. The groups are too small to say the id fix changed the rate. From the
  2-of-6 rate, the estimated chance that 3 fixed-id seeds are all poor is
  (4/6)³ = 0.30 (0.03 to 0.74). Among the 20 actual sets of three fixed-id runs,
  4 are all poor (`good_rate_fixed_ids` in the JSON).

## Averaging fixed-id runs

Each set averages the runs' seed-averaged MLP test scores, as `combine --how
avg` does. The ensemble AP and the paired bootstrap against the untrained
decoder are on the same test rows.

| Set | Ensemble AP | Minus untrained |
|---|---|---|
| All six fixed-id runs | 0.252 | +0.061 [+0.038, +0.084] |
| Best set of three (seeds 2, 3, 4) | 0.290 | +0.099 [+0.072, +0.124] |
| Mean of the 20 sets of three | 0.244 | |
| Worst set of three (run 2, seeds 1, 5) | 0.202 | +0.010 [−0.011, +0.032] |

- **18 of 20 sets of three beat the untrained decoder.** The two that don't are
  (run 2, seeds 1, 5) and (run 2, seeds 4, 5). Both hold only poor runs.
- **Some sets of only poor runs still beat it.** Four sets of three can be made
  from the four poor fixed-id runs. Two of them beat the untrained decoder:
  (run 2, seeds 1, 4) by +0.029 [+0.005, +0.050], and (seeds 1, 4, 5) by +0.033
  [+0.010, +0.055]. That softens the earlier finding in
  [seed-ensemble.md](seed-ensemble.md) that two poor runs joined do no better.
- **Every set holding seed 3 beats the untrained decoder,** and the five best sets
  all hold it.

**Caveat on ensemble size:** a 3-run average combines 30 heads from three
decoders, and the untrained decoder's score combines 10 heads from one. Part of
the averaging gain may come from averaging more heads, not from pretraining.

## Update

A later test ([`untrained-baseline.md`](untrained-baseline.md)) averaged three
untrained decoders: 0.253. Against that like-for-like baseline only 2 of the 20
three-run averages above are better, so most of the averaging gain here comes
from combining decoders, not from pretraining.

## Comparison count

No multiple-comparison correction is made anywhere on Test B. There are 102
distinct comparisons: 51 in
[`settle-embedding-result.json`](settle-embedding-result.json), 14 in
[`seed-ensemble.json`](seed-ensemble.json), and 37 of the 47 in
[`more-seeds.json`](more-seeds.json). The other 10 in `more-seeds.json` repeat
7 from the first two files and 3 within itself.

## Limits

- Nine runs. The rate's interval covers everything from "mostly poor" to "mostly
  good".
- "Best run" is picked on the test set throughout. No validation-set ranking
  was made.
- Synthetic TabFormer data, one transaction per embedding.

## Reproduce

```bash
S=scripts/settle_embeddings.py; J=docs/results/more-seeds.json
for s in 3 4 5; do
  .venv/bin/python scripts/train_decoder_model_mac.py -c configs/pretrain_financial_decoder.yaml \
    --dataset.data_path data/decoder_corpus/train_corpus.txt \
    --validation_dataset.data_path data/decoder_corpus/val_corpus.txt \
    --step_scheduler.max_steps 3000 --step_scheduler.val_every_steps 250 \
    --step_scheduler.ckpt_every_steps 500 --val_batches 32 --log_every 10 \
    --rng.seed $s --output_dir models/decoder-mac-3k-fixed-seed$s \
    --checkpoint.checkpoint_dir models/decoder-mac-3k-fixed-seed$s/checkpoints
  .venv/bin/python $S embed --name run2_seed$s --model models/decoder-mac-3k-fixed-seed$s
done
echo '{"heads": {}}' > $J
.venv/bin/python $S heads --names run2_seed3 run2_seed4 run2_seed5 --out $J
.venv/bin/python $S pairs --out $J run2_seed3-random run2_seed4-random run2_seed5-random run2_seed3-run2_seed2
.venv/bin/python $S compare --out $J
.venv/bin/python scripts/more_seeds_report.py --out $J
.venv/bin/python -c "import sys; sys.path.insert(0, 'scripts'); import plot_settle; plot_settle.bars()"  # README figure
```
