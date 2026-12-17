# How solid is the untrained-decoder baseline?

Plan: [`docs/plans/untrained-baseline.md`](../plans/untrained-baseline.md).
Numbers: [`untrained-baseline.json`](untrained-baseline.json). Test B throughout:
seed-averaged weighted AP of MLP heads on the full test split, with 95% paired
bootstrap intervals (1,000 resamples).

Until now every "good run" verdict compared a trained run with one untrained
decoder (initialisation seed 0, 10 heads). This adds two more initialisations
(seeds 1 and 2), a 30-head version of seed 0, and the average of all three
untrained decoders.

## Findings

- **Seed 0 was the weakest of three untrained draws.** Seeds 0, 1 and 2 score
  0.190, 0.216 and 0.212. Seed 0 minus seed 1 is −0.027 [−0.056, −0.003];
  minus seed 2, −0.022 [−0.047, +0.002]. The baseline itself moves about as
  much as the gap that decides a borderline run.
- **Head count alone adds little.** 30 heads on seed 0 score 0.196, +0.005
  [+0.000, +0.011] over 10.
- **Three runs are good whichever draw is the baseline:** run 1, old-id seed 2
  and fixed seed 3. Fixed seed 2 is good against seeds 0 and 2 but not seed 1
  (+0.026 [−0.003, +0.054]). So the good-run count is 4, 3 and 4 of 9 against
  the three draws.
- **Averaging different decoders helps even with no training.** The three
  untrained decoders averaged (30 heads over 3 decoders) score 0.253, +0.063
  [+0.044, +0.084] over seed 0 alone: more than ten times what extra heads on
  one decoder add.
- **Against that matched baseline, averaging three trained runs rarely wins.**
  Only 2 of the 20 three-run fixed-id averages beat it, both containing seeds 2
  and 3: {2, 3, 4} at +0.036 [+0.012, +0.057] and {1, 2, 3} at +0.026 [+0.004,
  +0.045]. 7 of 20 score below it, and the rest can't be told apart.
- **Single runs against it:** run 1 (+0.073 [+0.046, +0.101]) and old-id seed 2
  (+0.039 [+0.013, +0.065]) beat it; fixed seed 3 can't be told apart (+0.027
  [−0.002, +0.053]); the other six score below it.

## What it changes

- The earlier result that averaging three seeds beats the untrained decoder in
  18 of 20 sets mostly reflects averaging several decoders, not pretraining.
  Compared like for like, it beats untrained decoders in 2 of 20 sets.
- Pretraining still clearly helps in the best runs: three runs beat every
  untrained draw, by +0.063 to +0.136.
- A cheap baseline worth knowing about: three untrained decoders averaged,
  which needs no training, score clearly higher than six of the nine trained
  runs.

## Limits

- Three initialisations are still few; the untrained decoder's spread is only
  roughly known.
- Runs were ranked on test AP throughout.
- Synthetic TabFormer data, one transaction per embedding.

## Reproduce

After the Test B and extra-runs blocks in
[`docs/REPRODUCING.md`](../REPRODUCING.md), about 1.5 hours:

```bash
PY=.venv/bin/python; S=scripts/settle_embeddings.py; U=results-mine/untrained-baseline.json; D=data/embeddings_full
for s in 1 2; do
  $PY $S random-init --seed $s --out $D/random_model_s$s
  $PY $S embed --name random_s$s --model $D/random_model_s$s
done
for sp in train val test; do ln -sf random_$sp.npy $D/random30_$sp.npy; done   # seed 0, scored with 30 heads
$PY $S heads --names random_s1 random_s2 --out $U
$PY $S heads --names random30 --seeds 30 --out $U
$PY scripts/untrained_baseline_report.py --out $U
```
