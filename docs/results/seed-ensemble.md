# Combining pretraining seeds instead of betting on one

Plan: [docs/plans/seed-ensemble.md](../plans/seed-ensemble.md). No training:
the six final runs' embeddings were reused.

**Update:** three more fixed-id seeds ([more-seeds.md](more-seeds.md)) put good
runs at 4 of 9. Averaging any three of the six fixed-id runs beats the untrained
decoder in 18 of 20 sets, including two sets made only of poor runs, so the
second point below holds for two poor runs but not always for three.

**Result:**

- **Combining works** by the plan's rule. Joining the three fixed-id runs
  scores about as well as the best of them, and beats the untrained decoder.
  You get the good seed's score without knowing which seed is good.
- **Combining does not rescue poor seeds.** Two poor runs joined are no better
  than the untrained decoder.

## Scores

AP: weighted test average precision of the MLP head. "Mean" is the average of
10 head seeds; "combined" is the score of the averaged predictions, which is
what the comparisons use.

| Input | Mean AP | Combined AP |
|---|---|---|
| Best single fixed-id run (seed 2) | 0.219 | 0.244 |
| **3 fixed-id runs, joined** (`fix3_cat`) | 0.200 | 0.236 |
| 3 fixed-id runs, scores averaged (`fix3_avg`) | n/a | 0.231 |
| 2 poor fixed-id runs, joined (`fixpoor_cat`) | 0.153 | 0.176 |
| 2 poor fixed-id runs, scores averaged (`fixpoor_avg`) | n/a | 0.198 |
| All 6 runs, joined (`all6_cat`) | 0.234 | 0.273 |
| All 6 runs, scores averaged (`all6_avg`) | n/a | 0.271 |
| Best single run overall (run 1, old ids) | 0.287 | 0.326 |
| Untrained decoder | 0.171 | 0.190 |

## Comparisons (paired bootstrap, 95% interval)

| Comparison | Difference |
|---|---|
| 3 fixed joined minus untrained | +0.046 [+0.021, +0.072] |
| 3 fixed joined minus best single fixed (seed 2) | −0.007 [−0.024, +0.010] |
| 3 fixed joined minus fixed seed 1 | +0.036 [+0.018, +0.055] |
| 3 fixed joined minus run 2 | +0.065 [+0.051, +0.080] |
| 2 poor joined minus untrained | −0.015 [−0.038, +0.006] |
| 2 poor joined minus fixed seed 1 (the better of the two) | −0.025 [−0.040, −0.011] |
| 3 fixed averaged minus untrained | +0.040 [+0.018, +0.064] |
| 3 fixed averaged minus seed 2 | −0.013 [−0.029, +0.003] |
| 2 poor averaged minus untrained | +0.006 [−0.016, +0.029] |
| All 6 joined minus run 1 | −0.054 [−0.077, −0.033] |
| All 6 joined minus untrained | +0.082 [+0.056, +0.110] |
| 3 fixed joined minus 3 fixed averaged | +0.005 [−0.005, +0.016] |

## Against the decision rules

| Rule | Verdict |
|---|---|
| Combining works: 3 fixed joined beats untrained and is not worse than seed 2 | **Shown** |
| Combining rescues poor seeds: 2 poor joined beats untrained | **Not shown** |

## What this means

- **Combining is insurance, not a boost.** It lands at about the level of the
  best seed in the mix, a little below it, never above it. All six joined is
  below run 1 on its own.
- **It needs at least one good seed.** Two poor runs joined stay at the
  untrained level. In the six runs so far, half were good, so with three seeds
  the chance that none is good is about one in eight.
- **Joining and averaging do about equally well** (difference +0.005,
  interval includes zero). Averaging needs no new head and no wider input, so
  it is the simpler choice.

## Limits

- Three fixed-id runs, so each combination is one draw of seeds.
- The joined heads stop after 2 to 5 epochs against 6 to 7 for one run. A
  wider input overfits sooner; a tuned head might do better.
- Synthetic TabFormer data, one transaction per embedding.

## Reproduce

```bash
S=scripts/settle_embeddings.py; J=docs/results/seed-ensemble.json
echo '{"heads": {}}' > $J
.venv/bin/python $S combine --name fix3_cat --from run2 run2_seed1 run2_seed2 --how cat --out $J
.venv/bin/python $S heads --names fix3_cat --out $J
.venv/bin/python $S combine --name fix3_avg --from run2 run2_seed1 run2_seed2 --how avg --out $J
# fixpoor: --from run2 run2_seed1; all6: --from run1 run1_seed1 run1_seed2 run2 run2_seed1 run2_seed2
.venv/bin/python $S pairs --out $J fix3_cat-random fix3_cat-run2_seed2 fixpoor_cat-random  # and the rest above
```
