# Full-split evaluation: the gate fails, so embedding comparisons are on hold

Plan: [`docs/plans/full-split-evaluation.md`](../plans/full-split-evaluation.md).
Script: `scripts/eval_full.py`. Raw numbers:
[`full-split-evaluation.json`](full-split-evaluation.json).

## What changed

- **Evaluation rows:** val and test now hold *every* fraud in the full splits,
  2,109 and 2,724 (against 87 and 112 before), plus a 10% sample of legitimate
  rows weighted ×10, so weighted AP estimates full-split AP.
- **XGBoost:** lr 0.05, depth 6, up to 2,000 trees, early stopping on weighted
  validation AP (patience 100), 5 seeds.

## Gate result: failed

| Features | Test AP (weighted), mean ± std | Trees kept |
|---|---|---|
| Raw (13 columns) | 0.074 ± 0.014 | 1, 0, 0, 2, 30 |
| Raw + history features | 0.049 ± 0.012 | 3–8 |

(Raw + history) − raw: −0.033 [−0.040, −0.027], so the history features hurt.
Even with 24× more frauds, validation AP peaks within a few trees.

## Diagnosis: fixed 400 trees, AP by tree count (val / test)

| Features | 1 | 10 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|
| Raw | .045/.071 | .037/.066 | .029/.059 | .038/.074 | .050/.098 | .030/.075 |
| Raw − IDs | .011/.015 | .020/.032 | .015/.039 | .014/.037 | .013/.039 | .010/.036 |
| Raw − IDs + history | .031/.049 | .022/.046 | .016/.038 | .021/.045 | .027/.059 | .028/.066 |
| Raw + history | .002/.003 | .013/.034 | .011/.037 | .013/.040 | .020/.057 | .020/.063 |

"IDs" are User, Card, Year and Merchant Name.

1. **AP is low and unstable for every feature set.** It moves by ±0.03 as trees
   are added, and validation AP doesn't track test AP. Differences of the size
   we want to measure (0.01–0.03) are inside that wobble.
2. **Much of raw's strength is ID memorization.** Removing the four ID columns
   halves test AP (0.075 → 0.036). With the IDs gone, history features help as
   they should (0.036 → 0.066). Next to the IDs, they don't.
3. **Train and test differ.** Training is a balanced 2.5%-fraud sample of
   earlier years, and test is 0.11% fraud in later years. Only 24,924 training
   frauds are available, so trees that memorize which user or merchant had
   fraud carry over unevenly to new months.

## Conclusion

This TabFormer temporal-split benchmark, as set up in notebooks 04 and 05,
can't tell whether decoder embeddings help fraud detection. That covers both
the earlier "embeddings help" (single seed) and "embeddings hurt" (10 seeds)
readings. What *is* established:

- The shipped model copies its input, and the Mac runs learn next-token
  prediction: 85% accuracy, against 0.8%.
- Correct pretraining makes the embeddings themselves more predictive than the
  shipped model's, in every harness tried.

A trustworthy downstream test would need a harness where informative features
help reliably. Options: train on the full-rate training data (all 19.5M rows,
with frauds weighted) instead of the balanced 1M sample; leave out ID columns;
and judge stability by test AP across tree counts and seeds, not by one
early-stopped model.
