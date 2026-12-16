# Result: no label-free property separates good from poor seeds

Plan: [`docs/plans/seed-diagnostics.md`](../plans/seed-diagnostics.md).
Script: `scripts/seed_diagnostics.py`. Numbers: `seed-diagnostics.json`.

**Verdict: not found.** None of the six measures splits the three good final models
from the three poor ones, and none tracks fraud AP across the 16 trained points
(all |ρ| ≤ 0.28, all p ≥ 0.29).

| Measure | Good (run1, run1_seed2, run2_seed2) | Poor (run1_seed1, run2, run2_seed1) | Splits? | ρ vs AP (16 pts) |
|---|---|---|---|---|
| Effective rank | 304, 294, 324 | 330, 304, 313 | no | +0.16 |
| Participation ratio | 18.6, 17.0, 30.7 | 16.3, 23.6, 14.8 | no | +0.12 |
| Top-PC share | 0.18, 0.19, 0.10 | 0.21, 0.13, 0.22 | no | −0.13 |
| Anisotropy (mean cosine) | 0.78, 0.91, 0.86 | 0.90, 0.80, 0.91 | no | −0.28 |
| Norm spread (CV) | ≈0.0001 for every model | | no | (no signal) |
| Dead dimensions | 0 for every model | | no | (undefined) |

Untrained decoder: effective rank 344, anisotropy 0.61. Shipped NVIDIA model:
participation ratio 52.9, anisotropy 0.98.

## What this means
- Good and poor seeds look alike on the usual geometry measures. Whatever makes
  a seed good is not how spread out or collapsed its embedding space is.
- Norm spread and dead dimensions carry no information: embeddings come out of
  the final norm layer, so every row has nearly the same length and every
  dimension is used.
- Training does change the geometry in a consistent way: effective rank rises
  from about 260–270 at step 500 to about 305 at step 3,000 in both checkpointed
  runs. But that happens the same way in the good run and the poor run.
- Picking a good seed without fraud labels is still not possible. The practical
  answer stays the one from `seed-ensemble.md`: train several seeds and average
  their fraud scores.

## Caveats
- Only geometry measures were tried. A probe of how well embeddings encode simple
  transaction fields (amount, merchant category, time gaps) was not run; it uses
  no fraud labels and is the obvious next label-free test.
- Six final models is a small sample; a weak signal could hide in it.
