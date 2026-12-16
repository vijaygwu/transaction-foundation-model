# Result: good seeds don't keep more transaction detail

Plan: [`docs/plans/field-probe.md`](../plans/field-probe.md).
Script: `scripts/field_probe.py`. Numbers: `field-probe.json`.

**Verdict: not found.** Neither summary splits the three good final models from the
three poor ones, and neither tracks fraud AP across the 16 trained points.

| Model | Fraud AP | A. Field accuracy (mean of 12) | B. Behaviour R² (mean of 7) |
|---|---|---|---|
| run1 (good) | 0.287 | 0.957 | 0.138 |
| run1_seed2 (good) | 0.262 | 0.954 | 0.138 |
| run2_seed2 (good) | 0.219 | 0.955 | 0.137 |
| run1_seed1 (poor) | 0.148 | 0.943 | 0.128 |
| run2 (poor) | 0.157 | **0.959** | **0.145** |
| run2_seed1 (poor) | 0.180 | 0.944 | 0.132 |
| untrained decoder | 0.171 | 0.931 | 0.110 |
| shipped NVIDIA | 0.105 | 0.959 | 0.132 |

| Summary | Splits good from poor? | Spearman ρ vs AP (16 pts) | p |
|---|---|---|---|
| A. Field accuracy | no | +0.34 | 0.20 |
| B. Behaviour R² | no | +0.05 | 0.85 |

Rows with no history value (a card's first transaction, 0.02% of rows) are left
out of probe B.

## What this means
- Run 2 is poor at fraud but scores highest of all six on both probes. Whatever
  good seeds have, it isn't simply more of the transaction or its context.
- Pretraining does add detail: every trained model beats the untrained decoder on
  both probes, and both probes rise with training steps in both checkpointed runs.
  But that rise happens equally in good and poor runs.
- Two of the poor runs (run1_seed1, run2_seed1) do sit lowest on both probes, so
  there may be a weak effect, but run 2 rules it out as a selection rule.
- Together with `seed-diagnostics.md`, eight label-free measures have now failed.
  The difference between seeds seems to be in fraud-specific structure that
  general measures don't see. Picking a seed needs fraud labels; with labels, the
  practical rule remains: train several seeds and average their fraud scores
  (`seed-ensemble.md`).
