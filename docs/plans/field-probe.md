# Plan: do good seeds keep more transaction detail in their embeddings?

## Question
Geometry measures don't separate good from poor seeds (`seed-diagnostics.md`, PR #9).
Next label-free test: how much of each transaction's own details, and of the
card's recent behaviour, can a simple linear probe read back out of the embedding?
No fraud labels are used.

## Data
Same 18 embedding sets as `seed-diagnostics.md`: 6 finals (good: run1, run1_seed2,
run2_seed2; poor: run1_seed1, run2, run2_seed1), 10 checkpoints `r{1,2}_{500..2500}`,
and the references `random` and `shipped`. Train split only: rows are aligned with
`data/history_cache/train_pos.npy`. A fixed random 70,000 rows (seed 0): 50,000 to
fit each probe and 20,000 to score it.

## Probes
- **A. Transaction fields (in the input).** For each of the 12 token slots
  (year, month, day, hour, amount, chip use, merchant, city, state, zip, MCC and so on),
  a linear softmax classifier on the standardised embedding. Score: held-out accuracy.
  Summary: **mean accuracy over the 12 slots**.
- **B. Card behaviour (not in the input).** The 7 history features in
  `train_hist.npy` (log time since the previous transaction, amount ratio, merchant
  seen before, transactions in the previous 24 h, zip changed, chip changed, log card
  rank). The embedding sees one transaction only, so this measures what it infers
  about context. Ridge regression (α = 1). Score: held-out R².
  Summary: **mean R² over the 7 features**.

## Decision rule (fixed before looking)
Only the two summaries are tested; per-field numbers are reported as description.
- **Candidate:** the summary perfectly separates the 3 good from the 3 poor finals.
- **Confirmed:** candidate, and across the 16 trained points its Spearman correlation
  with fraud AP has |ρ| ≥ 0.7 and p < 0.01. Same caveat as before: checkpoints share
  runs with the finals, so a confirmed probe is a lead to test on new seeds.

## Output
`scripts/field_probe.py`, `docs/results/field-probe.{md,json}`.
