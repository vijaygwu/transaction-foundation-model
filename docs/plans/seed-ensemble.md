# Plan: combine pretraining seeds instead of betting on one

Follows [early-check.md](../results/early-check.md). Some pretraining seeds give
good fraud embeddings and some give none, and there is no early way to tell.
If combining several runs is reliably good, training 2 or 3 seeds and combining
them replaces the lottery. No training: all six final models' embeddings are
already in `data/embeddings_full/`.

## Question

Is a combination of pretraining runs at least as good as the best single run
in it, and does it beat the untrained decoder even when it includes poor runs?

## Two ways to combine

- **Join (`cat`):** standardise each run's 512 numbers, put them side by side
  (3 runs: 1,536 numbers), and train one MLP head on that, 10 seeds. Same head
  as before; only the input width changes.
- **Average (`avg`):** average the test scores of each run's existing MLP head
  (each already the average of 10 head seeds). No new training.

## Combinations

| Name | Runs | Why |
|---|---|---|
| `fix3` | Fixed ids: run 2, seed 1, seed 2 | **Primary.** The tokenizer going forward. |
| `fixpoor` | Fixed ids: run 2, seed 1 | Both poor runs. Does combining rescue them? |
| `all6` | All six final runs | Reported only. Mixes old and fixed ids. |

Each is built both ways.

## Decision rules, fixed in advance

Comparisons use the paired bootstrap of the seed-averaged test scores, as in
[settle-embedding-result.md](../results/settle-embedding-result.md). Primary
method: `cat`.

- **Combining works:** `fix3` beats the untrained decoder (interval above
  zero) and is not worse than the best single fixed-id run, seed 2 (the
  interval for `fix3` minus seed 2 is not entirely below zero).
- **Combining doesn't help:** `fix3` doesn't beat the untrained decoder, or
  is clearly worse than seed 2.
- **Combining rescues poor seeds:** `fixpoor` beats the untrained decoder,
  interval above zero. Otherwise it doesn't.
- `avg` and `all6` are reported, not used for the verdict.

## Limits

- Three fixed-id runs; each combination is a single draw of which seeds were
  trained.
- A joined head sees three times as many inputs, so some gain could come from
  width alone. The untrained decoder is not combined here.
- Synthetic TabFormer data, one transaction per embedding.

## Outputs

- `docs/results/seed-ensemble.md` and the scores in
  `docs/results/seed-ensemble.json`.
