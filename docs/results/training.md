# Training metrics for the nine Mac runs

All runs: `configs/pretrain_financial_decoder.yaml`, 3,000 steps × 16 sequences ×
4,096 tokens (197M tokens), on an M5 Pro (48 GB), about 6 h 50 m each, at
about 8,000 tokens/s (8.1 to 8.3 s/step) with a peak of 15.1 GB of GPU memory
(the `mps mem` field in the logs). The
training corpus, `data/decoder_corpus/train_corpus.txt` from notebook 02, holds
about 254M tokens (counted as whitespace-separated tokens), so a run covers
about 0.78 of it. Numbers are the last lines
of each run's training log (`logs/train_mac_3k*.log`, not tracked).

- **Validation loss:** mean next-token cross-entropy on the validation corpus at
  step 3,000 (32 batches).
- **Next-token accuracy:** share of 32,760 validation positions where the model's
  top guess equals the next token. **Copy rate** is the share where it equals the
  current token; a model trained without shifted labels scores near 1.0 there.

| Run | Token ids | Seed | Model folder | Validation loss | Next-token accuracy | Copy rate |
|---|---|---|---|---|---|---|
| Run 1 | Old | 42 | `models/decoder-mac-3k` | 0.4837 | 0.851 | 0.216 |
| Old-id seed 1 | Old | 1 | `models/decoder-mac-3k-seed1` | 0.4922 | 0.848 | 0.216 |
| Old-id seed 2 | Old | 2 | `models/decoder-mac-3k-seed2` | 0.4937 | 0.847 | 0.216 |
| Run 2 | Current | 42 | `models/decoder-mac-3k-fixed` | 0.4803 | 0.854 | 0.215 |
| Fixed seed 1 | Current | 1 | `models/decoder-mac-3k-fixed-seed1` | 0.4798 | 0.851 | 0.215 |
| Fixed seed 2 | Current | 2 | `models/decoder-mac-3k-fixed-seed2` | 0.4864 | 0.848 | 0.215 |
| Fixed seed 3 | Current | 3 | `models/decoder-mac-3k-fixed-seed3` | 0.4938 | 0.847 | 0.215 |
| Fixed seed 4 | Current | 4 | `models/decoder-mac-3k-fixed-seed4` | 0.4900 | 0.848 | 0.215 |
| Fixed seed 5 | Current | 5 | `models/decoder-mac-3k-fixed-seed5` | 0.4816 | 0.850 | 0.215 |

NVIDIA's shipped checkpoint (`models/decoder-foundation-model`) scores 0.008
next-token accuracy and copies the current token at every position; see the
README's Known issues.

The spread across seeds (loss 0.480 to 0.494, accuracy 0.847 to 0.854) is small
and doesn't line up with fraud AP: the best fraud run (run 1, 0.287) and the worst
(old-id seed 1, 0.148) differ by 0.003 in accuracy, and fixed seed 3, the best
fixed-id run at fraud, has the joint-lowest accuracy (0.847). See
[`settle-embedding-result.md`](settle-embedding-result.md).
