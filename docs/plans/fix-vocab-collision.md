# Fix the MONTH_12 / CARD_0 token-id collision

## Problem
`TokenizerPipeline._build_global_vocab` sets `id = block_offset + local_value`.
Every tokenizer uses local values starting at 0 except MONTH (1..12), whose
block is reserved 12 slots starting at its offset. MONTH_12 therefore lands on
offset+12, the first id of the CARD block: `MONTH_12` and `CARD_0` both map to
2179. The vocabulary has 6,251 token strings but only 6,250 distinct ids, and
offset+0 of the month block is never used.

## Fix
- Assign ids by rank of the local value within each block (`offset + rank`).
  Blocks whose values start at 0 keep identical ids; only the 12 month tokens
  shift down by one (2168..2179 -> 2167..2178).
- Raise in `_build_global_vocab` if two tokens share an id.
- Regression test `tests/test_vocab.py`.

## Consequences
- The corpus files are token strings, so notebook 02 does not need re-running.
- Checkpoints trained with the old ids (NVIDIA's shipped model, the first Mac
  run `models/decoder-mac-3k`) see shifted month ids under the new code.
  Evaluate them from commit 148aa2d.

## Order of work
1. Let the current 3,000-step run (old ids) finish.
2. On `mac-port` (old code), run notebooks 04 and 05 on `models/decoder-mac-3k`.
3. Merge `fix-vocab-collision` into `mac-port`, push, note it in PR #1.
4. Retrain 3,000 steps into `models/decoder-mac-3k-fixed` (about 7 hours).
5. Run notebooks 04 and 05 on the fixed model; add all three result sets
   (shipped, Mac run 1, Mac run 2) to the README, the PR and the class page.
