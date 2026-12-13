# Embeddings with transaction history

## Question

Notebook 04 embeds each transaction alone (`<bos> fields <eos>`), but the decoder
was pretrained on card histories of up to 315 transactions. Do the embeddings
help fraud detection once they can see a card's recent history?
`docs/results/embedding-robustness.md` found they don't when embedded alone.

## Method

1. **Timeline.** Concatenate the full train, val and test splits (24.3M rows),
   ordered by user, card and time. Tokenize each split as notebook 02 does, fitting
   the pipeline on that split.
2. **Context.** For each evaluation row, use its card's previous K=20 transactions
   (fewer at the start of a card's history), in the training format
   `<bos> t1 <sep> ... <sep> t_now <sep>`. The embedding is the last-layer hidden
   state at the final `<sep>`.
   - Run 1 uses the old month ids (shifted up by one), as before.
   - Run 2 uses the fixed ids.
3. **Rows.** The same rows and order as `data/embeddings_run1`: notebook 04's
   balanced 1M training sample, and the 100k val and test samples. Eval samples are
   matched back to full-split rows on all columns.
4. **Fair baseline.** History helps even without a model, so add hand-made
   per-card history features over the same K=20 window:
   - log seconds since the previous transaction
   - amount ÷ mean amount of the window
   - merchant seen in the window
   - transactions in the previous 24h
   - ZIP changed and chip mode changed versus the previous transaction
   - position in the card history
5. **Scoring.** Same protocols as before (A: notebook 05 settings; B: AP-tuned
   search; 10 seeds each). Feature sets:
   - raw
   - raw + history
   - history-embeddings
   - raw + history-embeddings
   - raw + history + history-embeddings

   Paired bootstrap for (raw + history + emb) − (raw + history).

## Decision rule

The embeddings add value if (raw + history + emb) − (raw + history) AP has a 95%
CI above zero.

## Outputs

- `scripts/extract_history_embeddings.py` and `scripts/eval_history.py`
- `data/embeddings_hist_run{1,2}/` (gitignored)
- `docs/results/history-embeddings.md`
