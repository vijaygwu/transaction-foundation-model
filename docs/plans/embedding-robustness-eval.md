# Do the embeddings really help fraud detection?

## Question

Mac run 1's embeddings lifted combined test AP from 0.059 (raw features) to 0.139.
Run 2, the same recipe plus the vocabulary fix, gave 0.042. Is either result real,
or is it noise from the evaluation?

## Suspected noise sources

- The 100k test sample holds 112 frauds, so AP depends on a few rankings.
- Notebook 05 early-stops on validation **AUC** with patience 20. AUC is about 0.99
  from the first tree, so the combined model keeps 1–2 trees.
- Each number comes from one XGBoost seed.

## Method

1. Extract last-token embeddings, using notebook 04's sampling and seed, for three
   models:
   - shipped (`models/decoder-foundation-model`, old month ids)
   - run 1 (`models/decoder-mac-3k`, old month ids)
   - run 2 (`models/decoder-mac-3k-fixed`, fixed ids)

   Old ids are reproduced by shifting each `MONTH_*` id up by one, which restores
   `MONTH_12 == CARD_0 == 2179`. Each model's embeddings go in
   `data/embeddings_<name>/`.
2. Feature sets: raw (13d), embeddings (PCA 64d), raw + embeddings (77d), with
   PCA and raw features prepared as in notebook 05.
3. Protocol A, as the notebook does it: notebook 05's hyperparameters, early stopping
   on AUC with patience 20, and 10 XGBoost seeds.
4. Protocol B, tuned: a 12-config random search per feature set, picked by
   validation AP, with early stopping on AP (patience 50). Then 10 seeds of the
   best config.
5. Report the test AUC and AP mean, std and range per cell. Add a bootstrap 95% CI
   (1,000 resamples of the test set) on the seed-averaged predictions, and a
   paired bootstrap of combined − raw AP.

Check: protocol A with seed 42 must reproduce the notebook numbers (run 1
combined AP 0.139, run 2 0.042). If it does, the extraction matches.

## Decision rule

The embeddings help if combined − raw AP is above zero in the paired bootstrap's
95% CI under protocol B, which is the fair comparison.

## Outputs

- `scripts/eval_embedding_robustness.py`
- `docs/results/embedding-robustness.md`, with the summary on PR #1, in
  `README.md` (then `README_MAC.md`) and on the class page.
