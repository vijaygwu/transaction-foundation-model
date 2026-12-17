# Transaction Foundation Model on Apple Silicon

**Train a transaction foundation model on your Mac: an Apple silicon port of
NVIDIA's
[developer example](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model).**

It pretrains a small decoder-only transformer (~29M parameters) on tokenized
card transactions, extracts embeddings, and tests them on fraud detection. All
five notebooks run on an Apple silicon Mac with no NVIDIA GPU. The same code
still uses RAPIDS, CUDA and NeMo when it finds them, though the port itself
hasn't been tested on an NVIDIA GPU. It's for anyone who wants to
study or extend NVIDIA's example without a data-center GPU.

This repo is based on NVIDIA's code (Apache 2.0). It is not maintained by or
affiliated with NVIDIA.

**Key findings.** Pretrained embeddings help a small neural network catch
fraud, but an untrained decoder gets much of the way there, and which training
run comes out good is luck of the seed. Scores are average precision (AP, 0 to
1, higher is better); unless a bullet names Test A, they are seed-averaged AP on
the main test (Test B). Terms are defined at the start of [Results](#results),
and caveats are there too.

- **Pretraining works on a Mac:** about 7 hours per run on an M5 Pro.
- **A small network on the embeddings beats the same network on raw tokens:**
  all nine Mac runs, by +0.028 to +0.191.
- **XGBoost doesn't gain from them:** for the three models tested (runs 1 and
  2 and NVIDIA's), adding them to raw features lowers AP on Test A.
- **Untrained decoders score 0.190 to 0.216:** only 3 of 9 Mac runs beat all
  three random initialisations tried.
- **The seed decides:** single runs score 0.164 to 0.326. Averaging three
  untrained decoders scores 0.253, and only 2 of 20 three-run averages of
  trained fixed-id seeds beat that ([details](#dealing-with-seed-luck)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
  <img src="assets/pipeline-light.svg" alt="The pipeline on a Mac in five stages: data, tokenizer, foundation model, embeddings and use case. A training path leads to the trained decoder; an inference path leads to fraud detection, with other uses marked as not tested here">
</picture>

The pipeline as it runs on a Mac. NVIDIA's diagram of the original is
[below](#running-on-an-nvidia-gpu).

**Contents:** [What's different](#whats-different-from-nvidias-original) ·
[Known issues](#known-issues) · [Quickstart on a Mac](#quickstart-on-a-mac) ·
[Results](#results) · [How fraud is measured](#how-fraud-is-measured) ·
[Reproducing the results](#reproducing-the-results) ·
[Running on an NVIDIA GPU](#running-on-an-nvidia-gpu) ·
[Repo map](#repo-map) · [Model architecture](#model-architecture) ·
[Software](#software) · [Credits and license](#credits-and-license) ·
[Contributing](#contributing)

## What's different from NVIDIA's original

| Change | Details |
|---|---|
| Runs on a Mac | pandas, NumPy and scikit-learn stand in for cuDF, CuPy and cuML; training runs on the Mac GPU (MPS); XGBoost runs on CPU |
| Same tokens as on a GPU | The CPU path hashes merchant names as `murmur3(name) + 0x9e3779b9`, which is what `cudf.Series.hash_values()` returns, so merchant tokens match the pretrained checkpoint |
| Shorter padding in notebook 04 | Inputs are padded to 16 tokens, not 128. Each input is 14 tokens (`<bos>`, 12 fields, `<eos>`), so the embeddings are identical (max difference 0.0) and extraction is about 10x faster |
| Two bugs found | A label-shift bug (fixed in the Mac trainer only) and a token id collision (fixed everywhere); see [Known issues](#known-issues) |
| Four Mac-trained models included | Five more runs are evaluated but not shipped. 3,000 steps each, about 7 hours each on an M5 Pro, downloaded with Git LFS alongside NVIDIA's checkpoint ([list](#trained-models-in-this-repo)) |
| More fraud evaluations | Ten-seed, card-history and full-split evaluations, a neural-network head test, and five studies of seed variation (early check, embedding geometry, probes, combining seeds, more seeds), each with a plan written first ([`docs/plans/`](docs/plans/)) and a write-up ([`docs/results/`](docs/results/)) |

## Known issues

- **The shipped checkpoint copies its input.** `models/decoder-foundation-model`
  predicts the *current* token at every position (argmax = input token 100% of
  the time; next-token accuracy 0.8%). `src/clm_data.py` sets
  `labels = input_ids` and expects the model to shift them, but NeMo's
  `MaskedCrossEntropy` compares logits and labels position by position. The Mac
  training script shifts explicitly, and notebook 03 includes a check for this.
  The NVIDIA path still has the bug.
- **Fixed: `MONTH_12` and `CARD_0` shared token id 2179.** The vocabulary gave
  each token id = block offset + raw value, and months start at 1, so the month
  block overran into the card block. Ids are now assigned by rank within each
  block, and building a vocabulary with a duplicate id raises an error
  (`tests/test_vocab.py`). Only the 12 month ids change (each moves down by
  one).
- **Older checkpoints expect the old month ids.** That covers NVIDIA's shipped
  checkpoint and Mac run 1. The supported way to use them is the evaluation
  scripts with `--old-vocab` (see [Reproducing the results](#reproducing-the-results)).
  Notebook 04 on the current code would give them the wrong month ids, and
  commit `148aa2d`, which the old-id runs were trained from, predates the model
  folders in this repo and `TFM_MODEL_DIR`, so running the notebooks there
  isn't supported.
- **XGBoost scores differ from GPU and are noisy.** XGBoost draws different
  random numbers on CPU than on GPU, so Mac numbers won't match NVIDIA's, and
  the 100k evaluation sample holds only 112 test frauds, so average precision
  moves a lot between seeds.

## Quickstart on a Mac

**You need** an Apple silicon Mac with at least 32 GB of memory (notebook 02
peaks at about 19 GB, plus room for macOS and Jupyter),
[Homebrew](https://brew.sh), and about 15 GB of free disk.

### Setup (once)

```bash
brew install uv git-lfs libomp      # libomp is required by XGBoost on macOS
git lfs install
git clone https://github.com/vijaygwu/transaction-foundation-model.git
cd transaction-foundation-model
git lfs pull                         # the ten checkpoints (~1.1 GB); a no-op if clone fetched them
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
.venv/bin/jupyter notebook           # or run headless with papermill, below
```

To run the tests (one file, checking that no two tokens share an id):

```bash
.venv/bin/python -m pytest tests/
```

### Run the notebooks in order

```bash
mkdir -p notebook_output
for nb in 01_dataset_baseline 02_seq_preproc_tokenization 03_foundation_model_training \
          04_inference_embedding_extraction 05_xgboost_fraud_detection; do
  .venv/bin/python -m papermill $nb.ipynb notebook_output/$nb.ipynb --cwd .
done
```

The `%pip install` lines in notebooks 01, 02 and 04 find the pinned packages
already installed, so after setup the loop needs no network except notebook 01's
first data download.

Notebook 04 embeds with `models/decoder-mac-3k-fixed-seed3`, the best fixed-id
run at fraud, unless `TFM_MODEL_DIR` names another model folder
(see [Trained models](#trained-models-in-this-repo)).

**What success looks like:**

- Notebook 03 prints `PASS: the model scores the next token higher than the
  current one`.
- Notebook 05, with the default seed-3 embeddings, finishes with a results
  summary of test AP for raw features, embeddings alone and the two combined.
  Embeddings alone score far below raw features. One run on an M5 Pro with
  the earlier seed-2 default gave test AP 0.014 for embeddings alone, 0.059 for
  raw features and 0.157 combined (the committed notebook has its outputs
  stripped). Each is one
  XGBoost seed, so don't read the jump to 0.157 as a gain, and don't worry if
  yours differ a lot: raw features alone average 0.114 over ten seeds.

Every score in the notebook is one XGBoost seed on a small test set (Test A)
and jumps around between runs. Over ten seeds, adding run 1's, run 2's or NVIDIA's
embeddings lowers the score; seeds 2 and 3 weren't tested this way. See
[What notebook 05's benchmark can't show](#what-notebook-05s-benchmark-cant-show).

| # | Notebook | What it does | Time | Peak memory |
|---|---|---|---|---|
| 1 | `01_dataset_baseline.ipynb` | Loads the TabFormer data, splits it by date, trains an XGBoost baseline | ~1 min | ~12 GB |
| 2 | `02_seq_preproc_tokenization.ipynb` | Builds the tokenizer and the tokenized training text | ~2 min | ~19 GB |
| 3 | `03_foundation_model_training.ipynb` | Runs a 30-step training demo and checks the model isn't copying its input | ~5 min | ~15 GB |
| 4 | `04_inference_embedding_extraction.ipynb` | Extracts 512-dimensional embeddings for ~1.2M transactions | ~5 min | ~9 GB |
| 5 | `05_xgboost_fraud_detection.ipynb` | Compares XGBoost on raw features, embeddings, and both | ~1–2 min | ~7 GB |

Times were measured on an M5 Pro with 48 GB. Notebook 01 downloads the
TabFormer data (~280 MB compressed, 2.35 GB unpacked) from IBM Box the first
time. If that download fails twice, download `transactions.tgz` by hand from the
link in notebook 01, put it at `data/TabFormer/transactions.tgz` and re-run the
cell. If `git lfs pull` fails (for example on LFS bandwidth limits), you can still
train your own model with the command below.

### Train a full model

A full run is 3,000 steps × 16 sequences × 4,096 tokens = 197M tokens, about
0.78 of a pass over the ~254M-token training corpus
([`training.md`](docs/results/training.md)). It takes about **7 hours**
at about 8k tokens/s and peaks at about 15 GB of GPU memory:

```bash
.venv/bin/python scripts/train_decoder_model_mac.py -c configs/pretrain_financial_decoder.yaml \
  --dataset.data_path data/decoder_corpus/train_corpus.txt \
  --validation_dataset.data_path data/decoder_corpus/val_corpus.txt \
  --step_scheduler.max_steps 3000 --step_scheduler.val_every_steps 250 \
  --step_scheduler.ckpt_every_steps 500 --val_batches 32 --log_every 10 \
  --rng.seed 6 --output_dir models/my-decoder \
  --checkpoint.checkpoint_dir models/my-decoder/checkpoints
```

It also saves a checkpoint every 500 steps under
`models/my-decoder/checkpoints/` (six checkpoints, about 650 MB in total). Then
re-run notebook 04 with `TFM_MODEL_DIR=models/my-decoder` set in the
environment, and notebook 05 after it; notebook 04 re-extracts embeddings
whenever the model differs from the one that made the cached ones.

The seed decides a lot, and fewer than half of the Mac runs so far came out good
(see [Results](#results)), so train a few. Fixed-id seeds 1 to 5 and 42 (the config's default, which
retrains run 2) are taken, so pick a new one such as 6. Averaging
runs, as in [Dealing with seed luck](#dealing-with-seed-luck), is a Test B
scoring option (`settle_embeddings.py combine`); notebooks 04 and 05 embed with
one model.

### Trained models in this repo

You can skip training. `git lfs pull` downloads ten checkpoints (about 1.1 GB):
all nine Mac runs in the results, and NVIDIA's shipped one.

| Folder | What it is | Token ids |
|---|---|---|
| `models/decoder-mac-3k-fixed-seed3/` | Run 2's config with training seed 3: the best fixed-id run at fraud, and notebook 04's default (116 MB) | Current |
| `models/decoder-mac-3k-fixed-seed2/` | Run 2's config with training seed 2: the second-best fixed-id run (116 MB) | Current |
| `models/decoder-mac-3k-fixed/`, `-seed1/` | Mac run 2 (the config's own seed, 42) and seed 1. Neither can be told apart from an untrained decoder at fraud (116 MB each) | Current |
| `models/decoder-mac-3k-fixed-seed4/`, `-seed5/` | Fixed seeds 4 and 5; neither can be told apart from an untrained decoder at fraud (116 MB each) | Current |
| `models/decoder-mac-3k/` | Mac run 1, the best run overall at fraud (116 MB) | Old; see [Known issues](#known-issues) |
| `models/decoder-mac-3k-seed1/`, `-seed2/` | Run 1's config with seeds 1 and 2, trained before the token-id fix (116 MB each) | Old |
| `models/decoder-foundation-model/` | NVIDIA's shipped checkpoint, which copies its input (58 MB) | Old |

Seed 3 was picked on test AP, so expect it to do a little worse on new data.
It scores higher than seed 2 (seed-averaged AP 0.281 against 0.244; +0.036
[+0.008, +0.062]). It beats all three untrained decoders tried, but not
clearly the average of the three (+0.027 [−0.002, +0.053]). Averaging three
fixed-id runs doesn't help either: only 2 of 20 such averages beat that
untrained average ([Dealing with seed luck](#dealing-with-seed-luck)).

Their training checkpoints are not included. How to retrain any run is in
[`docs/REPRODUCING.md`](docs/REPRODUCING.md#the-five-extra-runs-and-seed-averaging).

All Mac models were trained only on IBM's synthetic TabFormer transactions.
They are for learning and experiments, not for scoring real transactions.

## Results

Terms used below ([details](#how-fraud-is-measured)):

| Term | Meaning |
|---|---|
| Test A | XGBoost on notebook 05's 100k sample, with the notebook's settings and tuned ones |
| Test B | A small neural network scoring every test fraud |
| AP | Average precision, 0 to 1, higher is better |
| Seed-averaged AP | Each transaction's score averaged over 10 seeds (network heads in Test B, XGBoost models in Test A), then AP |
| Untrained decoder | The same architecture with random weights. The tables use initialisation seed 0; seeds 1 and 2 were added later ([`untrained-baseline.md`](docs/results/untrained-baseline.md)) |
| Good run | Beats the seed-0 untrained decoder on Test B with a 95% interval above zero (intervals cover which transactions are in the test set, not training randomness). A robustly good run beats all three untrained initialisations |
| Fixed-id, old-id | Trained after or before the token id fix ([Known issues](#known-issues)) |

| Claim | Test | Key number | Verdict | Details |
|---|---|---|---|---|
| Embeddings beat the same network on raw tokens (the fair test) | B | All nine runs: +0.028 to +0.191 seed-averaged AP | Shown | [Test B](#do-the-embeddings-help-with-fraud) |
| Embeddings + a network beat raw features + XGBoost | B | All nine runs: +0.078 to +0.241 (changes the classifier too) | Shown | [Test B](#do-the-embeddings-help-with-fraud) |
| Pretraining is what helps | B | 3 of 9 runs beat all three untrained decoders (4 of 9 beat seed 0) | Only for some seeds | [Test B](#do-the-embeddings-help-with-fraud) |
| A good seed can be spotted early or without labels | B | On the first six runs, no early score, geometry measure or probe separates good runs from poor | Not shown | [Seed luck](#dealing-with-seed-luck) |
| Averaging three trained seeds beats averaging untrained decoders | B | 2 of 20 sets of three fixed-id runs beat three untrained decoders averaged (0.253); 7 of 20 score below it | Not shown | [Seed luck](#dealing-with-seed-luck) |
| Embeddings add to raw features in XGBoost | A | Raw + embeddings minus raw, notebook 05's settings: −0.034 and −0.046 for Mac runs 1 and 2 (the only ones on Test A), −0.020 for NVIDIA's | Not shown (lowers it) | [Test A](#test-a-xgboost-as-in-notebook-05) |

**Bottom line:** pretrained embeddings help a neural-network head, but only
some seeds beat an untrained decoder, averaging untrained decoders is a strong
baseline, and for the three models tested on Test A
the embeddings don't help XGBoost.

### How fraud is measured

Two fraud tests appear below:

| | Test A: XGBoost | Test B: neural-network head |
|---|---|---|
| Reads the embeddings with | XGBoost, as in notebook 05 | A three-layer network |
| Trained on | 1M training rows, fraud-enriched to 2.5% (24,924 frauds) | The same 1M rows |
| Validation (picks the stopping point) | 100k sample, 87 frauds | Every validation fraud (2,109) plus 10% of legitimate rows, weighted ×10 |
| Test transactions scored | 100k sample, 112 frauds | Every test fraud (2,724) plus 10% of legitimate rows, weighted ×10 |
| Metric | AP | Weighted AP |
| Repeats | 10 XGBoost seeds | 10 head seeds (5 for the per-checkpoint curve); the raw-features baseline is a 5-seed XGBoost ensemble |
| Used for | Comparing NVIDIA's shipped model with Mac runs 1 and 2 | Comparing all nine Mac runs and the baselines |

Test B's scores run several times higher than Test A's, partly from the
network and partly from the different test rows
([`embedding-heads.md`](docs/results/embedding-heads.md)), so don't compare
numbers across the two tests.

- **AP** (average precision) is the area under the precision-recall curve, from
  0 (worst) to 1. Random guessing scores the fraud share, about 0.001.
  **Weighted AP** counts each sampled legitimate row 10 times, so it estimates
  AP on the full test split.
- **Seed-averaged AP** averages each transaction's score over the 10 seeds,
  then computes AP. It runs higher than the per-seed mean (untrained decoder:
  0.190 against 0.171), and Test B's comparisons use it.
- **Intervals** are 95% paired bootstrap intervals over test transactions (1,000
  resamples). They cover which transactions are in the test set, not the
  randomness of training. No correction is made for the 102 distinct comparisons
  on Test B ([count](docs/results/more-seeds.md#comparison-count)), so treat ones
  that only just exclude zero with care.
- **The untrained decoder** is a single random initialisation (seed 0). Every
  "good run" verdict compares against that one draw; a different draw could
  score somewhat higher or lower.

### Do the embeddings help with fraud?

Yes, when a small neural network reads them (Test B), but pretraining is only
part of the reason.

The chart shows per-seed mean AP, which runs lower than the seed-averaged AP
the table and comparisons use (the untrained decoder: 0.171 against 0.190).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fraud-heads-dark.png">
  <img src="assets/fraud-heads-light.png" alt="Fraud average precision from embeddings alone with a small neural-network head. The three old-id Mac runs score 0.287, 0.262 and 0.148, the six fixed-id Mac runs 0.250, 0.219, 0.186, 0.180, 0.157 and 0.154, an untrained decoder 0.171, tokens with no decoder 0.116, the shipped NVIDIA model 0.105 and raw features with XGBoost 0.086 (seed-averaged; the others are per-seed means)">
</picture>

**Minus untrained** is the paired difference in seed-averaged AP from the
untrained decoder, with its interval. **Verdict** is "Better" (a good run) or
"Worse" when the interval excludes zero, "Can't tell" otherwise; `more-seeds.md`
calls every run that isn't better "poor". Fixed seeds 3 to 5 were added
later ([`more-seeds.md`](docs/results/more-seeds.md)). The names each row
goes by in commands and JSON are in [`REPRODUCING.md`](docs/REPRODUCING.md).

| Run | Token ids | Seed | Per-seed mean AP | Seed-averaged AP | Minus untrained | Verdict |
|---|---|---|---|---|---|---|
| Run 1 | Old | 42 | 0.287 | 0.326 | +0.136 [+0.108, +0.165] | Better |
| Old-id seed 2 | Old | 2 | 0.262 | 0.294 | +0.102 [+0.077, +0.131] | Better |
| Fixed seed 3 | Current | 3 | 0.250 | 0.281 | +0.089 [+0.061, +0.118] | Better |
| Fixed seed 2 | Current | 2 | 0.219 | 0.244 | +0.053 [+0.029, +0.078] | Better |
| Fixed seed 4 | Current | 4 | 0.186 | 0.211 | +0.021 [−0.004, +0.047] | Can't tell |
| Fixed seed 1 | Current | 1 | 0.180 | 0.200 | +0.010 [−0.015, +0.034] | Can't tell |
| Run 2 | Current | 42 | 0.157 | 0.172 | −0.020 [−0.043, +0.004] | Can't tell |
| Fixed seed 5 | Current | 5 | 0.154 | 0.172 | −0.020 [−0.042, +0.003] | Can't tell |
| Old-id seed 1 | Old | 1 | 0.148 | 0.164 | −0.028 [−0.051, −0.005] | Worse, narrowly¹ |
| *Untrained decoder* | — | 0 | 0.171 | 0.190 | — | Baseline |
| *Tokens, no decoder* | — | — | 0.116 | 0.136 | −0.055 [−0.076, −0.035] | Baseline |
| *Shipped (NVIDIA)* | Old | — | 0.105 | 0.118 | −0.073 [−0.097, −0.048] | Worse |
| *Raw features, XGBoost* | — | — | — | 0.086 (5-seed ensemble) | Not computed | Baseline |

¹ 98.9% of bootstrap resamples fall below zero (`p_le_0` in the JSON), a
one-sided p of about 0.011. With the 51 comparisons in
`settle-embedding-result.json` corrected for, let alone the later ones, it would
not count as worse.

- **Every Mac run beats both baselines that have no decoder.** It beats the same
  network on the raw tokens by +0.028 to +0.191: the fair test, since only the
  input changes. It beats XGBoost on the raw features by +0.078 to +0.241, but
  that comparison changes the classifier too (no network was trained on the
  raw columns). NVIDIA's shipped model beats raw XGBoost (+0.033) but loses to
  the tokens baseline (−0.018 [−0.031, −0.004]).
- **But the decoder's structure does much of the work.** The untrained decoder
  alone scores 0.190, +0.055 [+0.035, +0.076] above the tokens baseline, and
  only four runs beat it. Two more random initialisations score 0.216 and
  0.212; against all three, three runs are good: run 1, old-id seed 2 and fixed
  seed 3. Fixed seed 2 is good against two of them
  ([`untrained-baseline.md`](docs/results/untrained-baseline.md)).
- **The seed matters more than the token-id fix.** Old-id and fixed-id runs
  overlap (per-seed means 0.148 to 0.287 and 0.154 to 0.250), so the fix's effect
  on fraud is not shown.
- **Next-token accuracy doesn't predict any of this:** 0.847 to 0.854 in every
  run ([`training.md`](docs/results/training.md)).

Runs were ranked on test AP; no validation-set ranking was made, so "seed 3 is
the best fixed-id run" is a test-set choice.

### Dealing with seed luck

Nothing cheap tells a good run from a poor one before scoring it on fraud
labels. On the first six runs, neither the fraud score at step 1,000
([`early-check.md`](docs/results/early-check.md)), nor six geometry measures of
the embeddings ([`seed-diagnostics.md`](docs/results/seed-diagnostics.md)), nor
linear probes for the transaction's fields and the card's recent behaviour
([`field-probe.md`](docs/results/field-probe.md)) separate them.

The obvious insurance was to **train three seeds and combine them**, either by
**joining** their embeddings into one input for a single head, or by
**averaging** the fraud scores of a head per run. On the three original fixed-id
runs, joining scored 0.236, +0.046 [+0.021, +0.072] over the untrained decoder
and −0.007 [−0.024, +0.010] against seed 2; averaging scored 0.231
([`seed-ensemble.md`](docs/results/seed-ensemble.md)). Three more seeds then
tested how often averaging works
([`more-seeds.md`](docs/results/more-seeds.md)), and two more untrained
decoders gave a like-for-like baseline for averages
([`untrained-baseline.md`](docs/results/untrained-baseline.md)):

| Question | Answer |
|---|---|
| How many runs are good? | 4 of 9 against the seed-0 untrained decoder (Wilson 95% interval 0.19 to 0.73); 3 of 9 against all three untrained decoders; fixed ids alone, 2 of 6 against seed 0 |
| How often do three seeds hold no good run? | Estimated 1 in 6 from all runs, 3 in 10 from fixed-id runs; 4 of the 20 actual sets of three fixed-id runs |
| Does a 3-run average beat the untrained decoder? | 18 of 20 sets beat seed 0 alone, but that is mostly from combining decoders. Averaging three untrained decoders scores 0.253, +0.063 [+0.044, +0.084] over seed 0 (30 heads on one decoder add only +0.005). Against that, 2 of 20 trained sets are better, both containing seeds 2 and 3, and 7 are worse |
| Does it match the best run? | Usually not: the sets average 0.244 (0.202 to 0.290) against seed 3's 0.281, and all six averaged score −0.028 [−0.048, −0.009] below it |
| So is combining seeds worth it? | Not shown. Most of what averaging gains, averaging untrained decoders gains too; the gain from pretraining shows only in the good runs |

Seed 3 was picked on test AP, which flatters it slightly. More detail, including the score at each training
checkpoint, is in
[`settle-embedding-result.md`](docs/results/settle-embedding-result.md); the
first version of this test, on the 100k sample, is in
[`embedding-heads.md`](docs/results/embedding-heads.md).

### Test A: XGBoost, as in notebook 05

Mac runs 1 and 2 used the same config and seed (42). Run 2 is run 1 plus the
token id fix. Training metrics for all nine Mac runs are in
[`training.md`](docs/results/training.md), taken from the training logs (not
tracked).

| | Shipped (NVIDIA) | Mac run 1 (old ids) | Mac run 2 (fixed ids) |
|---|---|---|---|
| Validation loss | — (copies input) | 0.4837 | 0.4803 |
| Next-token accuracy | 0.008 | 0.851 | 0.854 |
| Test A fraud AP, embeddings only, notebook 05's XGBoost settings | 0.015 ± 0.002 | 0.034 ± 0.008 | 0.021 ± 0.001 |
| Test A fraud AP, embeddings only, tuned XGBoost settings | 0.016 ± 0.002 | 0.072 ± 0.005 | 0.029 ± 0.004 |
| Test A fraud AP, raw + embeddings, notebook 05's settings | 0.078 ± 0.027 | 0.060 ± 0.020 | 0.046 ± 0.020 |
| Raw + embeddings minus raw, notebook 05's settings, seed-averaged, paired bootstrap | −0.020 [−0.047, −0.00008] | −0.034 [−0.062, −0.011] | −0.046 [−0.079, −0.019] |

For comparison, raw features alone score 0.114 ± 0.027 on Test A with notebook
05's settings, and 0.084 ± 0.031 tuned: higher than any embeddings-only number,
and adding embeddings to raw features lowers the score (for the shipped model
the interval only just excludes zero: its upper bound is −0.00008). The last row
is computed on seed-averaged predictions, so it is not the difference of the
mean rows.

<details>
<summary>A chart of this table, and how to read its rows</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
  <img src="assets/results-light.png" alt="Next-token accuracy and embeddings-only fraud average precision for the shipped model and both Mac runs">
</picture>

- **Next-token accuracy** is how often the model's top guess for the next token
  is right, at every position of held-out validation sequences. Fields always
  come in the same order, so part of it is easy (the `<sep>` token, or which
  field comes next). It mainly shows the model predicts rather than copies: a
  trained Mac model's top guess equals the current token 22% of the time, the
  shipped checkpoint's 100%.
- **The AP rows** are mean ± std over 10 XGBoost seeds
  (`scripts/eval_embedding_robustness.py`). "Notebook 05's settings" are its
  XGBoost hyperparameters; "tuned" picks them from a 12-configuration search on
  validation AP. In `embedding-robustness.json`, the keys `A` and `B` (and the
  suffixes `_A` and `_B`) mean notebook 05's settings and tuned; they are not
  Test A and Test B.

</details>

On Test A the Mac embeddings carry more fraud signal than the shipped model's,
and run 1's more than run 2's. Test B above shows that seeds alone spread as
widely as that gap, so the id fix's effect on it is not shown.

### What notebook 05's benchmark can't show

Notebook 05 compares raw features against raw features plus embeddings on a
single seed, and that comparison can't be trusted in either direction. Three
follow-up evaluations show that this benchmark, which feeds embeddings to
XGBoost, can't measure whether they add to the raw features.

<details>
<summary>The three follow-up evaluations, and why the benchmark can't measure it</summary>

- [`embedding-robustness.md`](docs/results/embedding-robustness.md): over 10
  XGBoost seeds, the notebook's single-seed "lift" disappears.
- [`history-embeddings.md`](docs/results/history-embeddings.md): embedding each
  transaction with its card's previous 20 transactions is inconclusive.
- [`full-split-evaluation.md`](docs/results/full-split-evaluation.md): scoring
  on every validation and test fraud doesn't fix it.

Why the benchmark can't measure it:

- **Scores are unstable.** Test AP is low and moves about ±0.03 with tree count
  and seed, as much as the differences being measured.
- **Few frauds are scored.** The 100k evaluation samples keep about 4% of the
  frauds in the full validation and test splits.
- **The baseline memorizes IDs.** Removing the User, Card, Year and Merchant
  Name columns halves the raw features' AP.
- **Good features don't reliably help.** Hand-made history features that
  clearly separate fraud in training often lower the test score.

That is why Test B scores every test fraud and reads the embeddings with a
neural network instead.

</details>

## Reproducing the results

[`docs/REPRODUCING.md`](docs/REPRODUCING.md) has every command, in order, with
times and prerequisites:

| Goal | Time | Section |
|---|---|---|
| Test A and its follow-ups | About 4 hours | [Steps 1 to 3](docs/REPRODUCING.md#reproducing-the-results) |
| Test B for the first six models, and combining them | About 1.75 hours | [Test B](docs/REPRODUCING.md#test-b-the-neural-network-head-test) |
| The five extra runs, and seed averaging | About 1 hour (about 35 more to retrain them) | [The five runs](docs/REPRODUCING.md#the-five-extra-runs-and-seed-averaging) |
| Two more untrained decoders and their average | About 1.5 hours | [`untrained-baseline.md`](docs/results/untrained-baseline.md#reproduce) |

The commands write to a new `results-mine/` folder, to compare with the
committed `docs/results/`.

## Running on an NVIDIA GPU

NVIDIA's original path is unchanged. You need one A100 (80 GB) or H100, 32 GB
of RAM, Ubuntu 22.04+, and the
[NeMo Framework container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo)
25.09.01 or later.

```bash
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  --shm-size=8g \
  -p 8888:8888 \
  --ulimit memlock=-1 \
  nvcr.io/nvidia/nemo:25.09.01

# inside the container
git config --global --add safe.directory /workspace
apt-get update && apt-get install -y git-lfs
git lfs install && git lfs pull
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

Open the URL Jupyter prints and run notebooks 01–05 in order. Each notebook
installs its own dependencies.

NVIDIA's diagram of the original pipeline:

![NVIDIA's architecture diagram of the original pipeline](assets/architecture_diagram.png)

> **Warning:** the NeMo training path (`scripts/train_decoder_model.py`) still
> has the label-shift bug described in [Known issues](#known-issues), so a
> model trained that way learns to copy its input. This port has not been
> tested on an NVIDIA GPU.

## Repo map

| Path | Contents |
|---|---|
| `01`–`05_*.ipynb` | The five notebooks |
| `src/tokenizer/` | Modular tokenizer; `_backend.py` picks cuDF/CuPy or pandas/NumPy |
| `src/clm_data.py`, `src/decoder_inference.py` | Training data loading and embedding extraction |
| `scripts/train_decoder_model_mac.py` | Trainer for the Mac GPU (MPS) |
| `scripts/train_decoder_model.py` | NVIDIA's NeMo trainer |
| `scripts/eval_embedding_robustness.py`, `scripts/eval_history.py`, `scripts/extract_history_embeddings.py`, `scripts/eval_full.py` | The ten-seed, card-history and full-split XGBoost evaluations (Test A and its follow-ups) |
| `scripts/eval_embedding_heads.py` | The first neural-network head test, on the 100k sample |
| `scripts/settle_embeddings.py` | Test B: embedding, heads, baselines, paired comparisons and seed combining (`combine`) |
| `scripts/plot_settle.py` | Test B's charts: `assets/fraud-heads-*.png` and the checkpoint curve |
| `scripts/seed_diagnostics.py`, `scripts/field_probe.py` | The label-free checks for telling good seeds from poor ones |
| `scripts/more_seeds_report.py` | The good-run rate over all runs, and averages over sets of fixed-id runs |
| `scripts/draw_pipeline.py`, `scripts/plot_results.py` | Redraw the README's pipeline diagram and results chart, in light and dark versions |
| `models/` | The nine Mac-trained models and NVIDIA's shipped checkpoint (Git LFS) |
| `tests/test_vocab.py` | Checks that no two tokens share an id |
| `configs/pretrain_financial_decoder.yaml` | Model and training settings |
| `docs/REPRODUCING.md` | Every command for rerunning the evaluations |
| `docs/results/` | Evaluation write-ups and raw numbers |
| `docs/plans/` | The plan written before each piece of work |
| `docs/class-explainer.html` | An illustrated explainer of the model for undergraduates; download it and open it in a browser |
| `requirements-mac.txt` | Pinned Mac dependencies, including pytest |
| `requirements.txt`, `Pipfile`, `Pipfile.lock` | NVIDIA's dependencies for the GPU path |
| `.github/workflows/ci.yml` | NVIDIA's CI: runs the notebooks in the NeMo container on a GPU. The Mac path has no CI; `tests/` is run by hand |

## Model architecture

| Parameter | Value |
|---|---|
| Architecture | Llama (decoder-only transformer) |
| Parameters | ~29M |
| Hidden size | 512 |
| Layers | 8 |
| Attention | Grouped Query Attention (8 query heads, 2 KV heads) |
| Context window | 8,192 tokens (RoPE) |
| Activation | SwiGLU |
| Normalization | RMSNorm |
| Vocabulary | 6,251 domain-specific tokens |

In the training text each transaction is 13 tokens: 12 fields plus `<sep>`. For
embedding, one transaction is wrapped as `<bos>`, its 12 fields and `<eos>`. To change the
model, edit `configs/pretrain_financial_decoder.yaml`. To fit a different
transaction schema, add or replace components in `src/tokenizer/`.

## Software

- **On a Mac:** PyTorch (MPS), HuggingFace Transformers, pandas, NumPy,
  scikit-learn, umap-learn, XGBoost, papermill. Versions are pinned in
  `requirements-mac.txt`.
- **On an NVIDIA GPU:** NVIDIA NeMo AutoModel, RAPIDS (cuDF, cuML), CuPy,
  PyTorch, XGBoost.

Setup downloads third-party open source software. Review those projects'
license terms before use.

## Credits and license

- **Original code:** NVIDIA's
  [transaction-foundation-model](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model)
  developer example, licensed under Apache 2.0. The changes made here are listed
  under [What's different](#whats-different-from-nvidias-original). Each
  NVIDIA file that was changed carries a notice saying so in its license header.
- **License:** [Apache License, Version 2.0](LICENSE), unless otherwise noted.
- **Data:** the synthetic credit card transactions from IBM's
  [TabFormer](https://github.com/IBM/TabFormer) project, downloaded by notebook
  01 and governed by its own terms.

## Contributing

Issues and pull requests are welcome. Bugs in NVIDIA's original code are best
reported to
[NVIDIA's repo](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model)
as well. For security problems, see [`SECURITY.md`](SECURITY.md).
