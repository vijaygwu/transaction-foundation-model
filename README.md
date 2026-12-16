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

**Key findings.** In short: pretraining runs fine on a Mac, and its embeddings
help a small neural network catch fraud, but how much depends on luck of the
random seed, and an untrained decoder gets much of the way there.

Terms used throughout ([details](#how-fraud-is-measured)):
**Test A** is XGBoost on notebook 05's 100k sample, with the notebook's
settings and tuned ones; **Test B** is a small neural network scoring every
test fraud. Both report average precision (AP).
The **untrained decoder** has the same architecture with random weights. A
**good run** beats it with a 95% interval above zero. **Seed-averaged AP**
averages each transaction's score over the 10 seeds (network heads in Test B,
XGBoost models in Test A) before computing AP.

- **Pretraining works on a Mac:** about 7 hours per run on an M5 Pro, and the
  model predicts the next token instead of copying the current one.
- **The embeddings help a small neural network catch fraud** (Test B), but not
  XGBoost (Test A). An untrained decoder gets much of the gain, and only 4 of 9
  Mac runs beat it.
- **Which run comes out good is down to the seed.** Averaging three seeds is
  the insurance, though not a guarantee: 2 of 20 sets of three still don't beat
  the untrained decoder ([details](#dealing-with-seed-luck)).

The [Results](#results) table gives the numbers.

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
- **XGBoost scores vary on CPU.** XGBoost draws different random numbers on CPU
  than on GPU, and the 100k evaluation sample holds only 112 test frauds, so
  average precision moves a lot between seeds.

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
git lfs pull                         # the five checkpoints (~520 MB); a no-op if clone fetched them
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

Notebook 04 embeds with `models/decoder-mac-3k-fixed-seed2`, the best fixed-id
run in this repo at fraud, unless `TFM_MODEL_DIR` names another model folder
(see [Trained models](#trained-models-in-this-repo)).

**What success looks like:**

- Notebook 03 prints `PASS: the model scores the next token higher than the
  current one`.
- Notebook 05, with the default seed-2 embeddings, ends with a results summary.
  On an M5 Pro it showed test AP of about 0.06 for raw features, 0.01 for
  embeddings alone and 0.16 for the two combined.

Each of those is one XGBoost seed on a small test set (Test A), so expect
differences of a few hundredths on other machines, and don't read the combined
number as a real gain; see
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
  --rng.seed 42 --output_dir models/my-decoder \
  --checkpoint.checkpoint_dir models/my-decoder/checkpoints
```

It also saves a checkpoint every 500 steps under
`models/my-decoder/checkpoints/` (six checkpoints, about 650 MB in total). Then
re-run notebook 04 with `TFM_MODEL_DIR=models/my-decoder` set in the
environment, and notebook 05 after it; notebook 04 re-extracts embeddings
whenever the model differs from the one that made the cached ones. Seed 42 is
the config's default; since the seed decides a lot (see [Results](#results)),
consider averaging the three fixed-id models in this repo (safer, though it
scores 0.231 against seed 2's 0.244), or training new runs with seeds 3 and up
(seeds 1 and 2 are already here). Fewer than half of
the Mac runs so far came out good.

### Trained models in this repo

You can skip training. `git lfs pull` downloads five checkpoints, four of them
trained on a Mac:

| Folder | What it is | Token ids |
|---|---|---|
| `models/decoder-mac-3k-fixed-seed2/` | Run 2's config with training seed 2: the best fixed-id run in this repo at fraud, and notebook 04's default (116 MB) | Current |
| `models/decoder-mac-3k-fixed/`, `-seed1/` | Mac run 2 (the config's own seed, 42) and seed 1. Neither can be told apart from an untrained decoder at fraud (116 MB each) | Current |
| `models/decoder-mac-3k/` | Mac run 1, kept so the results can be reproduced (116 MB) | Old; see [Known issues](#known-issues) |
| `models/decoder-foundation-model/` | NVIDIA's shipped checkpoint, which copies its input (58 MB) | Old |

Seed 2 was picked on test AP, so expect it to do a little worse on new data.
Averaging the three fixed-id runs here is the safer choice, at some cost: it
scores 0.231 against seed 2's 0.244 (−0.013 [−0.029, +0.003]). See [Dealing with
seed luck](#dealing-with-seed-luck).

Five runs in the results are not included, to keep the download small:

- **Fixed-id seeds 3, 4 and 5.** Seed 3 scores higher than seed 2 (seed-averaged
  AP 0.281 against 0.244; +0.036 [+0.008, +0.062]). Train them from the
  current code as in [Train a full model](#train-a-full-model), with
  `--rng.seed 3` (or 4, 5) and `--output_dir models/decoder-mac-3k-fixed-seed3`
  (and so on): the scoring commands expect that folder.
- **Old-id seeds 1 and 2** (run 1's ids). Train them with `--rng.seed 1` or `2`
  from a worktree at commit `148aa2d` into `models/decoder-mac-3k-seed1` (or
  `-seed2`), as in [`docs/plans/old-vocab-arm.md`](docs/plans/old-vocab-arm.md).

All Mac models were trained only on IBM's synthetic TabFormer transactions.
They are for learning and experiments, not for scoring real transactions.

## Results

| Claim | Test | Key number | Verdict | Details |
|---|---|---|---|---|
| Embeddings + a neural network beat raw features + XGBoost | B | All nine Mac runs +0.078 to +0.241 seed-averaged AP; against the same network on tokens with no decoder, +0.028 to +0.191 | Shown | [Test B](#do-the-embeddings-help-with-fraud) |
| Pretraining is what helps | B | 4 of 9 runs beat an untrained decoder | Only for some seeds | [Test B](#do-the-embeddings-help-with-fraud) |
| A good seed can be spotted early or without labels | B | On the first six runs, step-1,000 score: Spearman 0.83, but good and poor overlap; 6 geometry measures and 2 probes don't separate them | Not shown | [Seed luck](#dealing-with-seed-luck) |
| Averaging three seeds is a safe bet | B | 18 of 20 sets of three beat an untrained decoder; 19 of 20 score below the best fixed-id run (mean of the sets 0.244, seed 3 0.281) | Safer than one seed, usually below the best | [Seed luck](#dealing-with-seed-luck) |
| Embeddings add to raw features in XGBoost | A | Raw + embeddings minus raw, notebook 05's settings: −0.020 to −0.046 seed-averaged AP | Not shown (lowers it) | [Test A](#test-a-xgboost-as-in-notebook-05) |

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

- **Fraud AP** (average precision) is the area under the precision-recall curve,
  from 0 to 1, higher is better. Guessing at random scores the share of fraud,
  about 0.001 here.
- **Weighted AP** (Test B) counts each sampled legitimate row 10 times to undo the
  10% sampling, so it estimates AP on the full test split.
- **Seed-averaged scores.** Test B's comparisons average each transaction's score
  over the 10 head seeds first, then compute AP. That gives higher APs than the
  mean of the per-seed APs (the untrained decoder: 0.190 against 0.171).
- **Intervals** are 95% paired bootstrap intervals over test transactions (1,000
  resamples). They cover which transactions happen to be in the test set, not
  the randomness of pretraining or of the heads, and no correction is made for
  the 103 comparisons on Test B, so treat ones that only just exclude zero with
  care. They are:
  - 51 in the head test: 33 against the raw-feature and token baselines and 18
    between heads (`diffs` and `mlp_pairs` in
    [`settle-embedding-result.json`](docs/results/settle-embedding-result.json));
  - 14 in the seed-combining study
    ([`seed-ensemble.json`](docs/results/seed-ensemble.json));
  - 38 in the more-seeds study: 16 for the new runs and 22 for averaged sets
    ([`more-seeds.json`](docs/results/more-seeds.json)).

### Do the embeddings help with fraud?

Yes, when a small neural network reads them (Test B). Pretraining itself is less
clearly the reason.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fraud-heads-dark.png">
  <img src="assets/fraud-heads-light.png" alt="Fraud average precision from embeddings alone with a small neural-network head. The three old-id Mac runs score 0.287, 0.262 and 0.148, the six fixed-id Mac runs 0.250, 0.219, 0.186, 0.180, 0.157 and 0.154, an untrained decoder 0.171, tokens with no decoder 0.116, the shipped NVIDIA model 0.105 and raw features with XGBoost 0.086 (seed-averaged; the others are per-seed means)">
</picture>

Nine Mac runs on Test B; fixed seeds 3 to 5 were added later
([`more-seeds.md`](docs/results/more-seeds.md)). The two AP kinds are defined
[above](#how-fraud-is-measured). **Minus untrained** is the paired difference in
seed-averaged AP from the untrained decoder, as a bootstrap mean with its
interval. **Verdict** is "Better" or "Worse" when the interval excludes zero and
"Can't tell" when it includes zero.

| Run | Token ids | Seed | In this repo | Per-seed mean AP | Seed-averaged AP | Minus untrained | Verdict |
|---|---|---|---|---|---|---|---|
| Run 1 | Old | 42 | Yes | 0.287 | 0.326 | +0.136 [+0.108, +0.165] | Better |
| Old-id seed 2 | Old | 2 | No | 0.262 | 0.294 | +0.102 [+0.077, +0.131] | Better |
| Fixed seed 3 | Current | 3 | No | 0.250 | 0.281 | +0.089 [+0.061, +0.118] | Better |
| Fixed seed 2 | Current | 2 | Yes | 0.219 | 0.244 | +0.053 [+0.029, +0.078] | Better |
| Fixed seed 4 | Current | 4 | No | 0.186 | 0.211 | +0.021 [−0.004, +0.047] | Can't tell |
| Fixed seed 1 | Current | 1 | Yes | 0.180 | 0.200 | +0.010 [−0.015, +0.034] | Can't tell |
| Run 2 | Current | 42 | Yes | 0.157 | 0.172 | −0.020 [−0.043, +0.004] | Can't tell |
| Fixed seed 5 | Current | 5 | No | 0.154 | 0.172 | −0.020 [−0.042, +0.003] | Can't tell |
| Old-id seed 1 | Old | 1 | No | 0.148 | 0.164 | −0.028 [−0.051, −0.005] | Worse, narrowly¹ |
| *Untrained decoder* | — | 0 | Made by `random-init` | 0.171 | 0.190 | — | Baseline |
| *Tokens, no decoder* | — | — | — | 0.116 | 0.136 | Not computed | Baseline |
| *Shipped (NVIDIA)* | Old | — | Yes | 0.105 | 0.118 | −0.073 [−0.097, −0.048] | Worse |
| *Raw features, XGBoost* | — | — | — | — | 0.086 (5-seed ensemble) | Not computed | Baseline |

¹ 98.9% of bootstrap resamples fall below zero (`p_le_0` in the JSON), a
one-sided p of about 0.011. With the 51 comparisons in
`settle-embedding-result.json` corrected for, let alone the later ones, it would
not count as worse.

- **Embeddings + a neural network beat raw features + XGBoost.** All nine Mac
  runs score above XGBoost on the raw features (seed-averaged AP 0.086), by
  +0.078 to +0.241 in seed-averaged AP, with intervals above zero. That changes
  the model as well as the input. The like-for-like comparison, the same network
  learning its own vectors from the raw tokens with no decoder (seed-averaged AP
  0.136; per-seed mean 0.116), is beaten by every Mac run too, by +0.028 to
  +0.191. A neural network on the raw columns wasn't tested.
- **Much of that comes from the decoder's structure.** The untrained decoder
  scores 0.190 in seed-averaged AP on its own.
- **Pretraining adds to it in under half the runs.** Four of nine runs beat the
  untrained decoder, four can't be told apart from it and one is narrowly below
  it.
- **The training seed matters more than the token-id fix.** The old-id runs
  span 0.148 to 0.287 and the fixed-id runs 0.154 to 0.250 (per-seed means).
  The ranges overlap, so whether the fix changed embedding quality is not shown.
- **Next-token accuracy doesn't predict any of this.** It is 0.847 to 0.854 in
  every Mac run ([`training.md`](docs/results/training.md)).

These rankings are on test AP. No validation-set comparison of the runs was
made, so "seed 3 is the best fixed-id run" and "seed 2 is the best in this
repo" are choices made on the test set.

### Dealing with seed luck

Four of nine runs beat the untrained decoder, and none of three kinds of cheap
check tells which before scoring them on fraud labels (the checks used the
first six runs):

- **Not early:** the fraud score at step 1,000 doesn't reliably predict the final
  one ([`early-check.md`](docs/results/early-check.md)).
- **Not from the embeddings' shape:** six geometry measures (effective rank,
  anisotropy and others) don't separate good runs from poor ones
  ([`seed-diagnostics.md`](docs/results/seed-diagnostics.md)).
- **Not from how much detail they keep:** linear probes for the transaction's
  fields and the card's recent behaviour don't either; one poor run scores
  highest on both ([`field-probe.md`](docs/results/field-probe.md)).

The best answer so far is insurance: **train three seeds and combine them.**
There are two ways to combine runs. **Joining** puts the runs' embeddings side
by side as one input to a single head. **Averaging** trains a head on each
run and averages their fraud scores. The first test joined the three original
fixed-id runs. That scored 0.236: +0.046 [+0.021, +0.072] over the
untrained decoder, and −0.007 [−0.024, +0.010] against seed 2, the best fixed-id run at
the time. Averaging the same three scored 0.231
([`seed-ensemble.md`](docs/results/seed-ensemble.md)). The later tests below use
averaging, since it needs no new head.

Three more fixed-id seeds (3, 4 and 5) then tested how often this works
([`more-seeds.md`](docs/results/more-seeds.md)):

- **Good runs are 4 of 9** (Wilson 95% interval 0.19 to 0.73), so about 1 in 6
  sets of three seeds holds no good one (0.02 to 0.53). Counting fixed-id runs
  alone, the ids you'd train with today, good runs are 2 of 6 (0.10 to 0.70),
  which puts the estimate at about 1 in 3 (0.03 to 0.74). Of the 20 actual sets
  of three fixed-id runs, 4 hold no good run (1 in 5).
- **Averaging three fixed-id runs' fraud scores beats the untrained decoder in
  18 of the 20 possible sets.** The two that don't hold only poor runs; two
  other all-poor sets still beat it, narrowly.
- **Averaging usually costs some score against the best fixed-id run.** All six
  fixed-id runs averaged score 0.252, −0.028 [−0.048, −0.009] below seed 3
  alone. The 20 sets of three average 0.244 (0.202 to 0.290); only the best set
  (seeds 2, 3 and 4) scores above seed 3's 0.281, and that set wasn't tested
  against it. Seed 3 was picked on test AP, so these comparisons flatter it
  slightly.
- **Part of the gain may be ensemble size:** a 3-run average combines 30 heads,
  and the untrained decoder's score 10.

Details, intervals and the score at each training checkpoint:
[`settle-embedding-result.md`](docs/results/settle-embedding-result.md); for
whether the step-1,000 score picks good runs, see
[`early-check.md`](docs/results/early-check.md) instead. The first version of
this test, on the 100k sample:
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
  validation AP. In `embedding-robustness.json`, keys ending `_A` mean notebook
  05's settings and `_B` mean tuned; they are not Test A and Test B.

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

| Goal | Steps | Time | Output |
|---|---|---|---|
| Test A and its follow-ups | Steps 1 to 3 below | About 4 hours | `results-mine/embedding-robustness.json`, `results-mine/history-embeddings.json`, `results-mine/full-split-evaluation.json` |
| Test B for the models in the repo | [Test B](#test-b-the-neural-network-head-test) | 1.25 to 1.5 hours, with its prerequisites | `results-mine/settle-embedding-result.json` |
| The other five runs and seed averaging | [The five runs not in the repo](#the-five-runs-not-in-the-repo-and-seed-averaging) | About 35 hours of training, then 1 hour | `results-mine/more-seeds.json` |

Before you start:

- Run notebooks 01 and 02, for the data splits and the tokenizer. Notebook 04
  isn't needed: the scripts extract their own embeddings.
- Run `git lfs pull` to get the models, or train your own.
- Checkpoints trained before the fix (NVIDIA's shipped one and run 1) need
  `--old-vocab`.

The steps below take about 4 hours on an M5 Pro, most of it the two
history-embedding extractions. They write to a new folder, `results-mine/`;
compare its JSON files with the committed ones in `docs/results/`. Don't point
`--out` at the committed files: `eval_full.py evaluate` and `settle_embeddings.py
heads` skip every entry already in their output file, so they would reproduce
nothing (and the later steps would fail on missing prediction files).

```bash
PY=.venv/bin/python; R=results-mine; mkdir -p $R

# 1. Ten-seed evaluation of single-transaction embeddings
#    extract: ~4 min per model; evaluate: ~35 min
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-foundation-model --out data/embeddings_shipped --old-vocab
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-mac-3k --out data/embeddings_run1 --old-vocab
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-mac-3k-fixed --out data/embeddings_run2
$PY scripts/eval_embedding_robustness.py evaluate \
  --embed shipped=data/embeddings_shipped run1=data/embeddings_run1 run2=data/embeddings_run2 \
  --out $R/embedding-robustness.json

# 2. Embeddings with card history
#    timeline: a few minutes; embed: ~80 min per model; eval_history: ~20 min
$PY scripts/extract_history_embeddings.py timeline
$PY scripts/extract_history_embeddings.py embed --model models/decoder-mac-3k --out data/embeddings_hist_run1 --old-vocab
$PY scripts/extract_history_embeddings.py embed --model models/decoder-mac-3k-fixed --out data/embeddings_hist_run2
$PY scripts/eval_history.py --embed run1=data/embeddings_hist_run1 run2=data/embeddings_hist_run2 \
  --out $R/history-embeddings.json

# 3. Every validation and test fraud (needs step 2's timeline): a few minutes
$PY scripts/eval_full.py sample
$PY scripts/eval_full.py evaluate --cells raw raw_hist --out $R/full-split-evaluation.json
```

### Test B, the neural-network head test

Most findings rest on Test B. You don't need step 2's history embeddings or
`eval_history` for it, only these, about 15 minutes in all:

- step 1's `extract` for run 1, which writes `data/embeddings_run1`; its rows
  and labels are reused, so keep that folder name;
- step 2's `timeline`;
- step 3's `sample`, and `evaluate`, which writes the raw-feature predictions
  that `compare` reads (`--cells raw` is enough:
  `$PY scripts/eval_full.py evaluate --cells raw --out $R/full-split-evaluation.json`).

Then the block below takes about 1 to 1.3 hours: six embeddings at 5 to 9
minutes each, then about 25 minutes for the heads and comparisons. It
reproduces the rows marked "In this repo" in the
[Test B table](#do-the-embeddings-help-with-fraud), with their comparisons
against the untrained decoder, raw features and tokens with no decoder:

```bash
S=scripts/settle_embeddings.py; J=$R/settle-embedding-result.json
$PY $S random-init --out data/embeddings_full/random_model
$PY $S embed --name random --model data/embeddings_full/random_model
$PY $S embed --name run1 --model models/decoder-mac-3k --old-vocab
$PY $S embed --name run2 --model models/decoder-mac-3k-fixed
$PY $S embed --name run2_seed1 --model models/decoder-mac-3k-fixed-seed1
$PY $S embed --name run2_seed2 --model models/decoder-mac-3k-fixed-seed2
$PY $S embed --name shipped --model models/decoder-foundation-model --old-vocab
$PY $S heads --tokens --names run1 run2 shipped random run2_seed1 run2_seed2 --out $J
$PY $S compare --out $J                        # against raw XGBoost and tokens, no decoder
$PY $S pairs --out $J run2_seed2-random run2_seed1-random run2-random run1-random shipped-random
```

Combining the three fixed-id runs in the repo (0.236 joined, 0.231 averaged;
[`seed-ensemble.md`](docs/results/seed-ensemble.md)) reuses those embeddings,
in about 10 minutes:

```bash
E=$R/seed-ensemble.json
$PY $S combine --name fix3_cat --from run2 run2_seed1 run2_seed2 --how cat --out $E
$PY $S heads --names fix3_cat --out $E
$PY $S combine --name fix3_avg --from run2 run2_seed1 run2_seed2 --how avg --out $E
$PY $S pairs --out $E fix3_cat-random fix3_cat-run2_seed2 fix3_avg-random fix3_avg-run2_seed2
```

### The five runs not in the repo, and seed averaging

The other three Test B rows, and the seed-averaging numbers (4 of 9 good, 18 of
20 sets, 0.244), need five more models, about 35 hours of training:

- **Old-id seeds 1 and 2:** train from a worktree at commit `148aa2d` (your
  clone must include that commit), as in
  [`docs/plans/old-vocab-arm.md`](docs/plans/old-vocab-arm.md), into
  `models/decoder-mac-3k-seed1` and `-seed2`. The plan checks the setup against
  run 1's log, which isn't tracked: with seed 42 the training loss should be
  8.9268 at step 1, 7.0970 at step 10 and 6.3679 at step 20.
- **Fixed seeds 3, 4 and 5:** train from the current code with the command in
  [Train a full model](#train-a-full-model), `--rng.seed 3` (4, 5) and
  `--output_dir models/decoder-mac-3k-fixed-seed3` (and so on).

Then, after the block above (which leaves the untrained decoder's predictions
in place):

```bash
for s in 1 2; do $PY $S embed --name run1_seed$s --model models/decoder-mac-3k-seed$s --old-vocab; done
for s in 3 4 5; do $PY $S embed --name run2_seed$s --model models/decoder-mac-3k-fixed-seed$s; done
$PY $S heads --names run1_seed1 run1_seed2 --out $J
$PY $S compare --out $J                        # adds the two old-id seeds' baseline comparisons
$PY $S pairs --out $J run1_seed1-random run1_seed2-random

M=$R/more-seeds.json
$PY $S heads --names run2_seed3 run2_seed4 run2_seed5 --out $M
$PY $S compare --out $M
$PY $S pairs --out $M run2_seed3-random run2_seed4-random run2_seed5-random run2_seed3-run2_seed2
$PY scripts/more_seeds_report.py --out $M     # needs all nine runs' predictions: rates, 20 sets, all six
```

The other comparisons between runs are at the end of
[`settle-embedding-result.md`](docs/results/settle-embedding-result.md) and
[`more-seeds.md`](docs/results/more-seeds.md). The commands there write to the
committed JSON files; replace those paths with `$J` and `$M` from above.

### Other notes

Step 3 stops at the raw and raw + history comparison on purpose. The plan
required history features to beat raw features before any embedding was scored
on the new rows, and they didn't, so the embedding steps
(`eval_full.py embed-single` and `embed-hist`) were never run.

The geometry and probe studies reuse Test B's embeddings; their commands are in
each write-up and plan. The early check and the per-checkpoint curve also need
each run's intermediate checkpoints, which aren't published (about 650 MB per
run): retrain with `--step_scheduler.ckpt_every_steps 500`, as in the training
command above, to get them.

Each script's docstring lists its other options. The plans behind each
evaluation are in [`docs/plans/`](docs/plans/).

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
| `models/` | The four Mac-trained models and NVIDIA's shipped checkpoint (Git LFS) |
| `tests/test_vocab.py` | Checks that no two tokens share an id |
| `configs/pretrain_financial_decoder.yaml` | Model and training settings |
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
