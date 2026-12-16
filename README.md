# Transaction Foundation Model on Apple Silicon

**Train a transaction foundation model on your Mac: an Apple silicon port of
NVIDIA's
[developer example](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model).**

It pretrains a small decoder-only transformer (~29M
parameters) on tokenized card transactions, extracts embeddings, and tests them
on fraud detection with XGBoost. All five notebooks run on an Apple Silicon Mac
with no NVIDIA GPU. The same code still uses RAPIDS, CUDA and NeMo when it finds
them.

This repo is based on NVIDIA's code (Apache 2.0). It is not maintained by or
affiliated with NVIDIA.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
  <img src="assets/pipeline-light.svg" alt="The pipeline on a Mac in five stages: data, tokenizer, foundation model, embeddings and use case. A training path leads to the trained decoder; an inference path leads to fraud detection, with other uses marked as not tested here">
</picture>

The pipeline as it runs on a Mac. NVIDIA's diagram of the original is
[below](#running-on-an-nvidia-gpu).

**Contents:** [What's different](#whats-different-from-nvidias-original) ·
[Quickstart on a Mac](#quickstart-on-a-mac) · [Results](#results) ·
[Running on an NVIDIA GPU](#running-on-an-nvidia-gpu) · [Repo map](#repo-map) ·
[Known issues](#known-issues) · [Model architecture](#model-architecture) ·
[Software](#software) · [Credits and license](#credits-and-license) ·
[Contributing](#contributing)

## What's different from NVIDIA's original

| Change | Details |
|---|---|
| Runs on a Mac | pandas, NumPy and scikit-learn stand in for cuDF, CuPy and cuML; training runs on the Mac GPU (MPS); XGBoost runs on CPU |
| Label-shift bug found | NVIDIA's shipped checkpoint copies its input instead of predicting the next token. The Mac trainer fixes this; NVIDIA's training path still has it |
| Token id collision fixed | `MONTH_12` and `CARD_0` shared an id. Fixed, with a test |
| Four trained models included | 3,000 steps each, about 7 hours on an M5 Pro; download them with `git lfs pull` |
| Three extra fraud evaluations | Scripts and write-ups in [`docs/results/`](docs/results/) |

Details on both bugs are under [Known issues](#known-issues).

## Quickstart on a Mac

### Setup (once)

```bash
brew install uv git-lfs libomp      # libomp is required by XGBoost on macOS
git lfs install && git lfs pull      # the five trained models (~520 MB)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
.venv/bin/jupyter notebook           # or run headless with papermill, below
```

### Run the notebooks in order

```bash
mkdir -p notebook_output
for nb in 01_dataset_baseline 02_seq_preproc_tokenization 03_foundation_model_training \
          04_inference_embedding_extraction 05_xgboost_fraud_detection; do
  .venv/bin/python -m papermill $nb.ipynb notebook_output/$nb.ipynb --cwd .
done
```

| # | Notebook | What it does | Time | Peak memory |
|---|---|---|---|---|
| 1 | `01_dataset_baseline.ipynb` | Loads the TabFormer data, splits it by date, trains an XGBoost baseline | ~1 min | ~12 GB |
| 2 | `02_seq_preproc_tokenization.ipynb` | Builds the tokenizer and the tokenized training text | ~2 min | ~19 GB |
| 3 | `03_foundation_model_training.ipynb` | Runs a 30-step training demo and checks the model isn't copying its input | ~5 min | ~15 GB |
| 4 | `04_inference_embedding_extraction.ipynb` | Extracts 512-dimensional embeddings for ~1.2M transactions | ~5 min | |
| 5 | `05_xgboost_fraud_detection.ipynb` | Compares XGBoost on raw features, embeddings, and both | ~1–2 min | ~7 GB |

Times were measured on an M5 Pro with 48 GB. Notebook 01 downloads the
TabFormer data (~280 MB compressed, 2.35 GB unpacked) the first time.

### Train a full model

A full run is 3,000 steps × 16 sequences × 4,096 tokens, about 0.75 of a pass
over the training data. It takes about **7 hours** at about 8k tokens/s:

```bash
.venv/bin/python scripts/train_decoder_model_mac.py -c configs/pretrain_financial_decoder.yaml \
  --dataset.data_path data/decoder_corpus/train_corpus.txt \
  --validation_dataset.data_path data/decoder_corpus/val_corpus.txt \
  --step_scheduler.max_steps 3000 --step_scheduler.val_every_steps 250 \
  --step_scheduler.ckpt_every_steps 500 --val_batches 32 --log_every 10 \
  --output_dir models/my-decoder
```

Then re-run notebooks 04 and 05 with `TFM_MODEL_DIR=models/my-decoder` set
in the environment. Notebook 04 re-extracts embeddings whenever the model
differs from the one that made the cached ones.

### Trained models in this repo

You can skip training. `git lfs pull` downloads five models:

| Folder | What it is | Token ids |
|---|---|---|
| `models/decoder-mac-3k-fixed/` | Mac run 2, the one to use (116 MB) | Current |
| `models/decoder-mac-3k-fixed-seed1/`, `-seed2/` | Run 2's config with training seeds 1 and 2; seed 2 gave the best fraud embeddings of the fixed-id runs (116 MB each) | Current |
| `models/decoder-mac-3k/` | Mac run 1, kept so the results can be reproduced (116 MB) | Old; see [Known issues](#known-issues) |
| `models/decoder-foundation-model/` | NVIDIA's shipped checkpoint, which copies its input (56 MB) | Old |

To use run 2 in notebooks 04 and 05, set
`TFM_MODEL_DIR=models/decoder-mac-3k-fixed`.

All four Mac models were trained only on IBM's synthetic TabFormer transactions.
They are for learning and experiments, not for scoring real transactions.

## Results

Mac runs 1 and 2 used the same config and seed. Run 2 is run 1 plus the token
id fix.

| | Shipped (NVIDIA) | Mac run 1 (old ids) | Mac run 2 (fixed ids) |
|---|---|---|---|
| Validation loss | — (copies input) | 0.4837 | 0.4803 |
| Next-token accuracy | 0.008 | 0.851 | 0.854 |
| Fraud AP, embeddings only, notebook 05's XGBoost settings | 0.015 ± 0.002 | 0.034 ± 0.008 | 0.021 ± 0.001 |
| Fraud AP, embeddings only, tuned XGBoost settings | 0.016 ± 0.002 | 0.072 ± 0.005 | 0.029 ± 0.004 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
  <img src="assets/results-light.png" alt="Next-token accuracy and embeddings-only fraud average precision for the shipped model and both Mac runs">
</picture>

How to read the table and chart:

- **Next-token accuracy** is how often the model's top guess for the next token
  is right, on held-out validation sequences.
- **Fraud AP** is average precision: the area under the precision-recall curve,
  from 0 to 1, higher is better. A model that guesses at random scores about
  0.001 here, the share of test transactions that are fraud.
- Both AP rows train XGBoost on the embeddings alone and score the 100k test
  sample (112 frauds), mean ± std over 10 seeds. "Tuned" picks XGBoost settings
  from a 12-configuration search on validation AP.

**What holds up.** Training on the Mac works: the model predicts the next token
85% of the time, against 0.8% for the shipped checkpoint. The Mac-trained
embeddings also carry more fraud signal on their own than the shipped model's.

### Do the embeddings help with fraud?

Yes, when a small neural network reads them instead of XGBoost, and when every
test fraud is scored. Pretraining itself is less clearly the reason.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fraud-heads-dark.png">
  <img src="assets/fraud-heads-light.png" alt="Fraud average precision from embeddings alone with a small neural-network head. the three old-id Mac runs score 0.287, 0.262 and 0.148, the three fixed-id Mac runs 0.219, 0.180 and 0.157, an untrained decoder 0.171, tokens with no decoder 0.116, the shipped NVIDIA model 0.105 and raw features with XGBoost 0.086">
</picture>

This test scores all 2,724 test frauds, not the 112 in the 100k sample. The
head is a three-layer network trained on the embeddings alone, 10 seeds.

- **Embeddings beat raw features.** All six Mac runs score above XGBoost on
  the raw features (0.086), by +0.078 to +0.241, with 95% intervals above zero.
- **Much of that comes from the decoder's structure.** A decoder with random
  weights, never trained, scores 0.171.
- **Pretraining adds to it in some runs only.** Of six Mac runs, three clearly
  beat the untrained decoder, two are indistinguishable from it and one is
  below it.
- **The training seed matters more than the token-id fix.** Three runs with the
  old ids (where `MONTH_12` and `CARD_0` shared an id) scored 0.287, 0.262 and
  0.148; three with fixed ids scored 0.219, 0.180 and 0.157. The ranges
  overlap, so whether the fix changed embedding quality is not shown. Run 1's
  0.287 is the top of that spread.
- **Next-token accuracy doesn't predict any of this.** It is 0.847 to 0.854 in
  every Mac run.

#### Dealing with seed luck

Half of the Mac runs so far came out good, and there's no cheap way to tell
which ones before scoring them on fraud labels:

- **Not early:** the fraud score at step 1,000 doesn't reliably predict the final
  one ([`early-check.md`](docs/results/early-check.md)).
- **Not from the embeddings' shape:** six geometry measures (effective rank,
  anisotropy and others) don't separate good runs from poor ones
  ([`seed-diagnostics.md`](docs/results/seed-diagnostics.md)).
- **Not from how much detail they keep:** linear probes for the transaction's
  fields and the card's recent behaviour don't either; one poor run scores
  highest on both ([`field-probe.md`](docs/results/field-probe.md)).

What works is insurance: **train three seeds and average their fraud scores.**
Averaging the three fixed-id runs scores 0.232, close to the best of them (0.244),
without knowing in advance which one that is. Combining poor runs doesn't make
them good, so the mix needs at least one good seed
([`seed-ensemble.md`](docs/results/seed-ensemble.md)).

Details, intervals and the score at each training checkpoint:
[`settle-embedding-result.md`](docs/results/settle-embedding-result.md). The
first version of this test, on the 100k sample:
[`embedding-heads.md`](docs/results/embedding-heads.md).

### What notebook 05's benchmark can't show

Notebook 05 compares raw features against raw features plus
embeddings on a single seed, and that comparison can't be trusted in either
direction. Three follow-up evaluations show that benchmark, which feeds
embeddings to XGBoost, can't measure whether they add to the raw features:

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

### Reproducing the evaluations

Before you start:

- Run notebooks 01, 02 and 04.
- Run `git lfs pull` to get the models, or train your own.
- Checkpoints trained before the fix (NVIDIA's shipped one and run 1) need
  `--old-vocab`.

The steps below take about 4 hours on an M5 Pro, most of it the two
history-embedding extractions.

```bash
PY=.venv/bin/python

# 1. Ten-seed evaluation of single-transaction embeddings
#    extract: ~4 min per model; evaluate: ~35 min
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-foundation-model --out data/embeddings_shipped --old-vocab
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-mac-3k --out data/embeddings_run1 --old-vocab
$PY scripts/eval_embedding_robustness.py extract --model models/decoder-mac-3k-fixed --out data/embeddings_run2
$PY scripts/eval_embedding_robustness.py evaluate \
  --embed shipped=data/embeddings_shipped run1=data/embeddings_run1 run2=data/embeddings_run2 \
  --out docs/results/embedding-robustness.json

# 2. Embeddings with card history
#    timeline: a few minutes; embed: ~80 min per model; eval_history: ~20 min
$PY scripts/extract_history_embeddings.py timeline
$PY scripts/extract_history_embeddings.py embed --model models/decoder-mac-3k --out data/embeddings_hist_run1 --old-vocab
$PY scripts/extract_history_embeddings.py embed --model models/decoder-mac-3k-fixed --out data/embeddings_hist_run2
$PY scripts/eval_history.py --embed run1=data/embeddings_hist_run1 run2=data/embeddings_hist_run2 \
  --out docs/results/history-embeddings.json

# 3. Every validation and test fraud (needs step 2's timeline): a few minutes
$PY scripts/eval_full.py sample
$PY scripts/eval_full.py evaluate --cells raw raw_hist --out docs/results/full-split-evaluation.json
```

The neural-network head test has its own commands, at the end of
[`settle-embedding-result.md`](docs/results/settle-embedding-result.md). It
needs the timeline from step 2 and the sample from step 3, and takes about 5 minutes per model to
embed plus 5 minutes to score.

Step 3 stops at the raw and raw + history comparison on purpose. The plan
required history features to beat raw features before any embedding was scored
on the new rows, and they didn't, so the embedding steps
(`eval_full.py embed-single` and `embed-hist`) were never run.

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
> has the label-shift bug described below, so a model trained that way learns to
> copy its input. This port has not been tested on an NVIDIA GPU.

## Repo map

| Path | Contents |
|---|---|
| `01`–`05_*.ipynb` | The five notebooks |
| `src/tokenizer/` | Modular tokenizer; `_backend.py` picks cuDF/CuPy or pandas/NumPy |
| `src/clm_data.py`, `src/decoder_inference.py` | Training data loading and embedding extraction |
| `scripts/train_decoder_model_mac.py` | Trainer for the Mac GPU (MPS) |
| `scripts/train_decoder_model.py` | NVIDIA's NeMo trainer |
| `scripts/eval_*.py`, `scripts/extract_history_embeddings.py` | The three extra fraud evaluations |
| `scripts/eval_embedding_heads.py`, `scripts/settle_embeddings.py`, `scripts/plot_settle.py` | The neural-network head test, its baselines and its charts |
| `scripts/draw_pipeline.py`, `scripts/plot_results.py` | Redraw the README's pipeline diagram and results chart, in light and dark versions |
| `models/` | The four Mac-trained models and NVIDIA's shipped checkpoint (Git LFS) |
| `tests/test_vocab.py` | Checks that no two tokens share an id |
| `configs/pretrain_financial_decoder.yaml` | Model and training settings |
| `docs/results/` | Evaluation write-ups and raw numbers |
| `docs/plans/` | The plan written before each piece of work |
| `docs/class-explainer.html` | An illustrated explainer of the model for undergraduates; download it and open it in a browser |
| `requirements-mac.txt` | Pinned Mac dependencies |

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
  checkpoint and Mac run 1. To use them in notebooks 04 and 05, check out commit
  `148aa2d` or earlier. The evaluation scripts take `--old-vocab` instead.
- **XGBoost scores vary on CPU.** XGBoost draws different random numbers on CPU
  than on GPU, and the 100k evaluation samples hold only about 100 frauds each,
  so average precision moves a lot between seeds.
- **Merchant hashing matches cuDF.** The CPU path computes
  `murmur3(name) + 0x9e3779b9`, which is what `cudf.Series.hash_values()`
  returns, so merchant tokens line up with the pretrained checkpoint.
- **Notebook 04 pads inputs to 16 tokens on the Mac, not 128.** Each row has
  only 14 real tokens, so the embeddings come out identical (max difference
  0.0), and the run is about 10x faster.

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

Each transaction becomes 13 tokens: 12 fields plus a separator. To change the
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
