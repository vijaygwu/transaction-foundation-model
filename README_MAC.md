# Running on a Mac (Apple Silicon)

The `mac-port` branch runs all five notebooks on an Apple Silicon Mac with no
NVIDIA GPU. The same code still uses RAPIDS, CUDA and NeMo when it finds them,
so the original NVIDIA instructions in `README.md` keep working.

| Original (NVIDIA) | On the Mac |
|---|---|
| cuDF / CuPy | pandas / NumPy (via `src/tokenizer/_backend.py`) |
| cuML UMAP, KBinsDiscretizer | umap-learn, scikit-learn |
| NeMo AutoModel training | `scripts/train_decoder_model_mac.py` on the Mac GPU (MPS) |
| XGBoost `device="cuda"` | XGBoost on CPU |

## Setup (once)

```bash
brew install uv git-lfs libomp      # libomp is required by XGBoost on macOS
git lfs install && git lfs pull      # pretrained checkpoint (~56 MB)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
.venv/bin/jupyter notebook           # or run headless with papermill, below
```

## Run the notebooks in order

```bash
for nb in 01_dataset_baseline 02_seq_preproc_tokenization 03_foundation_model_training \
          04_inference_embedding_extraction 05_xgboost_fraud_detection; do
  .venv/bin/python -m papermill $nb.ipynb notebook_output/$nb.ipynb --cwd .
done
```

Measured on an M5 Pro with 48 GB:

| Notebook | Time | Peak memory |
|---|---|---|
| 01 load data, split by date, XGBoost baseline | ~1 min | ~12 GB |
| 02 build the tokenised training text | ~2 min | ~19 GB |
| 03 30-step training demo | ~5 min | ~15 GB |
| 04 embeddings for ~1.2M transactions | ~5 min | |
| 05 XGBoost comparison | ~1–2 min | ~7 GB |

Notebook 01 downloads the TabFormer data (~280 MB compressed, 2.35 GB
unpacked) the first time.

## Training a full model locally

A full run (3,000 steps × 16 sequences × 4,096 tokens, about 0.75 of a pass over
the training data) takes about **7 hours** at about 8k tokens/s:

```bash
.venv/bin/python scripts/train_decoder_model_mac.py -c configs/pretrain_financial_decoder.yaml \
  --dataset.data_path data/decoder_corpus/train_corpus.txt \
  --validation_dataset.data_path data/decoder_corpus/val_corpus.txt \
  --step_scheduler.max_steps 3000 --step_scheduler.val_every_steps 250 \
  --step_scheduler.ckpt_every_steps 500 --val_batches 32 --log_every 10 \
  --output_dir models/decoder-mac-3k
```

Then re-run notebooks 04 and 05 with `TFM_MODEL_DIR=models/decoder-mac-3k` set in
the environment. Notebook 04 re-extracts embeddings whenever the model differs from
the one that made the cached ones.

### Results from two Mac runs

Both runs used the same config and seed. Run 2 is the same as run 1 plus the
vocabulary fix below. Fraud metrics are XGBoost on the 100k test set (112 frauds).

| | Shipped (NVIDIA) | Mac run 1 (old vocab) | Mac run 2 (fixed vocab) |
|---|---|---|---|
| Validation loss | — (copies input) | 0.4837 | 0.4803 |
| Next-token accuracy | 0.008 | 0.851 | 0.854 |
| Embeddings only, AUC / AP | 0.888 / 0.016 | 0.953 / 0.042 | 0.917 / 0.011 |
| Raw + embeddings, AUC / AP | 0.991 / 0.124 | 0.992 / 0.139 | 0.984 / 0.042 |
| Raw features alone, AUC / AP | 0.985 / 0.059 | 0.985 / 0.059 | 0.985 / 0.059 |

These are single-seed numbers from notebook 05, and they mislead. Three
follow-up evaluations in `docs/results/` show that this benchmark **can't
measure** whether the embeddings help:

- over 10 XGBoost seeds (`embedding-robustness.md`)
- with each transaction's card history (`history-embeddings.md`)
- on every val/test fraud (`full-split-evaluation.md`)

Test AP is low and unstable (it moves about ±0.03 with tree count and seed). Most
of the raw baseline's strength is memorized User and Merchant IDs, and even
clearly informative history features don't reliably help. What does hold up:
correct pretraining makes the embeddings themselves more predictive than the
shipped model's (for example, embeddings-only AP 0.072 vs 0.016 over 10 seeds).

## Known differences and issues

- **The shipped checkpoint copies its input.** `models/decoder-foundation-model`
  predicts the *current* token at every position (argmax = input token 100% of
  the time; next-token accuracy 0.8%). `src/clm_data.py` sets `labels = input_ids`
  and expects the model to shift them, but NeMo's `MaskedCrossEntropy` compares
  logits and labels position by position. The Mac training script shifts
  explicitly, and notebook 03 now includes a check for this. The NVIDIA path
  still has the bug.
- **Fixed: `MONTH_12` and `CARD_0` shared token id 2179.** The vocabulary gave
  each token id = block offset + raw value, and months start at 1, so the month
  block overran into the card block. Ids are now assigned by rank within each
  block, and building a vocabulary with a duplicate id raises an error
  (`tests/test_vocab.py`). Only the 12 month ids change (each moves down by one).
  Checkpoints trained before the fix, including NVIDIA's shipped one and
  `models/decoder-mac-3k`, expect the old month ids: evaluate them from commit
  `148aa2d` or earlier.
- **XGBoost scores vary on CPU.** XGBoost draws different random numbers on CPU
  than on GPU, and the 100k evaluation sets hold only ~100 fraud cases each, so
  Average Precision moves a lot between seeds (0.05–0.11 on the test set across
  three seeds, against 0.14 in NVIDIA's GPU reference).
- **Merchant hashing matches cuDF.** The CPU path computes
  `murmur3(name) + 0x9e3779b9`, which is what `cudf.Series.hash_values()` returns,
  so merchant tokens line up with the pretrained checkpoint.
- Notebook 04 pads inputs to 16 tokens on the Mac instead of 128. Each row has
  only 14 real tokens, so the embeddings come out identical (max difference
  0.0), and the run is about 10x faster.
