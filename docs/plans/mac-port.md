# Plan: run the pipeline on Apple Silicon (branch `mac-port`)

## Goal
Run notebooks 01–05 on a Mac (M-series, no CUDA) while keeping the original
NVIDIA path working unchanged when RAPIDS/CUDA are present.

## Approach
1. **Backend shim** `src/tokenizer/_backend.py`
   - `xdf` = cudf if importable, else pandas; `xp` = cupy, else numpy.
   - Helpers: `to_host()`, `to_numpy()`, `hash_strings()` (murmur3-32, seed 0,
     via `mmh3` on CPU — intended to match `cudf.Series.hash_values()` so the
     pretrained checkpoint's MERCH buckets line up), `KBinsDiscretizer`
     (cuml → sklearn), `GPU` flag.
   - CUDA streams are used only when `GPU` is true.
2. **Port `src/tokenizer/*`** to the shim; no behaviour change on GPU.
3. **Inference** `src/decoder_inference.py`: pick `cuda` → `mps` → `cpu`;
   guard `pin_memory` / `torch.cuda.*` calls.
4. **Training**: `scripts/train_decoder_model_mac.py` — Hugging Face
   `Trainer` on MPS, reading the same YAML (`configs/pretrain_financial_decoder.yaml`)
   and the same `FinancialCLMDataset`. NeMo remains the GPU path.
5. **Notebooks**: replace `cudf`/`cupy`/`cuml` usage with the shim
   (`cuml.UMAP` → `umap-learn`, XGBoost `device="cuda"` → `"cpu"`/auto),
   and point notebook 03 at the Mac training script with a short demo run.
6. **Setup docs**: `README_MAC.md` (later folded into `README.md`) + `requirements-mac.txt`.

## Verification
- Unit check: tokenizer output on a sample matches between code paths
  (token strings / IDs); vocab size == 6,251.
- Run 01→05 end to end with papermill on the Mac; record runtimes and metrics.

## Known limits
- Full pretraining (3,000 steps on 8×A100) is out of scope locally; notebook 03
  is a demo. Notebooks 04–05 use the LFS checkpoint.
- Merchant hashing reproduces cudf (murmur3 + 0x9e3779b9); checked against the
  GPU example in notebook 02 (MERCH_667).
