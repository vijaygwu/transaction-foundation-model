# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Financial Foundation Model Pre-training — Decoder-Only (Apple Silicon / CPU)

Single-device counterpart of ``scripts/train_decoder_model.py`` for machines
without CUDA (e.g. Apple Silicon Macs, using the ``mps`` backend). It reads
the same YAML config and accepts the same dotted-key CLI overrides, but trains
with a plain PyTorch loop and Hugging Face ``LlamaForCausalLM`` instead of
NeMo AutoModel.

Config fields used:
  model.config.*                -> transformers.LlamaConfig (random init)
  dataset / validation_dataset  -> src/clm_data.py:build_financial_clm_dataset
  optimizer                     -> torch.optim.AdamW (lr, betas, weight_decay)
  lr_scheduler                  -> linear warmup + cosine decay to min_lr
  step_scheduler                -> global/local batch size (gradient accumulation
                                   when local < global), max_steps,
                                   val_every_steps, ckpt_every_steps
  rng.seed                      -> seed
  checkpoint.checkpoint_dir     -> intermediate HF checkpoints (epoch_0_step_N/)

Objective: next-token prediction. Logits at position i are scored against
token i+1 (the shift is done explicitly in ``causal_lm_loss``). At the end of
training the script checks on validation sequences that the model scores
token i+1 better than token i (cross-entropy, plus argmax agreement).

Launch
------
    python scripts/train_decoder_model_mac.py \
        -c configs/pretrain_financial_decoder.yaml \
        --dataset.data_path data/decoder_corpus/train_corpus.txt \
        --validation_dataset.data_path data/decoder_corpus/val_corpus.txt \
        --step_scheduler.max_steps 30

Mac-only options (not in the YAML):
  --output_dir DIR            final HF checkpoint (default: parent of
                              checkpoint.checkpoint_dir, i.e. models/decoder-demo)
  --precision {fp32,bf16}     autocast dtype on MPS (default: fp32, see below)
  --device {auto,mps,cpu}     default auto: mps if available, else cpu
  --log_every N               print train loss every N steps (default 1)
  --val_batches N             cap validation batches per eval (default: all)
  --gradient_checkpointing    trade compute for memory (larger local batches)

If ``step_scheduler.local_batch_size`` is not overridden on the command line,
the micro-batch defaults to MAC_DEFAULT_LOCAL_BATCH (the YAML's 16 x 4096
tokens is sized for an 80 GB GPU) and gradient accumulation makes up the
global batch size.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

BLUEPRINT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BLUEPRINT_ROOT))

# Let unsupported MPS ops fall back to CPU instead of erroring.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

MAC_DEFAULT_LOCAL_BATCH = 2

# Keys in model.config that are NeMo/Hydra-only and must not reach LlamaConfig.
_NON_HF_KEYS = {"_target_"}


# ---------------------------------------------------------------------------
# Config loading + dotted-key overrides
# ---------------------------------------------------------------------------
def _parse_value(raw: str):
    """Interpret a CLI override value with YAML rules (ints, floats, bools, null, lists)."""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _set_dotted(cfg: dict, dotted: str, value) -> None:
    node = cfg
    parts = dotted.split(".")
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", required=True, help="YAML config path")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--val_batches", type=int, default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--skip_next_token_check", action="store_true")
    args, rest = parser.parse_known_args(argv)

    # Remaining args are dotted-key overrides: --a.b.c VALUE or --a.b.c=VALUE
    overrides = {}
    i = 0
    while i < len(rest):
        tok = rest[i]
        if not tok.startswith("--"):
            parser.error(f"Unexpected argument: {tok}")
        key = tok[2:]
        if "=" in key:
            key, raw = key.split("=", 1)
            i += 1
        else:
            if i + 1 >= len(rest):
                parser.error(f"Override {tok} needs a value")
            raw = rest[i + 1]
            i += 2
        overrides[key] = _parse_value(raw)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for k, v in overrides.items():
        _set_dotted(cfg, k, v)
    return args, cfg, overrides


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pick_device(choice: str) -> torch.device:
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(choice)


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def lr_at(step: int, base_lr: float, min_lr: float, warmup: int, total: int) -> float:
    """Linear warmup to base_lr, then cosine decay to min_lr at `total` (0-indexed step)."""
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if total <= warmup:
        return base_lr
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor):
    """Sum of next-token CE and number of scored tokens.

    logits[:, i] predicts labels[:, i+1]; labels == -100 are ignored.
    Returned as (sum, count) so gradient accumulation can normalise by the
    total token count of the global batch.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss_sum, (shift_labels != -100).sum()


def autocast_ctx(device: torch.device, precision: str):
    if precision == "fp32":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def evaluate(model, loader, device, precision, max_batches=None):
    model.eval()
    total, count = 0.0, 0
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        with autocast_ctx(device, precision):
            logits = model(input_ids=input_ids).logits
        s, n = causal_lm_loss(logits, labels)
        total += s.item()
        count += n.item()
    model.train()
    return total / max(1, count)


@torch.no_grad()
def next_token_check(model, dataset, device, precision, n_seqs=8):
    """Does the model predict the next token (i+1) or copy the current one (i)?

    Returns (acc_next, acc_cur, ce_next, ce_cur, n_positions):
      acc_*  fraction of positions where argmax(logits[i]) equals token i+1 / token i
      ce_*   mean cross-entropy of logits[i] scored against token i+1 / token i
    A correctly trained causal LM has ce_next < ce_cur (and, once past the
    unigram stage, acc_next > acc_cur). A model trained with unshifted labels
    shows the reverse: acc_cur ~ 1.0 and ce_cur ~ 0.
    """
    model.eval()
    hit_next = hit_cur = 0
    ce_next = ce_cur = 0.0
    total = 0
    for idx in range(min(n_seqs, len(dataset))):
        item = dataset[idx]
        n = int((item["labels"] != -100).sum().item())
        ids = item["input_ids"][:n].unsqueeze(0).to(device)
        with autocast_ctx(device, precision):
            logits = model(input_ids=ids).logits
        logp = logits[0, :-1].float().log_softmax(-1)
        nxt, cur = ids[0, 1:], ids[0, :-1]
        pred = logp.argmax(-1)
        hit_next += (pred == nxt).sum().item()
        hit_cur += (pred == cur).sum().item()
        ce_next -= logp.gather(1, nxt[:, None]).sum().item()
        ce_cur -= logp.gather(1, cur[:, None]).sum().item()
        total += n - 1
    model.train()
    t = max(1, total)
    return hit_next / t, hit_cur / t, ce_next / t, ce_cur / t, total


def save_hf(model, out_dir: Path, note: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    print(f"  saved HF checkpoint{note} -> {out_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    args, cfg, overrides = parse_args(argv)

    from transformers import LlamaConfig, LlamaForCausalLM
    from src.clm_data import build_financial_clm_dataset

    sched = cfg["step_scheduler"]
    opt_cfg = cfg.get("optimizer", {})
    lr_cfg = cfg.get("lr_scheduler", {})
    seed = int(cfg.get("rng", {}).get("seed", 42))

    global_bs = int(sched["global_batch_size"])
    if "step_scheduler.local_batch_size" in overrides:
        local_bs = int(sched["local_batch_size"])
    else:
        local_bs = min(int(sched["local_batch_size"]), MAC_DEFAULT_LOCAL_BATCH)
    if global_bs % local_bs != 0:
        raise ValueError(f"global_batch_size {global_bs} not divisible by local_batch_size {local_bs}")
    grad_accum = global_bs // local_bs
    max_steps = int(sched["max_steps"])
    val_every = int(sched.get("val_every_steps") or 0)
    ckpt_every = int(sched.get("ckpt_every_steps") or 0)

    ckpt_cfg = cfg.get("checkpoint", {}) or {}
    ckpt_dir = Path(ckpt_cfg.get("checkpoint_dir") or "models/decoder-demo/checkpoints/")
    if not ckpt_dir.is_absolute():
        ckpt_dir = BLUEPRINT_ROOT / ckpt_dir
    ckpt_enabled = bool(ckpt_cfg.get("enabled", True))
    output_dir = Path(args.output_dir) if args.output_dir else ckpt_dir.parent

    device = pick_device(args.device)
    precision = args.precision
    if precision == "fp16" and device.type != "cuda":
        print("  fp16 needs a GradScaler; using bf16 instead on non-CUDA devices")
        precision = "bf16"

    torch.manual_seed(seed)

    # ---- model ----
    model_cfg = {k: v for k, v in cfg["model"]["config"].items() if k not in _NON_HF_KEYS}
    hf_cfg = LlamaConfig(**model_cfg)
    hf_cfg._attn_implementation = "sdpa"
    model = LlamaForCausalLM(hf_cfg)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())

    # ---- data ----
    def build(section):
        d = {k: v for k, v in cfg[section].items() if k != "_target_"}
        return build_financial_clm_dataset(**d)

    if not cfg["dataset"].get("data_path"):
        raise SystemExit("--dataset.data_path is required")
    train_ds = build("dataset")
    val_ds = build("validation_dataset") if cfg.get("validation_dataset", {}).get("data_path") else None
    seq_len = int(cfg["dataset"].get("seq_length", 4096))

    gen = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=local_bs, shuffle=True, drop_last=True, generator=gen
    )
    val_loader = (
        torch.utils.data.DataLoader(val_ds, batch_size=local_bs, shuffle=False) if val_ds is not None else None
    )
    if len(train_loader) == 0:
        raise SystemExit(f"Training corpus has fewer than local_batch_size={local_bs} sequences")

    # ---- optimizer ----
    base_lr = float(opt_cfg.get("lr", 2e-4))
    min_lr = float(lr_cfg.get("min_lr", 0.0))
    warmup = int(lr_cfg.get("lr_warmup_steps", 0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        betas=tuple(opt_cfg.get("betas", (0.9, 0.999))),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        eps=float(opt_cfg.get("eps", 1e-8)),
    )
    max_grad_norm = float((cfg.get("clip_grad_norm") or {}).get("max_norm", 1.0))

    print("\n" + "=" * 60)
    print("Financial Foundation Model — Decoder-Only Pretraining (Mac/CPU)")
    print("=" * 60)
    print(f"  Device:       {device}   precision: {precision}")
    print(f"  Architecture: LlamaForCausalLM ({n_params / 1e6:.1f}M params)")
    print(f"  Hidden size:  {hf_cfg.hidden_size}   Layers: {hf_cfg.num_hidden_layers}")
    print(f"  Vocab size:   {hf_cfg.vocab_size}   seq_length: {seq_len}")
    print(f"  Train seqs:   {len(train_ds):,}   Val seqs: {len(val_ds) if val_ds else 0:,}")
    print(f"  Max steps:    {max_steps}")
    print(f"  Batch size:   {global_bs} global = {local_bs} local x {grad_accum} accumulation")
    print(f"  LR:           {base_lr} (warmup {warmup}, cosine -> {min_lr})")
    print(f"  Output:       {output_dir}")
    print("=" * 60 + "\n", flush=True)

    # ---- train ----
    data_iter = iter(train_loader)
    epoch = 0
    t_start = time.time()
    step_times, step_tokens = [], []

    def next_batch():
        nonlocal data_iter, epoch
        try:
            return next(data_iter)
        except StopIteration:
            epoch += 1
            data_iter = iter(train_loader)
            return next(data_iter)

    for step in range(max_steps):
        lr = lr_at(step, base_lr, min_lr, warmup, max_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        sync(device)
        t0 = time.time()

        micro = [next_batch() for _ in range(grad_accum)]
        n_tok_total = sum(int((b["labels"][:, 1:] != -100).sum()) for b in micro)
        loss_acc = 0.0
        for b in micro:
            input_ids = b["input_ids"].to(device, non_blocking=True)
            labels = b["labels"].to(device, non_blocking=True)
            with autocast_ctx(device, precision):
                logits = model(input_ids=input_ids).logits
            loss_sum, _ = causal_lm_loss(logits, labels)
            loss = loss_sum / n_tok_total
            loss.backward()
            loss_acc += loss.detach()
            del logits, loss_sum, loss

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_val = float(loss_acc)
        sync(device)
        dt = time.time() - t0
        step_times.append(dt)
        step_tokens.append(global_bs * seq_len)

        if not math.isfinite(loss_val):
            raise SystemExit(f"Non-finite loss at step {step + 1}: {loss_val} (try --precision fp32)")

        if (step + 1) % args.log_every == 0 or step == 0 or step + 1 == max_steps:
            mem = ""
            if device.type == "mps":
                mem = f" | mps mem {torch.mps.driver_allocated_memory() / 2**30:.1f} GB"
            print(
                f"step {step + 1:>5}/{max_steps} | loss {loss_val:.4f} | lr {lr:.2e} | "
                f"grad_norm {float(grad_norm):.2f} | {dt:.2f} s/step | "
                f"{global_bs * seq_len / dt:,.0f} tok/s | epoch {epoch}{mem}",
                flush=True,
            )

        if val_loader is not None and val_every and (step + 1) % val_every == 0:
            vl = evaluate(model, val_loader, device, precision, args.val_batches)
            print(f"  [val] step {step + 1}: loss {vl:.4f}  ppl {math.exp(min(vl, 50)):.2f}", flush=True)

        if ckpt_enabled and ckpt_every and (step + 1) % ckpt_every == 0 and step + 1 != max_steps:
            save_hf(model, ckpt_dir / f"epoch_{epoch}_step_{step + 1}", " (intermediate)")

    wall = time.time() - t_start
    steady = step_times[1:] or step_times
    avg_dt = sum(steady) / len(steady)
    print("\n" + "-" * 60)
    print(f"Training done: {max_steps} steps in {wall:.1f}s "
          f"(steady-state {avg_dt:.2f} s/step, {global_bs * seq_len / avg_dt:,.0f} tok/s)")

    if val_loader is not None:
        vl = evaluate(model, val_loader, device, precision, args.val_batches)
        print(f"Final val loss: {vl:.4f}  ppl {math.exp(min(vl, 50)):.2f}")

    save_hf(model, output_dir, " (final)")
    if ckpt_enabled:
        save_hf(model, ckpt_dir / f"epoch_{epoch}_step_{max_steps}", " (step)")

    if not args.skip_next_token_check:
        check_ds = val_ds if val_ds is not None else train_ds
        a_next, a_cur, ce_next, ce_cur, n = next_token_check(model, check_ds, device, precision)
        verdict = "PASS" if ce_next < ce_cur and a_cur < 0.5 else "FAIL"
        print(f"Next-token check on {n:,} validation positions -> {verdict}")
        print(f"  argmax == token[i+1]: {a_next:.3f}   argmax == token[i]: {a_cur:.3f}")
        print(f"  CE vs token[i+1]:     {ce_next:.3f}   CE vs token[i]:     {ce_cur:.3f}")
        if a_next <= a_cur and verdict == "PASS":
            print("  (argmax not yet informative: the model is still near the unigram stage, "
                  "e.g. predicting <sep> everywhere; train longer for a clear argmax gap)")
    print("-" * 60)


if __name__ == "__main__":
    main()
