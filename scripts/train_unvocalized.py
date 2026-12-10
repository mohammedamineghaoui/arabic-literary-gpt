from contextlib import nullcontext
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_batch, get_dataset_stats
from src.model import GPT, GPTConfig
from src.tokenizer_utils import load_tokenizer


# =====================================
# Configuration
# =====================================

MAX_ITERS = 8000             # optimizer steps (~131M tokens at 16,384 tok/step)
EVAL_INTERVAL = 250
SAVE_INTERVAL = 500
EVAL_ITERS = 50

LEARNING_RATE = 5e-4
MIN_LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
WARMUP_ITERS = 300

BLOCK_SIZE = 256             # fits full average poems (~160 tokens)
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4         # effective batch = 64 seqs (16,384 tokens/step)

N_EMBD = 512
N_HEAD = 8
N_LAYER = 8
DROPOUT = 0.15               # reduces overfitting on 10.5M-token corpus
BIAS = False
NORM_TYPE = "rmsnorm"
FFN_TYPE = "swiglu"
USE_ROPE = True

TOKENIZER_DIR = "assets/tokenizers/unvocalized"
TRAIN_DATA = "data/processed/tokens_train.bin"
VAL_DATA = "data/processed/tokens_val.bin"

BEST_CHECKPOINT = "checkpoints/best_model_unvocalized.pt"
LAST_CHECKPOINT = "checkpoints/last_model_unvocalized.pt"

RESUME_TRAINING = True       # resumes only if compatible checkpoint & same dataset
SAMPLE_PROMPT = "الخيل والليل والبيداء تعرفني"


# =====================================
# Reproducibility and device
# =====================================

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_cuda = device.type == "cuda"
use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
use_scaler = use_cuda and not use_bf16


def autocast_ctx():
    if use_cuda:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


print("=" * 55)
print("UNVOCALIZED ARABIC POETRY GPT")
print("=" * 55)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("Device:", device)

if use_cuda:
    print("GPU:", torch.cuda.get_device_name(0))
    print("Precision:", "bfloat16" if use_bf16 else "float16 + GradScaler")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
else:
    print("WARNING: Training on CPU! Install CUDA PyTorch for fast GPU training.")


# =====================================
# Tokenizer & Dataset
# =====================================

tokenizer = load_tokenizer(TOKENIZER_DIR)
vocab_size = tokenizer.get_vocab_size()
eos_id = tokenizer.token_to_id("<|endoftext|>")
if eos_id is None:
    raise ValueError("EOS token '<|endoftext|>' not found!")

stats = get_dataset_stats(TRAIN_DATA, VAL_DATA)
data_fingerprint = f"{stats['train_tokens']}:{stats['val_tokens']}"

print("Vocabulary size:", vocab_size)
print("EOS ID:", eos_id)
print(f"Train tokens: {stats['train_tokens']:,} | Val tokens: {stats['val_tokens']:,}")


# =====================================
# Model & Optimizer
# =====================================

config = GPTConfig(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_embd=N_EMBD,
    n_head=N_HEAD,
    n_layer=N_LAYER,
    dropout=DROPOUT,
    bias=BIAS,
    norm_type=NORM_TYPE,
    ffn_type=FFN_TYPE,
    use_rope=USE_ROPE,
)

model = GPT(config).to(device)
print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

optimizer = model.configure_optimizers(
    weight_decay=WEIGHT_DECAY,
    learning_rate=LEARNING_RATE,
    betas=(0.9, 0.95),
    device_type=device.type,
)
scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)


# =====================================
# Learning Rate Scheduler
# =====================================

def get_lr(iteration: int) -> float:
    if WARMUP_ITERS > 0 and iteration < WARMUP_ITERS:
        return LEARNING_RATE * (iteration + 1) / WARMUP_ITERS
    if iteration >= MAX_ITERS:
        return MIN_LEARNING_RATE
    decay_iters = max(1, MAX_ITERS - WARMUP_ITERS)
    progress = min(max((iteration - WARMUP_ITERS) / decay_iters, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LEARNING_RATE + cosine * (LEARNING_RATE - MIN_LEARNING_RATE)


# =====================================
# Resume Training (only if compatible)
# =====================================

start_iteration = 0
best_val_loss = float("inf")
last_val_loss = float("nan")

if RESUME_TRAINING and os.path.exists(LAST_CHECKPOINT):
    checkpoint = torch.load(LAST_CHECKPOINT, map_location=device, weights_only=False)
    ckpt_cfg = checkpoint.get("config", {})
    ckpt_fingerprint = checkpoint.get("data_fingerprint")

    config_matches = all(
        ckpt_cfg.get(k) == getattr(config, k)
        for k in (
            "vocab_size",
            "block_size",
            "n_embd",
            "n_head",
            "n_layer",
            "bias",
            "norm_type",
            "ffn_type",
            "use_rope",
        )
    )

    if not config_matches or ckpt_fingerprint != data_fingerprint:
        print(
            f"Existing {LAST_CHECKPOINT} does not match current model/dataset "
            "— starting fresh training run."
        )
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except ValueError:
                print("Optimizer layout changed - using fresh optimizer state.")
        if use_scaler and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_iteration = int(checkpoint.get("iteration", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        last_val_loss = float(checkpoint.get("current_val_loss", float("nan")))
        print(f"Resumed from {LAST_CHECKPOINT} at iteration {start_iteration}")
else:
    print("Starting fresh training run.")


# =====================================
# Evaluation & Checkpoint Saving
# =====================================

@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}
    for split_idx, split in enumerate(("train", "val")):
        eval_rng = np.random.default_rng(1337 + split_idx)
        total_loss = 0.0
        for _ in range(EVAL_ITERS):
            x, y = get_batch(
                split,
                block_size=BLOCK_SIZE,
                batch_size=BATCH_SIZE,
                train_path=TRAIN_DATA,
                val_path=VAL_DATA,
                device=device,
                rng=eval_rng,
            )
            with autocast_ctx():
                _, loss = model(x, y, eos_token_id=eos_id)
            total_loss += loss.item()
        results[split] = total_loss / EVAL_ITERS
    model.train()
    return results


def save_checkpoint(path: str, iteration: int, val_loss: float) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": asdict(config),
            "data_fingerprint": data_fingerprint,
            "iteration": iteration,
            "best_val_loss": best_val_loss,
            "current_val_loss": val_loss,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


# =====================================
# Training Loop
# =====================================

def train() -> None:
    global best_val_loss, last_val_loss

    if start_iteration >= MAX_ITERS:
        print(
            f"Checkpoint already at iteration {start_iteration} >= MAX_ITERS ({MAX_ITERS}). "
            "Increase MAX_ITERS or set RESUME_TRAINING = False to train further."
        )
        return

    start_time = time.time()
    step_start = time.time()
    tokens_per_iter = BATCH_SIZE * GRAD_ACCUM_STEPS * BLOCK_SIZE

    print("\nStarting training...\n")
    model.train()

    for iteration in range(start_iteration + 1, MAX_ITERS + 1):
        current_lr = get_lr(iteration - 1)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)

        for _ in range(GRAD_ACCUM_STEPS):
            x, y = get_batch(
                "train",
                block_size=BLOCK_SIZE,
                batch_size=BATCH_SIZE,
                train_path=TRAIN_DATA,
                val_path=VAL_DATA,
                device=device,
            )
            with autocast_ctx():
                _, loss = model(x, y, eos_token_id=eos_id)
                scaled_loss = loss / GRAD_ACCUM_STEPS

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if GRAD_CLIP > 0.0:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        need_eval = (
            iteration % EVAL_INTERVAL == 0
            or iteration == start_iteration + 1
            or iteration == MAX_ITERS
        )
        need_save_last = iteration % SAVE_INTERVAL == 0 or iteration == MAX_ITERS

        if need_eval or need_save_last:
            losses = estimate_loss()
            last_val_loss = losses["val"]
            now = time.time()
            elapsed_min = (now - start_time) / 60.0
            steps_since = max(1, iteration - start_iteration) if iteration == start_iteration + 1 else EVAL_INTERVAL
            tok_per_sec = (tokens_per_iter * min(steps_since, iteration)) / max(now - step_start, 1e-6)
            step_start = now

            print(
                f"Iter {iteration}/{MAX_ITERS} | "
                f"Train: {losses['train']:.4f} | "
                f"Val: {losses['val']:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"{tok_per_sec:,.0f} tok/s | "
                f"Time: {elapsed_min:.2f} min"
            )

            if use_cuda:
                memory = torch.cuda.max_memory_allocated() / 1024**3
                print(f"GPU memory: {memory:.2f} GB")

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(BEST_CHECKPOINT, iteration, losses["val"])
                print("Best model saved!")

            if SAMPLE_PROMPT and iteration % EVAL_INTERVAL == 0:
                prompt_ids = tokenizer.encode(SAMPLE_PROMPT).ids
                if prompt_ids:
                    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                    out_ids = model.generate(
                        p_t,
                        max_new_tokens=48,
                        temperature=0.75,
                        top_k=40,
                        top_p=0.92,
                        repetition_penalty=1.08,
                        eos_token_id=eos_id,
                        min_new_tokens=8,
                    )
                    clean_ids = [t for t in out_ids[0].tolist() if t != eos_id]
                    print("Sample:", tokenizer.decode(clean_ids))

        if need_save_last:
            save_checkpoint(LAST_CHECKPOINT, iteration, last_val_loss)
            print("Latest checkpoint saved!")

    print("\nTraining completed!")
    print("Final Val Loss:", round(last_val_loss, 4))
    print("Best Val Loss:", round(best_val_loss, 4))
    print("Best checkpoint:", BEST_CHECKPOINT)
    print("Last checkpoint:", LAST_CHECKPOINT)


if __name__ == "__main__":
    train()
