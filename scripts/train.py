import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_batch, get_dataset_stats
from src.model import GPT, GPTConfig
from src.tokenizer_utils import load_tokenizer


def get_lr(
    iteration: int,
    learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    max_iters: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_learning_rate."""
    if warmup_iters > 0 and iteration < warmup_iters:
        return learning_rate * (iteration + 1) / warmup_iters
    if iteration >= max_iters:
        return min_learning_rate
    decay_iters = max(1, max_iters - warmup_iters)
    progress = (iteration - warmup_iters) / decay_iters
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + cosine * (learning_rate - min_learning_rate)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    eval_iters: int,
    block_size: int,
    batch_size: int,
    train_path: str,
    val_path: str,
    device: torch.device,
    autocast_ctx,
    eos_token_id: int,
) -> Dict[str, float]:
    """Estimate mean train and validation loss over fixed eval_iters batches."""
    model.eval()
    results: Dict[str, float] = {}

    for split_idx, split in enumerate(("train", "val")):
        eval_rng = np.random.default_rng(1337 + split_idx)
        total_loss = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(
                split,
                block_size=block_size,
                batch_size=batch_size,
                train_path=train_path,
                val_path=val_path,
                device=device,
                rng=eval_rng,
            )
            with autocast_ctx():
                _, loss = model(x, y, eos_token_id=eos_token_id)
            total_loss += loss.item()
        results[split] = total_loss / eval_iters

    model.train()
    return results


def save_checkpoint(
    path: str,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: GPTConfig,
    iteration: int,
    best_val_loss: float,
    current_val_loss: float,
) -> None:
    """Atomically save a training checkpoint."""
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
            "iteration": iteration,
            "best_val_loss": best_val_loss,
            "current_val_loss": current_val_loss,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Arabic Poetry GPT model.")
    parser.add_argument("--max-iters", type=int, default=12000)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--sample-prompt", type=str, default="الخيل والليل والبيداء تعرفني")

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-iters", type=int, default=200)

    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=4)

    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--norm-type", choices=("layernorm", "rmsnorm"), default="layernorm")
    parser.add_argument("--ffn-type", choices=("gelu", "swiglu"), default="gelu")
    parser.add_argument("--use-rope", action="store_true")
    parser.add_argument("--no-bias", action="store_true")

    parser.add_argument("--tokenizer-dir", type=str, default="assets/tokenizers/unvocalized")
    parser.add_argument("--train-data", type=str, default="data/processed/tokens_train.bin")
    parser.add_argument("--val-data", type=str, default="data/processed/tokens_val.bin")
    parser.add_argument("--best-ckpt", type=str, default="checkpoints/best_model_unvocalized.pt")
    parser.add_argument("--last-ckpt", type=str, default="checkpoints/last_model_unvocalized.pt")

    parser.add_argument("--no-resume", action="store_true", help="Train from scratch even if last-ckpt exists")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile when available")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {args.grad_accum_steps}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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
    print("ARABIC POETRY GPT TRAINING")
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
        print("WARNING: Training on CPU!")

    tokenizer = load_tokenizer(args.tokenizer_dir)
    vocab_size = tokenizer.get_vocab_size()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <|endoftext|> token!")

    stats = get_dataset_stats(args.train_data, args.val_data)
    print(f"Vocabulary size: {vocab_size:,} (EOS ID: {eos_id})")
    print(f"Train tokens: {stats['train_tokens']:,} | Val tokens: {stats['val_tokens']:,}")
    print(
        f"Effective batch: {args.batch_size} x {args.grad_accum_steps} "
        f"= {args.batch_size * args.grad_accum_steps} seqs "
        f"({args.batch_size * args.grad_accum_steps * args.block_size:,} tokens/step)"
    )

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
        bias=not args.no_bias,
        norm_type=args.norm_type,
        ffn_type=args.ffn_type,
        use_rope=args.use_rope,
    )

    raw_model = GPT(config).to(device)
    print(f"Parameters: {sum(p.numel() for p in raw_model.parameters()):,}")

    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.lr,
        betas=(0.9, 0.95),
        device_type=device.type,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_iteration = 0
    best_val_loss = float("inf")
    last_val_loss = float("nan")

    if not args.no_resume and os.path.exists(args.last_ckpt):
        checkpoint = torch.load(args.last_ckpt, map_location=device, weights_only=False)
        ckpt_cfg = checkpoint.get("config", {})
        for key in ("vocab_size", "block_size", "n_embd", "n_head", "n_layer"):
            if ckpt_cfg.get(key) != getattr(config, key):
                raise ValueError(
                    f"Checkpoint mismatch for {key}: "
                    f"checkpoint={ckpt_cfg.get(key)} vs current={getattr(config, key)}"
                )

        state_dict = checkpoint.get("model_state_dict", checkpoint.get("model"))
        raw_model.load_state_dict(state_dict)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if use_scaler and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_iteration = int(checkpoint.get("iteration", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        last_val_loss = float(checkpoint.get("current_val_loss", float("nan")))
        print(f"Resumed from {args.last_ckpt} at iteration {start_iteration}")
    else:
        print("Starting fresh training run.")

    if start_iteration >= args.max_iters:
        print(
            f"Checkpoint already at iteration {start_iteration} >= max_iters ({args.max_iters}). "
            "Increase --max-iters or pass --no-resume to train further."
        )
        return

    model = torch.compile(raw_model) if args.compile else raw_model

    start_time = time.time()
    print("\nStarting training...\n")
    model.train()

    for iteration in range(start_iteration + 1, args.max_iters + 1):
        current_lr = get_lr(
            iteration - 1,
            learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            max_iters=args.max_iters,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum_steps):
            x, y = get_batch(
                "train",
                block_size=args.block_size,
                batch_size=args.batch_size,
                train_path=args.train_data,
                val_path=args.val_data,
                device=device,
            )
            with autocast_ctx():
                _, loss = model(x, y, eos_token_id=eos_id)
                scaled_loss = loss / args.grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if args.grad_clip > 0.0:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        need_eval = (
            iteration % args.eval_interval == 0
            or iteration == start_iteration + 1
            or iteration == args.max_iters
        )
        need_save_last = iteration % args.save_interval == 0 or iteration == args.max_iters

        if need_eval or need_save_last:
            losses = estimate_loss(
                raw_model,
                eval_iters=args.eval_iters,
                block_size=args.block_size,
                batch_size=args.batch_size,
                train_path=args.train_data,
                val_path=args.val_data,
                device=device,
                autocast_ctx=autocast_ctx,
                eos_token_id=eos_id,
            )
            last_val_loss = losses["val"]
            elapsed_min = (time.time() - start_time) / 60.0

            print(
                f"Iter {iteration}/{args.max_iters} | "
                f"Train: {losses['train']:.4f} | "
                f"Val: {losses['val']:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {elapsed_min:.2f} min"
            )

            if use_cuda:
                memory_gb = torch.cuda.max_memory_allocated() / 1024**3
                print(f"GPU memory: {memory_gb:.2f} GB")

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(
                    args.best_ckpt,
                    raw_model,
                    optimizer,
                    scaler,
                    config,
                    iteration,
                    best_val_loss,
                    last_val_loss,
                )
                print(f"Best model saved -> {args.best_ckpt}")

            if args.sample_prompt and iteration % args.eval_interval == 0:
                prompt_ids = tokenizer.encode(args.sample_prompt).ids
                if prompt_ids:
                    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                    out_t = raw_model.generate(
                        prompt_t,
                        max_new_tokens=48,
                        temperature=0.75,
                        top_k=40,
                        top_p=0.92,
                        repetition_penalty=1.08,
                        eos_token_id=eos_id,
                        min_new_tokens=8,
                    )
                    print("Sample:", tokenizer.decode(out_t[0].tolist()))

        if need_save_last:
            save_checkpoint(
                args.last_ckpt,
                raw_model,
                optimizer,
                scaler,
                config,
                iteration,
                best_val_loss,
                last_val_loss,
            )
            print(f"Latest checkpoint saved -> {args.last_ckpt}")

    print("\nTraining completed!")
    print(f"Final Val Loss: {last_val_loss:.4f}")
    print(f"Best Val Loss:  {best_val_loss:.4f}")
    print("Best checkpoint:", args.best_ckpt)
    print("Last checkpoint:", args.last_ckpt)


if __name__ == "__main__":
    main()
