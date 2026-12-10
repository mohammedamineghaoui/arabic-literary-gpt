import argparse
import os
from pathlib import Path
import sys
from typing import Optional

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import GPT, GPTConfig
from src.tokenizer_utils import load_tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_PROMPTS = ["حبيبتي مروة",
    "إذا غامرت في شرف مروم",
    "الحمد لله زالت كل داجية",
]


def load_model_from_checkpoint(
    checkpoint_path: str,
    vocab_size: int,
    device: torch.device,
):
    """Load GPT model and metadata safely from any supported checkpoint format."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and (
        "model_state_dict" in checkpoint or "model" in checkpoint
    ):
        raw_cfg = checkpoint.get("config")
        config = GPTConfig(**raw_cfg) if raw_cfg else GPTConfig(vocab_size=vocab_size)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("model"))
        iteration = checkpoint.get("iteration")
        val_loss = checkpoint.get(
            "best_val_loss", checkpoint.get("val_loss", checkpoint.get("current_val_loss"))
        )
    else:
        config = GPTConfig(vocab_size=vocab_size)
        state_dict = checkpoint
        iteration = None
        val_loss = None

    if config.vocab_size != vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({vocab_size}) does not match "
            f"checkpoint vocab_size ({config.vocab_size})."
        )

    model = GPT(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, config, iteration, val_loss


@torch.no_grad()
def generate_text(
    model: GPT,
    tokenizer,
    prompt: str,
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 100,
    min_new_tokens: int = 0,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.95,
    repetition_penalty: float = 1.1,
    debug: bool = False,
) -> str:
    """Generate Arabic poetry text from a prompt."""
    encoded = tokenizer.encode(prompt).ids
    if not encoded:
        print("Empty prompt!")
        return prompt

    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    if not debug:
        out_ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_id,
            min_new_tokens=min_new_tokens,
        )
        token_ids = [t for t in out_ids[0].tolist() if t != eos_id]
        return tokenizer.decode(token_ids, skip_special_tokens=True)

    # Debug mode: print top next-token probabilities for the first 5 steps.
    print("\nPrompt tokens:", len(encoded))
    block_size = model.config.block_size
    past_key_values = None

    for step in range(max_new_tokens):
        if past_key_values is None:
            idx_input = idx[:, -block_size:]
        elif past_key_values[0][0].size(2) >= block_size:
            past_key_values = None
            idx_input = idx[:, -block_size:]
        else:
            idx_input = idx[:, -1:]

        logits, _, past_key_values = model(
            idx_input,
            past_key_values=past_key_values,
            use_cache=True,
            only_last_logit=True,
        )
        logits = logits[:, -1, :]

        if repetition_penalty != 1.0:
            seen = torch.unique(idx[0])
            scores = logits[0, seen]
            logits[0, seen] = torch.where(
                scores > 0,
                scores / repetition_penalty,
                scores * repetition_penalty,
            )

        if step < min_new_tokens:
            logits[:, eos_id] = float("-inf")

        if temperature <= 0.0:
            probs = F.one_hot(torch.argmax(logits, dim=-1), num_classes=logits.size(-1)).float()
        else:
            scaled = logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, scaled.size(-1))
                values, _ = torch.topk(scaled, k)
                scaled[scaled < values[:, [-1]]] = float("-inf")
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_mask = cum_probs > top_p
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = False
                scaled[sorted_mask.scatter(1, sorted_indices, sorted_mask)] = float("-inf")
            probs = F.softmax(scaled, dim=-1)

        if step < 5:
            top_probs, top_ids = torch.topk(probs, min(10, probs.size(-1)))
            print(f"\n--- Step {step + 1} predictions ---")
            for prob, tok_id_t in zip(top_probs[0], top_ids[0]):
                tok_id = tok_id_t.item()
                label = "<EOS>" if tok_id == eos_id else repr(tokenizer.decode([tok_id]))
                print(f"ID: {tok_id:5d} | Token: {label} | Probability: {prob.item():.6f}")

        if temperature <= 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        next_id = next_token.item()
        if next_id == eos_id and step >= min_new_tokens:
            print("\n[DEBUG] Model predicted EOS! Stopped at step:", step + 1)
            break

        idx = torch.cat((idx, next_token), dim=1)

    token_ids = [t for t in idx[0].tolist() if t != eos_id]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def run_interactive(
    model: GPT,
    tokenizer,
    eos_id: int,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    """Interactive prompt loop for Arabic poetry generation."""
    print("\nInteractive mode (type 'exit' or 'quit' to stop):")
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not prompt or prompt.lower() in ("exit", "quit"):
            break
        output = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            eos_id=eos_id,
            device=device,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            debug=args.debug,
        )
        print("\nGENERATED TEXT:")
        print(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Arabic poetry with GPT.")
    parser.add_argument("--checkpoint", default="checkpoints/best_model_unvocalized.pt")
    parser.add_argument("--tokenizer-dir", default="assets/tokenizers/unvocalized")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to generate from")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer_dir)
    vocab_size = tokenizer.get_vocab_size()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("EOS token '<|endoftext|>' not found in tokenizer!")

    print("=" * 50)
    print("TOKENIZER")
    print("=" * 50)
    print("Tokenizer dir:", args.tokenizer_dir)
    print("Vocabulary size:", vocab_size)
    print("EOS ID:", eos_id)

    model, _, iteration, val_loss = load_model_from_checkpoint(
        args.checkpoint, vocab_size=vocab_size, device=device
    )

    print("\n" + "=" * 50)
    print("MODEL")
    print("=" * 50)
    print("Checkpoint:", args.checkpoint)
    print("Device:", device)
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    if iteration is not None:
        print("Training iteration:", iteration)
    if val_loss is not None:
        print("Validation loss:", f"{val_loss:.4f}")

    if args.interactive:
        run_interactive(model, tokenizer, eos_id, device, args)
        return

    prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS

    print("\n" + "=" * 50)
    print("ARABIC POETRY MODEL TEST")
    print("=" * 50)

    for prompt in prompts:
        print("\n" + "#" * 50)
        print("PROMPT:", prompt)
        print("#" * 50)

        output = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            eos_id=eos_id,
            device=device,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            debug=args.debug,
        )

        print("\nGENERATED TEXT:")
        print(output)
        print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
