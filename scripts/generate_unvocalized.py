from pathlib import Path
import sys
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import GPT, GPTConfig
from src.tokenizer_utils import load_tokenizer, normalize_arabic_prompt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# =====================================
# Configuration
# =====================================

CHECKPOINT_PATH = "checkpoints/best_model_unvocalized.pt"
TOKENIZER_DIR = "assets/tokenizers/unvocalized"

MAX_NEW_TOKENS = 120
MIN_NEW_TOKENS = 10

TEMPERATURE = 0.8
TOP_K = 50
TOP_P = 0.92
REPETITION_PENALTY = 1.05
REPETITION_WINDOW = 32

DEBUG = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================
# Load Tokenizer & Model
# =====================================

tokenizer = load_tokenizer(TOKENIZER_DIR)
eos_id = tokenizer.token_to_id("<|endoftext|>")
if eos_id is None:
    raise ValueError("EOS token not found!")

pad_id = tokenizer.token_to_id("<|pad|>")
unk_id = tokenizer.token_to_id("<|unk|>")
blocked_ids = [tid for tid in (pad_id, unk_id) if tid is not None]

print("Vocabulary size:", tokenizer.get_vocab_size())
print("EOS ID:", eos_id)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
config = GPTConfig(**checkpoint["config"])

if config.vocab_size != tokenizer.get_vocab_size():
    raise ValueError(
        f"Vocab mismatch: model {config.vocab_size} vs tokenizer {tokenizer.get_vocab_size()}"
    )

model = GPT(config).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Device:", DEVICE)
print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
if "iteration" in checkpoint:
    print("Training iteration:", checkpoint["iteration"])
if "best_val_loss" in checkpoint:
    print("Best validation loss:", f"{checkpoint['best_val_loss']:.4f}")


# =====================================
# Text Generation
# =====================================

def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cum_probs > top_p
    remove[:, 1:] = remove[:, :-1].clone()
    remove[:, 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)


@torch.no_grad()
def generate(
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    min_new_tokens: int = MIN_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_k: int = TOP_K,
    top_p: float = TOP_P,
    repetition_penalty: float = REPETITION_PENALTY,
    debug: bool = DEBUG,
) -> str:
    prompt = normalize_arabic_prompt(prompt)
    encoded = tokenizer.encode(prompt).ids

    if not encoded:
        print("Empty prompt!")
        return prompt

    idx = torch.tensor([encoded], dtype=torch.long, device=DEVICE)
    past_key_values = None

    for step in range(max_new_tokens):
        if past_key_values is None:
            idx_input = idx[:, -config.block_size:]
        elif past_key_values[0][0].size(2) >= config.block_size:
            past_key_values = None
            idx_input = idx[:, -config.block_size:]
        else:
            idx_input = idx[:, -1:]

        logits, _, past_key_values = model(
            idx_input,
            past_key_values=past_key_values,
            use_cache=True,
            only_last_logit=True,
        )
        logits = logits[:, -1, :].clone()

        if repetition_penalty != 1.0:
            recent = torch.unique(idx[0, -REPETITION_WINDOW:])
            score = logits[0, recent]
            logits[0, recent] = torch.where(
                score > 0, score / repetition_penalty, score * repetition_penalty
            )

        if step < min_new_tokens:
            logits[:, eos_id] = float("-inf")
        for tid in blocked_ids:
            logits[:, tid] = float("-inf")

        if temperature <= 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            probabilities = None
        else:
            logits = logits / temperature

            if top_k is not None and top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")

            if top_p is not None and 0.0 < top_p < 1.0:
                logits = _top_p_filter(logits, top_p)

            probabilities = F.softmax(logits, dim=-1)

            if debug and step < 5:
                top_probs, top_ids = torch.topk(probabilities, 10)
                print(f"\n--- Step {step + 1} ---")
                for p, t in zip(top_probs[0], top_ids[0]):
                    t = t.item()
                    label = "<EOS>" if t == eos_id else repr(tokenizer.decode([t]))
                    print(f"ID: {t:5d} | {label} | {p.item():.6f}")

            next_token = torch.multinomial(probabilities, num_samples=1)

        if next_token.item() == eos_id:
            break

        idx = torch.cat((idx, next_token), dim=1)

    clean_ids = [t for t in idx[0].tolist() if t != eos_id]
    return tokenizer.decode(clean_ids)


# =====================================
# Interactive Generator
# =====================================

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("ARABIC POETRY GENERATOR")
    print("=" * 50)

    while True:
        prompt = input("\nEnter Arabic prompt (or exit): ").strip()

        if prompt.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        if not prompt:
            continue

        print("\nGenerating...\n")
        print(generate(prompt))
        print("=" * 50)
