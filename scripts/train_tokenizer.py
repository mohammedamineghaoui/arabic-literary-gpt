import argparse
import os
from tokenizers import ByteLevelBPETokenizer

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|unk|>",
]


def train_tokenizer(
    input_files: list[str],
    output_dir: str,
    vocab_size: int = 32000,
    min_frequency: int = 2,
    prefix: str | None = None,
) -> ByteLevelBPETokenizer:
    """Train and save a ByteLevelBPETokenizer on the given text files."""
    for path in input_files:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Training file not found: {path}")

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=input_files,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )

    clean_prefix = prefix if prefix else None
    tokenizer.save_model(output_dir, prefix=clean_prefix)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a ByteLevel BPE tokenizer on Arabic text."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        default=["data/raw/final_dataset.txt"],
        help="Input text file(s) for tokenizer training (default: data/raw/final_dataset.txt)",
    )
    parser.add_argument(
        "--output-dir",
        default="assets/tokenizers/vocalized",
        help="Output directory for vocab.json and merges.txt (default: assets/tokenizers/vocalized)",
    )
    parser.add_argument(
        "--prefix",
        default="arabic_gpt",
        help="Optional filename prefix (default: arabic_gpt)",
    )
    parser.add_argument(
        "--no-prefix",
        action="store_true",
        help="Save vocab.json and merges.txt without a filename prefix",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Target vocabulary size (default: 32000)",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum token frequency (default: 2)",
    )
    args = parser.parse_args()

    tokenizer = train_tokenizer(
        input_files=args.input,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        prefix=None if args.no_prefix else args.prefix,
    )

    sample = "قفا نبك من ذكرى حبيب ومنزل"
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)

    print("Tokenizer training completed!")
    print(f"Vocabulary size: {tokenizer.get_vocab_size():,}")
    print(f"EOS ID: {tokenizer.token_to_id('<|endoftext|>')}")
    print(f"Saved to: {os.path.abspath(args.output_dir)}")
    print(f"Round-trip test ({len(encoded.ids)} tokens): match={sample == decoded}")


if __name__ == "__main__":
    main()
