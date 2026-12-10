import argparse
import csv
import html
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
from tokenizers import ByteLevelBPETokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer_utils import load_tokenizer

DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640")
BBCODE_RE = re.compile(r"\[/?CENTER\]", re.IGNORECASE)
MULTI_SPACE_RE = re.compile(r" +")


def clean_poem_text(text: str, strip_diacritics: bool = False) -> str:
    """Normalize and clean a multi-line poem while preserving line breaks."""
    text = html.unescape(text)
    text = BBCODE_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    if strip_diacritics:
        text = DIACRITICS_RE.sub("", text)
        text = TATWEEL_RE.sub("", text)

    lines = []
    for raw_line in text.splitlines():
        line = MULTI_SPACE_RE.sub(" ", raw_line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def read_documents(
    input_path: str,
    strip_diacritics: bool = False,
    min_chars: int = 20,
    lines_per_doc: int = 8,
) -> List[str]:
    """Read poems from CSV ('poem_text' column) or group lines from a plain text file."""
    docs: List[str] = []

    if input_path.lower().endswith(".csv"):
        with open(input_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "poem_text" not in reader.fieldnames:
                raise ValueError(
                    f"CSV file {input_path!r} must contain a 'poem_text' column."
                )
            for row in reader:
                raw = row.get("poem_text") or ""
                cleaned = clean_poem_text(raw, strip_diacritics=strip_diacritics)
                if len(cleaned) >= min_chars:
                    docs.append(cleaned)
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            content = f.read()

        # If blank lines separate poems, respect them; otherwise chunk lines cleanly.
        if "\n\n" in content:
            raw_docs = content.split("\n\n")
            for raw in raw_docs:
                cleaned = clean_poem_text(raw, strip_diacritics=strip_diacritics)
                if len(cleaned) >= min_chars:
                    docs.append(cleaned)
        else:
            chunk: List[str] = []
            for raw_line in content.splitlines():
                cleaned_line = clean_poem_text(
                    raw_line, strip_diacritics=strip_diacritics
                )
                if not cleaned_line:
                    continue
                chunk.append(cleaned_line)
                if len(chunk) >= lines_per_doc:
                    joined = "\n".join(chunk)
                    if len(joined) >= min_chars:
                        docs.append(joined)
                    chunk.clear()
            if chunk:
                joined = "\n".join(chunk)
                if len(joined) >= min_chars:
                    docs.append(joined)

    # Deduplicate while preserving order before shuffling.
    return list(dict.fromkeys(docs))


def write_token_split(
    docs: Iterable[str],
    tokenizer: ByteLevelBPETokenizer,
    eos_id: int,
    output_path: str,
    batch_size: int = 1000,
) -> int:
    """Encode documents with EOS between poems and stream uint32 tokens to disk."""
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    total_tokens = 0
    batch: List[str] = []

    with open(output_path, "wb") as out_f:
        for doc in docs:
            batch.append(doc)
            if len(batch) >= batch_size:
                total_tokens += _flush_encoded_batch(batch, tokenizer, eos_id, out_f)
                batch.clear()

        if batch:
            total_tokens += _flush_encoded_batch(batch, tokenizer, eos_id, out_f)

    return total_tokens


def _flush_encoded_batch(
    batch: List[str],
    tokenizer: ByteLevelBPETokenizer,
    eos_id: int,
    out_f,
) -> int:
    encodings = tokenizer.encode_batch(batch)
    buffer: List[int] = []
    for enc in encodings:
        if enc.ids:
            buffer.extend(enc.ids)
            buffer.append(eos_id)
    if not buffer:
        return 0
    arr = np.asarray(buffer, dtype=np.uint32)
    arr.tofile(out_f)
    return len(buffer)


def split_documents(
    docs: List[str],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Shuffle poems deterministically and split into train and validation lists."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    shuffled = list(docs)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio))
    val_docs = shuffled[:val_count]
    train_docs = shuffled[val_count:]
    if not train_docs:
        raise ValueError("Not enough documents to create a non-empty training split.")
    return train_docs, val_docs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tokenize Arabic poetry into train/val uint32 binary files."
    )
    parser.add_argument(
        "--input",
        default="data/raw/text.csv",
        help="Input .csv (with poem_text column) or .txt file (default: data/raw/text.csv)",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default="assets/tokenizers/unvocalized",
        help="Directory containing tokenizer vocab and merges",
    )
    parser.add_argument(
        "--train-out",
        default="data/processed/tokens_train.bin",
        help="Output path for training tokens (default: data/processed/tokens_train.bin)",
    )
    parser.add_argument(
        "--val-out",
        default="data/processed/tokens_val.bin",
        help="Output path for validation tokens (default: data/processed/tokens_val.bin)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of poems to reserve for validation (default: 0.1)",
    )
    parser.add_argument(
        "--unvocalized",
        action="store_true",
        help="Strip Arabic diacritics from text before tokenizing",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=20,
        help="Minimum cleaned poem length in characters (default: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for poem-level train/val split (default: 42)",
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer_dir)
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("End-of-text token '<|endoftext|>' is missing from tokenizer.")

    docs = read_documents(
        args.input,
        strip_diacritics=args.unvocalized,
        min_chars=args.min_chars,
    )
    train_docs, val_docs = split_documents(
        docs, val_ratio=args.val_ratio, seed=args.seed
    )

    train_tokens = write_token_split(train_docs, tokenizer, eos_id, args.train_out)
    val_tokens = write_token_split(val_docs, tokenizer, eos_id, args.val_out)

    print("Tokenization completed!")
    print(f"Total unique poems/documents: {len(docs):,}")
    print(f"Train docs: {len(train_docs):,} -> {train_tokens:,} tokens ({args.train_out})")
    print(f"Val docs:   {len(val_docs):,} -> {val_tokens:,} tokens ({args.val_out})")
    print(f"Vocabulary size: {tokenizer.get_vocab_size():,}")


if __name__ == "__main__":
    main()
