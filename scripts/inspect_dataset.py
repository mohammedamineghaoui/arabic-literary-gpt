import argparse
import os
import random
import re
from collections import Counter

import numpy as np

ARABIC_RE = re.compile(r"[\u0621-\u064A]")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")


def inspect_text_file(file_path: str, sample_count: int = 15, seed: int = 42) -> None:
    """Print statistics and random samples for a text dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    line_count = 0
    total_chars = 0
    arabic_count = 0
    diacritic_count = 0
    char_counter: Counter[str] = Counter()
    reservoir: list[str] = []
    rng = random.Random(seed)

    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            line_count += 1
            total_chars += len(line)
            arabic_count += len(ARABIC_RE.findall(line))
            diacritic_count += len(DIACRITICS_RE.findall(line))
            char_counter.update(line)

            if len(reservoir) < sample_count:
                reservoir.append(line)
            else:
                j = rng.randint(0, line_count - 1)
                if j < sample_count:
                    reservoir[j] = line

    diacritic_ratio = (diacritic_count / arabic_count * 100) if arabic_count else 0.0

    print("========== DATASET REPORT ==========")
    print("File:", file_path)
    print(f"Total lines: {line_count:,}")
    print(f"Total characters: {total_chars:,}")
    print(f"Arabic letters: {arabic_count:,}")
    print(f"Diacritics: {diacritic_count:,}")
    print(f"Diacritic ratio: {diacritic_ratio:.2f}%")

    print("\n========== RANDOM SAMPLES ==========")
    for i, line in enumerate(reservoir, 1):
        print(f"{i}. {line}")

    print("\n========== MOST COMMON CHARACTERS ==========")
    print(char_counter.most_common(20))


def inspect_token_file(token_path: str, eos_id: int = 0) -> None:
    """Print token count, ID range, and EOS frequency for a uint32 binary token file."""
    if not os.path.exists(token_path):
        raise FileNotFoundError(f"Token file not found: {token_path}")

    tokens = np.memmap(token_path, dtype=np.uint32, mode="r")
    total = len(tokens)
    eos_count = int(np.sum(tokens == eos_id))
    eos_pct = (eos_count / total * 100) if total else 0.0
    avg_doc_len = (total / eos_count) if eos_count else float(total)

    print(f"\n========== TOKEN FILE: {token_path} ==========")
    print(f"Total tokens: {total:,}")
    print(f"Token ID range: [{int(tokens.min())}, {int(tokens.max())}]")
    print(f"EOS tokens (id={eos_id}): {eos_count:,} ({eos_pct:.2f}%)")
    print(f"Avg tokens per EOS-delimited document: {avg_doc_len:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Arabic text or token datasets.")
    parser.add_argument(
        "--input",
        default="data/raw/literary_unvocalized.txt",
        help="Text file to inspect (default: data/raw/literary_unvocalized.txt)",
    )
    parser.add_argument(
        "--tokens",
        nargs="*",
        default=[],
        help="Optional uint32 token .bin file(s) to inspect",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Number of random text samples to print (default: 15)",
    )
    args = parser.parse_args()

    inspect_text_file(args.input, sample_count=args.samples)
    for token_path in args.tokens:
        inspect_token_file(token_path)


if __name__ == "__main__":
    main()
