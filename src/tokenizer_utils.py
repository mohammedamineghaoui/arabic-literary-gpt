import glob
import os
import re
import unicodedata

from tokenizers import ByteLevelBPETokenizer

DIACRITICS_TATWEEL_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]"
)


def load_tokenizer(tokenizer_dir: str) -> ByteLevelBPETokenizer:
    """Load a ByteLevelBPETokenizer from a directory (supports optional filename prefix)."""
    vocab_path = os.path.join(tokenizer_dir, "vocab.json")
    merges_path = os.path.join(tokenizer_dir, "merges.txt")

    if not (os.path.exists(vocab_path) and os.path.exists(merges_path)):
        vocab_matches = sorted(glob.glob(os.path.join(tokenizer_dir, "*-vocab.json")))
        merges_matches = sorted(glob.glob(os.path.join(tokenizer_dir, "*-merges.txt")))
        if not vocab_matches or not merges_matches:
            raise FileNotFoundError(
                f"Could not find vocab.json/merges.txt in {tokenizer_dir!r}"
            )
        vocab_path = vocab_matches[0]
        merges_path = merges_matches[0]

    return ByteLevelBPETokenizer(vocab_path, merges_path)


def normalize_arabic_prompt(text: str) -> str:
    """Normalize Unicode and strip Arabic diacritics and tatweel for unvocalized models."""
    text = unicodedata.normalize("NFC", text)
    return DIACRITICS_TATWEEL_RE.sub("", text).strip()
