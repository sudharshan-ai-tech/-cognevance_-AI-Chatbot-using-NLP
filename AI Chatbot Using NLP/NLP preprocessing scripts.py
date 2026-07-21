"""Convert the supplied dialogue CSV files into utterance/response examples.

The source dataset stores every conversation as a string representation of a
Python list.  This module safely parses that representation and normalises
text before model training.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
from nltk.tokenize import wordpunct_tokenize


def clean_text(text: str) -> str:
    """Lowercase and standardise whitespace while retaining useful punctuation."""
    text = str(text).replace("\\n", " ").replace("\\t", " ")
    text = re.sub(r"\\s+", " ", text).strip().lower()
    # NLTK's lightweight tokenizer needs no downloaded language corpus.
    text = " ".join(wordpunct_tokenize(text))
    text = re.sub(r"\\s+([?.!,])", r"\\1", text)
    return text


def parse_sequence(value: object) -> list[str]:
    """Parse a list-like dialogue cell, with a forgiving fallback for bad rows."""
    raw = str(value).strip()
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple)):
            return [clean_text(item) for item in parsed if clean_text(item)]
    except (SyntaxError, ValueError):
        pass
    # Some exports have malformed quotes. This fallback still recovers turns.
    return [clean_text(part) for part in re.findall(r"['\"]([^'\"]{2,})['\"]", raw)]


def parse_labels(value: object) -> list[int]:
    return [int(number) for number in re.findall(r"\\d+", str(value))]


def build_examples(csv_path: str | Path) -> pd.DataFrame:
    """Return one row per adjacent utterance pair in a dialogue CSV."""
    frame = pd.read_csv(csv_path)
    rows: list[dict[str, object]] = []
    for _, record in frame.iterrows():
        turns = parse_sequence(record["dialog"])
        acts = parse_labels(record.get("act", ""))
        emotions = parse_labels(record.get("emotion", ""))
        for index in range(len(turns) - 1):
            rows.append(
                {
                    "message": turns[index],
                    "response": turns[index + 1],
                    "act": acts[index] if index < len(acts) else 0,
                    "emotion": emotions[index] if index < len(emotions) else 0,
                }
            )
    return pd.DataFrame(rows).drop_duplicates(subset=["message", "response"])


def export_examples(source: str | Path, destination: str | Path) -> int:
    examples = build_examples(source)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(destination, index=False)
    return len(examples)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare chatbot training examples.")
    parser.add_argument("source", nargs="?", default="data/train.csv")
    parser.add_argument("destination", nargs="?", default="data/processed_examples.csv")
    args = parser.parse_args()
    print(f"Saved {export_examples(args.source, args.destination):,} examples to {args.destination}")
