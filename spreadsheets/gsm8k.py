"""Rebuild the sealed arithmetic diagnostic from the pinned OpenAI GSM8K main test file."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from spreadsheets.audit import digest
from spreadsheets.probes import MATH_SUFFIX, build_probes

REVISION = "740312add88f781978c0658806c59bc2815b9866"
SOURCE = f"https://huggingface.co/datasets/openai/gsm8k/resolve/{REVISION}/main/test-00000-of-00001.parquet"
SOURCE_SHA256 = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
SEED = 401
COUNT = 64
SELECTION_SHA256 = "fa56b89ad7f601b75a11a370071d53256cdfe706c5437d0500ef86b8d7024136"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


def verify_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("GSM8K test SHA-256 mismatch")


def _normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _answer(solution):
    if solution.count("####") != 1:
        return None
    key = solution.partition("####")[2].strip()
    return key.replace(",", "") if _NUMBER.fullmatch(key) else None


def _rank(row):
    return hashlib.sha256(f"{SEED}|math|{row['id']}".encode()).digest()


def build_subset(examples):
    """Return a content-free manifest and keyed rows for the decimal grader."""
    development = {_normalize(p["prompt"].removesuffix(MATH_SUFFIX)) for p in build_probes()}
    seen = set()
    candidates, excluded = [], []
    for index, record in enumerate(examples):
        item = f"gsm8k:main:test:{index}"
        question = record["question"].strip()
        norm = _normalize(question)
        prompt = question + MATH_SUFFIX
        key = _answer(record["answer"])
        if not norm or key is None:
            reason = "answer"
        elif norm in development:
            reason = "development"
        elif norm in seen:
            reason = "duplicate"
        elif len(prompt.encode()) > 4096:
            reason = "length"
        else:
            seen.add(norm)
            candidates.append({"id": item, "domain": "math", "prompt": prompt, "tools": [], "answer": key})
            continue
        excluded.append({"id": item, "reason": reason})
    if len(candidates) < COUNT:
        raise ValueError(f"Need {COUNT} eligible GSM8K records")
    chosen = sorted(candidates, key=_rank)[:COUNT]
    manifest = {
        "source": SOURCE,
        "source_sha256": SOURCE_SHA256,
        "license": "MIT",
        "seed": SEED,
        "grader": "decimal-v1",
        "eligible": len(candidates),
        "excluded": excluded,
        "items": [{"id": row["id"], "sha256": digest(row)} for row in chosen],
    }
    return manifest, chosen


def load_subset(path):
    """Load only a verified source. Keep answer keys out of inference requests."""
    from pyarrow import parquet  # noqa: PLC0415

    verify_source(path)
    table = parquet.read_table(path, columns=["question", "answer"])
    report, rows = build_subset(table.to_pylist())
    if digest(report) != SELECTION_SHA256:
        raise ValueError("GSM8K selection drifted from the frozen manifest")
    return report, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=SOURCE)
    manifest, _ = load_subset(parser.parse_args().source)
    sys.stdout.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
