"""Save selected rows as a DatasetDict with explicit train and validation splits for Halo's SFT loader.

A bare .jsonl loads as train alone, and Halo then holds out its first 100 rows as test. A save_to_disk directory keeps
the curated splits: Halo reads validation as the test split and trains on every train row.
Usage inside the Halo image: python -m spreadsheets.splits <rows dir with train.jsonl and validation.jsonl> <output>
"""

import json
import sys
from pathlib import Path

from datasets import DatasetDict, load_dataset

NAMES = ("train", "validation")


def main():
    rows, output = (Path(arg) for arg in sys.argv[1:])
    splits = DatasetDict(
        {name: load_dataset("json", data_files=str(rows / f"{name}.jsonl"), split="train") for name in NAMES}
    )
    for name in NAMES:
        expected = len((rows / f"{name}.jsonl").read_text().splitlines())
        if len(splits[name]) != expected or not expected:
            raise ValueError(f"{name} holds {len(splits[name])} rows, expected {expected}")
    splits.save_to_disk(str(output))
    sys.stdout.write(json.dumps({name: len(splits[name]) for name in NAMES}) + "\n")


if __name__ == "__main__":
    main()
