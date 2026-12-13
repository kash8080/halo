"""Fetch pinned public diagnostics and Google's IFEval checker outside the checkout."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from spreadsheets.gsm8k import SOURCE, SOURCE_SHA256


def pins():
    return json.loads(Path(__file__).with_name("general_sources.json").read_text())


def verify_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def _fetch(path, source):
    if not path.exists():
        with urllib.request.urlopen(source["url"], timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        with path.open("xb") as stream:
            stream.write(data)
    verify_file(path, source["sha256"])


def prepare(folder):
    if folder.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use a scratch directory outside the checkout")
    checker = folder / "checker" / "instruction_following_eval"
    checker.mkdir(parents=True, exist_ok=True)
    spec = pins()
    for name, source in spec["sources"].items():
        _fetch(folder / name, source)
    _fetch(folder / "test.parquet", {"url": SOURCE, "sha256": SOURCE_SHA256})
    for name, source in spec["strict_checker"].items():
        _fetch(checker / name, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
