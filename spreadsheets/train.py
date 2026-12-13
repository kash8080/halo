"""Retrain the released adapter from the published rows and merge it into a model folder vLLM can serve.

Run from the Halo checkout root inside the Halo 1.3.1 Hopper image on one GPU with at least 141 GB (H200):
    python -m spreadsheets.train --out <new folder outside the checkout>
Downloads the pinned Inkling-2-Mini release and the rows, refuses rows whose SHA-256 differs from the release, runs
Halo's scripts/training/sft.py with spreadsheets/configs/mini-repair-lora.yaml and the schedule derived from the row
count, then streams the last adapter into the release and verifies every tensor. The served model is <out>/model.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from filecmp import cmp
from pathlib import Path
from shutil import copy

import yaml
from huggingface_hub import snapshot_download

from spreadsheets.evaluate import PROTOCOL, require_outside

RECIPE = Path(__file__).with_name("configs") / "mini-repair-lora.yaml"
ROWS = "kash8080/inkling-2-mini-sheet-repair"
ROWS_SHA256 = {
    "train.jsonl": "8fed4f1e2c8eb80a97f681050b62e8bab4b5bc7bdd169d8c1d60c001c4ad6a7e",
    "validation.jsonl": "9d9a44f2a5133cf269e8ed5783360a6e0613b5f2f0886b80d3fab253c6a20df1",
}
EPOCHS = 2
SAVES = 3


def schedule(rows, accumulation):
    """Optimizer updates for EPOCHS passes over the rows, rounded up to SAVES evenly spaced saves."""
    every = math.ceil(EPOCHS * math.ceil(rows / accumulation) / SAVES)
    return {"max_steps": SAVES * every, "save_steps": every, "eval_steps": every}


def build_config(recipe, rows, dataset):
    """The recipe with the schedule for this row count and the saved splits as its dataset."""
    settings = yaml.safe_load(Path(recipe).read_text())
    return settings | schedule(rows, settings["gradient_accumulation_steps"]) | {"dataset": str(dataset)}


def verify_rows(folder):
    """Raise SystemExit unless every row file matches the released SHA-256."""
    for name, expected in ROWS_SHA256.items():
        if hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the released rows")


def restore_release_files(release, merged):
    """Copy every non-weight release file the merge left out or rewrote. Return what was restored and why."""
    restored = {}
    for path in sorted(Path(release).rglob("*")):
        relative = path.relative_to(release)
        name = relative.as_posix()
        weights = path.suffix == ".safetensors" and name != "mtp.safetensors"
        if not path.is_file() or relative.parts[0] == ".cache" or weights or name == "model.safetensors.index.json":
            continue
        target = Path(merged) / relative
        if target.exists() and cmp(path, target, shallow=False):
            continue
        restored[name] = "differed" if target.exists() else "missing"
        target.parent.mkdir(parents=True, exist_ok=True)
        copy(path, target)
    return restored


def _run(argv, log, record):
    t0 = time.monotonic()
    with open(log, "w") as stream:
        rc = subprocess.run([sys.executable, *map(str, argv)], stdout=stream, stderr=subprocess.STDOUT).returncode
    record.append({"args": list(map(str, argv)), "rc": rc, "seconds": round(time.monotonic() - t0, 1)})
    if rc:
        raise SystemExit(f"{argv[0]} failed; see {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default=ROWS, help="Hub dataset ID or folder with train.jsonl and validation.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sft = Path("scripts/training/sft.py")
    if not sft.is_file():
        raise SystemExit("Run from the root of the Halo checkout")
    out = require_outside(args.out)
    out.mkdir(parents=True, exist_ok=False)
    release = Path(snapshot_download(PROTOCOL["base"], revision=PROTOCOL["revision"]))
    rows = Path(args.rows)
    if not rows.is_dir():
        rows = Path(snapshot_download(args.rows, repo_type="dataset", allow_patterns=list(ROWS_SHA256)))
    verify_rows(rows)
    steps = []
    record = {"release": str(release), "rows": str(rows), "rows_sha256": ROWS_SHA256, "steps": steps}
    try:
        _run(["-m", "spreadsheets.splits", rows, out / "dataset"], out / "splits.log", steps)
        count = len((rows / "train.jsonl").read_text().splitlines())
        config = build_config(RECIPE, count, out / "dataset")
        (out / "config.yaml").write_text(yaml.safe_dump(config))
        overrides = [f"--model_name_or_path={release}", f"--output_dir={out / 'ckpt'}"]
        _run([sft, out / "config.yaml", *overrides], out / "train.log", steps)
        adapter = out / "ckpt" / f"checkpoint-{config['max_steps']}"
        merge = ["scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter]
        _run([*merge, "--output_dir", out / "model", "--streaming"], out / "merge.log", steps)
        record["restored_from_release"] = restore_release_files(release, out / "model")
        check = ["-m", "spreadsheets.merge_check", "--base", release, "--merged", out / "model", "--adapter", adapter]
        _run([*check, "--out", out / "merge_check.json"], out / "merge_check.log", steps)
    finally:
        (out / "run.json").write_text(json.dumps(record, indent=1))
    sys.stdout.write(f"Servable model: {out / 'model'}\n")


if __name__ == "__main__":
    main()
