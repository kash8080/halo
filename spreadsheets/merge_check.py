"""Verify a streaming merge of an attention LoRA into the packed Inkling-2-Mini release.

Every tensor the adapter does not target must be bit-identical to the release, packed experts and their scales
included. Every changed tensor must be a float tensor whose change matches scale * B @ A of one adapted module of the
same layer and shape, after rounding to the stored dtype. Non-weight files must match the release byte for byte.
Writes merge_check.json and exits non-zero on any failure.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

WEIGHT_FILES = ("model.safetensors.index.json",)


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def layer_of(name):
    match = re.search(r"layers\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def adapter_deltas(adapter_dir):
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise SystemExit("Only plain LoRA is checked here")
    scale = config["lora_alpha"] / config["r"]
    deltas = {}
    with safe_open(adapter_dir / "adapter_model.safetensors", "pt") as stream:
        keys = list(stream.keys())
        for key in keys:
            if ".lora_A." not in key:
                continue
            module = key.split(".lora_A.")[0]
            a = stream.get_tensor(key).float()
            b = stream.get_tensor(key.replace(".lora_A.", ".lora_B.")).float()
            deltas[module] = scale * (b @ a)
    return config, scale, deltas


def shard_keys(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for key, shard in index.items():
        shards.setdefault(shard, []).append(key)
    return index, shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, scale, deltas = adapter_deltas(args.adapter)
    base_index, base_shards = shard_keys(args.base)
    merged_index, _ = shard_keys(args.merged)
    report = {
        "adapter_modules": len(deltas),
        "scale": scale,
        "target_modules": config.get("target_modules"),
        "failures": [],
        "identical": 0,
        "changed": [],
        "dtypes_changed": {},
    }
    if set(base_index) != set(merged_index):
        report["failures"].append(
            {
                "keys_only_in_base": sorted(set(base_index) - set(merged_index))[:20],
                "keys_only_in_merged": sorted(set(merged_index) - set(base_index))[:20],
            }
        )
    unused = set(deltas)
    for shard, keys in base_shards.items():
        with safe_open(args.base / shard, "pt") as base_stream:
            merged_files = {}
            for key in keys:
                merged_shard = merged_index.get(key)
                if merged_shard is None:
                    continue
                if merged_shard not in merged_files:
                    merged_files[merged_shard] = safe_open(args.merged / merged_shard, "pt")
                before = base_stream.get_tensor(key)
                after = merged_files[merged_shard].get_tensor(key)
                if before.dtype != after.dtype or before.shape != after.shape:
                    report["failures"].append({"key": key, "dtype": [str(before.dtype), str(after.dtype)]})
                    continue
                if torch.equal(before, after):
                    report["identical"] += 1
                    continue
                if not before.dtype.is_floating_point or before.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    report["failures"].append({"key": key, "packed_tensor_changed": str(before.dtype)})
                    continue
                change = after.float() - before.float()
                candidates = [m for m in unused if layer_of(m) == layer_of(key) and deltas[m].shape == change.shape]
                best = None
                for module in candidates:
                    expected = (before.float() + deltas[module]).to(before.dtype).float() - before.float()
                    mismatch = (expected - change).abs().max().item()
                    if best is None or mismatch < best[1]:
                        best = (module, mismatch, deltas[module].abs().max().item())
                if best is None or best[1] > 0.5 * best[2]:
                    report["failures"].append(
                        {"key": key, "unmatched_change": change.abs().max().item(), "best": best}
                    )
                    continue
                unused.discard(best[0])
                report["dtypes_changed"][str(before.dtype)] = report["dtypes_changed"].get(str(before.dtype), 0) + 1
                report["changed"].append(
                    {"key": key, "module": best[0], "max_rounding_mismatch": best[1], "max_delta": best[2]}
                )
    if unused:
        report["failures"].append({"adapter_modules_not_found": sorted(unused)[:20], "count": len(unused)})
    files = {}
    for path in sorted(args.base.iterdir()):
        if path.is_file() and not path.name.endswith(".safetensors") and path.name not in WEIGHT_FILES:
            other = args.merged / path.name
            files[path.name] = (
                "missing" if not other.exists() else ("same" if file_sha(path) == file_sha(other) else "differs")
            )
    extra = args.base / "mtp.safetensors"
    if extra.exists():
        other = args.merged / extra.name
        files[extra.name] = (
            "missing" if not other.exists() else ("same" if file_sha(extra) == file_sha(other) else "differs")
        )
    report["files"] = files
    report["file_problems"] = {k: v for k, v in files.items() if v != "same"}
    report["ok"] = not report["failures"] and len(report["changed"]) == len(deltas) and not report["file_problems"]
    args.out.write_text(json.dumps(report, indent=1))
    sys.stdout.write(
        json.dumps(
            {k: report[k] for k in ("ok", "adapter_modules", "identical", "dtypes_changed", "file_problems")}
            | {
                "changed": len(report["changed"]),
                "failures": report["failures"][:5],
                "max_rounding_mismatch": max((c["max_rounding_mismatch"] for c in report["changed"]), default=None),
            }
        )
        + "\n"
    )
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
