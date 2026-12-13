"""Reload a saved Inkling-2-Mini attention adapter in transformers and measure it on the training rows.

Reports masked NLL on tokens.jsonl for the base, the adapter and the adapter disabled (which must equal the base
exactly), plus adapter tensor statistics. Writes adapter_check.json.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import Inkling2LoopForConditionalGeneration


def masked_nll(model, datums, device):
    rows = []
    with torch.no_grad():
        for d in datums:
            ids = torch.tensor([d["input"]], device=device)
            logits = model(input_ids=ids).logits[0].float()
            logp = torch.log_softmax(logits, dim=-1)
            target = torch.tensor(d["target"], device=device)
            weights = torch.tensor(d["weights"], device=device, dtype=torch.float32)
            token = logp.gather(1, target[:, None])[:, 0]
            rows.append((-(token * weights).sum() / weights.sum()).item())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    datums = [json.loads(x) for x in args.tokens.read_text().splitlines()]
    tensors = load_file(args.adapter / "adapter_model.safetensors")
    stats = {
        "tensors": len(tensors),
        "finite": all(torch.isfinite(t).all().item() for t in tensors.values()),
        "lora_B_nonzero": sum(bool(t.abs().max() > 0) for k, t in tensors.items() if ".lora_B." in k),
        "lora_B_total": sum(".lora_B." in k for k in tensors),
        "max_abs_B": max(t.abs().max().item() for k, t in tensors.items() if ".lora_B." in k),
    }
    device = "cuda"
    model = Inkling2LoopForConditionalGeneration.from_pretrained(args.base, dtype=torch.bfloat16, device_map=device)
    model.eval()
    base = masked_nll(model, datums, device)
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    adapted = masked_nll(model, datums, device)
    with model.disable_adapter():
        disabled = masked_nll(model, datums, device)
    report = {
        "adapter": stats,
        "base_mean": sum(base) / len(base),
        "adapter_mean": sum(adapted) / len(adapted),
        "disabled_equals_base": disabled == base,
        "max_disabled_diff": max(abs(a - b) for a, b in zip(disabled, base, strict=True)),
        "rows": {"base": base, "adapter": adapted},
    }
    args.out.write_text(json.dumps(report, indent=1))
    sys.stdout.write(json.dumps({k: v for k, v in report.items() if k != "rows"}) + "\n")
    if not (stats["finite"] and stats["lora_B_nonzero"] == stats["lora_B_total"] and report["disabled_equals_base"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
