"""Partition the synthetic pilot and export verified last-action examples."""

import argparse
import json
from pathlib import Path

from spreadsheets.actions import MAX_READ, MAX_TURNS, Workbook
from spreadsheets.audit import audit, digest
from spreadsheets.generate import VERSION, generate
from spreadsheets.traces import decision

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


SLOTS = {
    "train": ("train", range(48)),
    "tinker": ("dev", range(12)),
    "halo": ("dev", range(12, 24)),
    "timing": ("timing", range(12)),
}


def build_comparison(seed):
    """Reserve both development subsets by index before drawing any mutations."""
    report = audit({name: [generate(split, seed, i) for i in indices] for name, (split, indices) in SLOTS.items()})
    if report["overlaps"]:
        raise ValueError(f"Cross-split matches: {report['overlaps']}")
    return report


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def tool_schema(name, description, properties):
    schema = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


def workbook_tools():
    return [
        tool_schema(
            "inspect",
            f"Read 1 to {MAX_READ} cells per call using exact sheet-qualified addresses. Split larger reads across calls.",
            {"cells": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_READ}},
        ),
        tool_schema(
            "write",
            "Replace one editable cell and recalculate. Use live formulas beginning with =. Supported operations are +, -, *, /, parentheses, A1 references, $ anchors, SUM over ranges and ABS of one expression.",
            {"cell": {"type": "string"}, "value": {"type": ["string", "number"]}},
        ),
        tool_schema("finish", "Submit the workbook in its current state.", {}),
    ]


def workbook_request(view):
    """Build the user request from a visible workbook view alone."""
    visible = dict(view)
    addresses = visible.pop("addresses")
    visible["address_batches"] = [addresses[i : i + MAX_READ] for i in range(0, len(addresses), MAX_READ)]
    task = {
        "workbook": visible,
        "rules": f"Use one tool call per turn. Inspect at most {MAX_READ} cells per call. Each address batch fits one inspect call. Finish within {MAX_TURNS} calls, including finish.",
    }
    return {
        "prompt": [{"role": "user", "content": compact_json(task)}],
        "tools": workbook_tools(),
        "reasoning_effort": PROTOCOL["workbook"]["reasoning_effort"],
    }


def _call(action, index):
    args = dict(action)
    function = {"name": args.pop("op"), "arguments": compact_json(args)}
    call = {"id": f"call_{index}", "type": "function", "function": function}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def build_row(case, trace):
    """Require a complete public replay and a passing target before exporting a row."""
    if digest(trace) != digest(decision(case)):
        raise ValueError(f"Unexpected trace for {case.project_id}")
    row = workbook_request(trace["view"])
    # Arrow would union the argument properties across different tools.
    row["tools"] = compact_json(row["tools"])
    prompt = row["prompt"]
    for index, step in enumerate(trace["history"]):
        action = step["action"]
        prompt.extend(
            [
                _call(action, index),
                {
                    "role": "tool",
                    "name": action["op"],
                    "tool_call_id": f"call_{index}",
                    "content": compact_json(step["result"]),
                },
            ]
        )
    prompt.append(_call(trace["target"], len(trace["history"])))
    return row


def last_weights(prefix, tokens, weights):
    """Align next-token loss to the final assistant action, including its stop."""
    if not prefix or tokens[: len(prefix)] != prefix or len(prefix) >= len(tokens):
        raise ValueError("Inconsistent completion prefix")
    if len(weights) != len(tokens) or not all(w == 1 for w in weights[len(prefix) :]):
        raise ValueError("Missing target loss weight")
    return [0] * (len(prefix) - 1) + [1] * (len(tokens) - len(prefix))


def _load(path):
    return json.loads(path.read_text())


def export(pilot, output):
    """Check the original control run and keep project metadata separate from prompts."""
    source = _load(pilot / "audit.json")
    verified = _load(pilot / "verified.json")
    if verified["audit_sha256"] != digest(source) or source["version"] != VERSION:
        raise ValueError("Unexpected pilot audit")
    seed = source["seed"]
    report = build_comparison(seed)
    requests = {}
    for name, rows in report["splits"].items():
        for row in rows:
            split, _, index = row["id"].split("-")
            project = _load(pilot / split / f"{row['id']}.json")["project"]
            if row != source["splits"][split][int(index)] or digest(project) != row["project_sha256"]:
                raise ValueError(f"Project mismatch for {row['id']}")
            if name != "train":
                case = generate(split, seed, int(index))
                request = workbook_request(Workbook(case).view())
                requests.setdefault(name, []).append(compact_json(request))
                row["request_sha256"] = digest(request)
    traces = [json.loads(line) for line in (pilot / "actions.jsonl").read_text().splitlines()]
    examples = []
    actions = []
    for i, trace, meta in zip(range(32), traces, verified["actions"], strict=True):
        case = generate("train", seed, i)
        if meta != {"id": case.project_id, "action_sha256": digest(trace), "target": trace["target"]["op"]}:
            raise ValueError(f"Provenance mismatch for {case.project_id}")
        row = build_row(case, trace)
        examples.append(compact_json(row))
        actions.append({**meta, "row_sha256": digest(row)})
    report.update(version=source["version"], seed=seed, actions=actions, source_sha256=digest(source))
    if output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Write data outside the checkout")
    output.mkdir(parents=True, exist_ok=False)
    for name, items in requests.items():
        (output / f"{name}.jsonl").write_text("\n".join(items) + "\n")
    (output / "rows.jsonl").write_text("\n".join(examples) + "\n")
    (output / "comparison.json").write_text(compact_json(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.pilot, args.output)
