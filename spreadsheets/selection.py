"""Pick one passing stock episode per recordable state and export its turns as SFT rows with explicit splits.

Each kept row is the visible history before one assistant turn plus that turn, reasoning included. A row is kept only
when both renderers agree on it, its loss covers exactly that turn and the re-rendered turn equals the sampled IDs.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tml_renderers import renderers
from transformers import AutoTokenizer

from spreadsheets.audit import digest
from spreadsheets.compare import PROTOCOL, compact_json, workbook_tools
from spreadsheets.episodes import EFFORTS, is_recordable
from spreadsheets.render import render

SPLITS = {"train": "train", "dev": "validation"}


def _calls(trace):
    return [
        (m["tool_calls"][0]["function"]["name"], json.loads(m["tool_calls"][0]["function"]["arguments"]))
        for m in trace["history"]
        if m["role"] == "assistant"
    ]


def choose(traces):
    """Return the shortest passing trace per project (fewest actions, then generated tokens, then seed) and counts."""
    groups = defaultdict(list)
    for trace in traces:
        groups[trace["project"]].append(trace)
    chosen, report = {}, {}
    for project, group in sorted(groups.items()):
        seeds = [trace["seed"] for trace in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Repeated inference seed for {project}")
        passing = [trace for trace in group if trace["grade"] == "pass"]
        report[project] = {
            "attempts": len(group),
            "passes": len(passing),
            "distinct_passing": len({compact_json(_calls(trace)) for trace in passing}),
            "ends": dict(Counter(trace["end"].split(":")[0] for trace in group)),
            "grades": dict(Counter(trace["grade"] for trace in group)),
        }
        if passing:
            chosen[project] = min(passing, key=lambda t: (t["turns"], t["generated"], t["seed"]))
    return chosen, report


def rows_for(trace):
    """One row per assistant turn: the visible history before it, the turn itself and the workbook tools."""
    history = trace["history"]
    turns = [i for i, message in enumerate(history) if message["role"] == "assistant"]
    if len(turns) != len(trace["replies"]):
        raise ValueError(f"{len(trace['replies'])} sampled replies for {len(turns)} assistant turns")
    tools = compact_json(workbook_tools())
    effort = PROTOCOL["workbook"]["reasoning_effort"]
    return [{"prompt": history[: i + 1], "tools": tools, "reasoning_effort": effort} for i in turns]


def row_split(project):
    """Training states feed train, the Tinker development slot feeds validation, anything else is refused."""
    split, seed, index = project.split("-")
    if int(seed) != PROTOCOL["generation_seeds"]["pilot"]:
        raise ValueError(f"Unexpected generation seed in {project}")
    if split not in SPLITS or not is_recordable(split, int(index)):
        raise ValueError(f"{project} may not become a training or validation row")
    return SPLITS[split]


def verify(row, reply, renderer, tokenizer, limit):
    """Render the row as Halo and Tinker would, then require the trained turn to equal the sampled token IDs."""
    datum, counts = render(row, renderer, tokenizer, limit)
    tokens = datum["input"] + datum["target"][-1:]
    start = datum["weights"].index(1) + 1
    if tokens[start:] != reply:
        raise ValueError("Re-rendered turn differs from the sampled tokens")
    return {"input_ids": tokens, "trained": list(range(start, len(tokens)))}, counts


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(runs, tokenizer_dir, output, limit):
    if output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Write data outside the checkout")
    traces, sources = [], []
    for run in runs:
        meta = json.loads((run / "run.json").read_text())
        if meta["protocol"] != PROTOCOL or not meta.get("record"):
            raise ValueError(f"{run} was not recorded under this protocol")
        lines = (run / "traces.jsonl").read_text().splitlines()
        if len(lines) != len(meta["projects"]):
            raise ValueError(f"{run} recorded {len(lines)} of {len(meta['projects'])} episodes")
        traces += [json.loads(line) for line in lines]
        sources.append({"run": str(run), "seed": meta["inference_seed"], "traces_sha256": _sha(run / "traces.jsonl")})
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if _sha(Path(tokenizer_dir) / "tokenizer.json") != PROTOCOL["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the protocol's")
    renderer = renderers.Inkling2(effort=EFFORTS[PROTOCOL["workbook"]["reasoning_effort"]])
    chosen, report = choose(traces)
    rows = {"train": [], "validation": []}
    tokens = {"train": [], "validation": []}
    excluded = Counter()
    for project, trace in chosen.items():
        split = row_split(project)
        kept = 0
        for row, reply in zip(rows_for(trace), trace["replies"], strict=True):
            try:
                datum, counts = verify(row, reply, renderer, tokenizer, limit)
            except ValueError as exc:
                excluded[str(exc)] += 1
                continue
            rows[split].append(compact_json(row))
            tokens[split].append(datum | {"project": project, "row_sha256": digest(row), **counts})
            kept += 1
        report[project] |= {"chosen_seed": trace["seed"], "turns": trace["turns"], "rows": kept, "split": split}
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split in rows:
        for name, items in ((split, rows[split]), (f"tokens-{split}", [compact_json(t) for t in tokens[split]])):
            path = output / f"{name}.jsonl"
            path.write_text("\n".join(items) + "\n")
            files[path.name] = _sha(path)
    groups = list(report.values())
    summary = {
        "sources": sources,
        "attempts": len(traces),
        "passes": sum(trace["grade"] == "pass" for trace in traces),
        "states": len(report),
        "states_with_pass": len(chosen),
        "rows": {split: len(items) for split, items in rows.items()},
        "tokens": {split: sum(t["tokens"] for t in items) for split, items in tokens.items()},
        "target_tokens": {split: sum(t["target"] for t in items) for split, items in tokens.items()},
        "max_row_tokens": max((t["tokens"] for items in tokens.values() for t in items), default=0),
        "excluded_rows": dict(excluded),
        "grpo_groups": {
            "distinct_rewards": sum(0 < g["passes"] < g["attempts"] for g in groups),
            "all_pass": sum(g["passes"] == g["attempts"] for g in groups),
            "no_pass": sum(g["passes"] == 0 for g in groups),
        },
        "files": files,
        "per_state": report,
    }
    (output / "selection.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="episode client directories")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=PROTOCOL["max_context"])
    args = parser.parse_args()
    summary = export(args.runs, args.tokenizer, args.output, args.limit)
    sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != "per_state"}, indent=1) + "\n")
