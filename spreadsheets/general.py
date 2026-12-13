"""Build and verify the four sealed regression subsets without serving a model."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from spreadsheets import bfcl, gsm8k, ifeval, mmlu, probes
from spreadsheets.audit import digest
from spreadsheets.general_files import pins, verify_file

SEED = 401
_TOOL_PREFIX = (
    "Choose one available function only if it satisfies the request. Return one tool call and no text, "
    "or reply exactly NO_CALL if no function applies. Request: "
)
_PROTOCOL = Path(__file__).with_name("protocol.json")


def _normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _rank(row):
    return hashlib.sha256(f"{SEED}|{row['domain']}|{row['id']}".encode()).digest()


def select(candidates, quotas, development, seen=None):
    """Filter before ranking within strata. Return selected rows and an answer-free audit."""
    seen = set() if seen is None else seen
    groups = {key: [] for key in quotas}
    ids, excluded = set(), []
    for item, row, reason in candidates:
        if item in ids:
            raise ValueError(f"duplicate ID {item}")
        ids.add(item)
        if not reason:
            normalized = _normalize(row["prompt"])
            if normalized in development:
                reason = "development"
            elif normalized in seen:
                reason = "duplicate"
            else:
                if row["domain"] == "tools":
                    row = {**row, "prompt": _TOOL_PREFIX + row["prompt"]}
                request = probes.probe_request(row)
                if len(json.dumps(request, ensure_ascii=False).encode()) > 6144:
                    reason = "length"
                else:
                    seen.add(normalized)
                    groups[row.get("stratum", "all")].append(dict(row, id=item))
        if reason:
            excluded.append({"id": item, "reason": reason})
    selected = []
    for name, size in quotas.items():
        if len(groups[name]) < size:
            raise ValueError(f"Too few eligible {name} items")
        selected.extend(sorted(groups[name], key=_rank)[:size])
    return selected, {
        "eligible": {key: len(rows) for key, rows in groups.items()},
        "excluded": excluded,
        "items": [{"id": r["id"], "sha256": digest(r), "stratum": r.get("stratum", "all")} for r in selected],
    }


def correct(row, text="", call=None, truncated=False):
    """Grade a single parsed response. Fail truncated and unexpected tool responses."""
    if truncated:
        return False
    if row["domain"] == "tools":
        return bfcl.correct(row, text, call)
    if call is not None or not isinstance(text, str):
        return False
    if row["domain"] == "instruction":
        return ifeval.correct(row, text)
    if row["domain"] in ("knowledge", "math"):
        return probes.correct(row, text)
    raise ValueError("Unknown general domain")


def load_suite(folder):
    """Verify every source and selected row before exposing the keyed evaluation set."""
    spec = pins()
    for name, source in spec["sources"].items():
        verify_file(folder / name, source["sha256"])
    math_report, math_rows = gsm8k.load_subset(folder / "test.parquet")
    reports = {"math": math_report}
    rows = list(math_rows)
    development = {_normalize(row["prompt"].removesuffix(probes.MATH_SUFFIX)) for row in probes.build_probes()}
    seen = {_normalize(row["prompt"].removesuffix(probes.MATH_SUFFIX)) for row in math_rows}
    for name, records, quotas in (
        ("instruction", ifeval.candidates(folder / "ifeval.jsonl"), {"all": 64}),
        ("knowledge", mmlu.candidates(folder / "mmlu.parquet"), dict.fromkeys(mmlu.SUBJECTS, 8)),
        ("multiple", bfcl.candidates(folder, "multiple"), {"all": 32}),
        ("irrelevance", bfcl.candidates(folder, "irrelevance"), {"all": 32}),
    ):
        chosen, reports[name] = select(records, quotas, development, seen)
        rows.extend(chosen)
    if len({r["id"] for r in rows}) != 256:
        raise ValueError("Expected 256 distinct sealed IDs")
    report = {"seed": SEED, "sources": spec["sources"], "subsets": reports, "grader_version": 1}
    if digest(report) != spec["sha256"]:
        raise ValueError(f"Sealed suite drift: {digest(report)}")
    return report, rows


def token_inputs(rows, folder):
    """Produce identical pinned model inputs for both endpoints or reject the whole set."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    config = json.loads(_PROTOCOL.read_text())
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        verify_file(folder / name, config[name.split(".")[0] + "_sha256"])
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    prefixes = []
    for row in rows:
        request = probes.probe_request(row)
        ids = tok.apply_chat_template(
            request["prompt"],
            tools=request["tools"] or None,
            reasoning_effort=config["general"]["reasoning_effort"],
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        if len(ids) + config["general"]["max_generated"] > config["max_context"]:
            raise ValueError("General request exceeds the frozen context")
        prefixes.append(ids)
    fingerprint = digest(prefixes)
    if fingerprint != pins()["prefix_sha256"]:
        raise ValueError(f"General prompt token drift: {fingerprint}")
    return prefixes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    manifest, rows = load_suite(args.folder)
    if args.tokenizer:
        manifest["prefix_sha256"] = digest(token_inputs(rows, args.tokenizer))
    sys.stdout.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
