"""Score the 256 sealed general items greedily against one vLLM server at VLLM_SERVER_URL.

Both endpoints receive the pinned token IDs from general.token_inputs, so neither side retokenizes. Google's strict
IFEval checker must be importable. Writes run.json, results.jsonl and summary.json under --out.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tml_renderers import renderers
from transformers import AutoTokenizer

from spreadsheets import general as suite
from spreadsheets.audit import digest
from spreadsheets.episodes import EFFORTS, PROTOCOL, Log, Server, general, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder prepared by spreadsheets.general_files")
    parser.add_argument(
        "--tokenizer", type=Path, required=True, help="directory holding the release's tokenizer files"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest, rows = suite.load_suite(args.data)
    prefixes = suite.token_inputs(rows, args.tokenizer)
    server = Server(os.environ["VLLM_SERVER_URL"])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    renderer = renderers.Inkling2(effort=EFFORTS[PROTOCOL["general"]["reasoning_effort"]])
    run = {
        "server": server.url,
        "model": server.model,
        "protocol": PROTOCOL,
        "suite_sha256": digest(manifest),
        "prefix_sha256": digest(prefixes),
        "items": len(rows),
        "concurrency": args.concurrency,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=1))
    results_log = Log(args.out / "results.jsonl")
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        jobs = [
            pool.submit(general, server, renderer, tokenizer, row, ids, suite.correct)
            for row, ids in zip(rows, prefixes, strict=True)
        ]
        results = []
        for row, job in zip(rows, jobs, strict=True):
            try:
                result = job.result()
            except Exception as exc:  # an infrastructure fault: kept and counted, never retried here
                result = {"kind": "error", "id": row["id"], "error": repr(exc)[:500]}
            results_log(**result)
            results.append(result)
    summary = summarize([r for r in results if r["kind"] != "error"], time.monotonic() - start)
    summary["errors"] = sum(r["kind"] == "error" for r in results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
