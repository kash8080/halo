"""Check a vLLM server at VLLM_SERVER_URL against the local renderer and record paired log-probabilities.

Writes probe.json under --out: server identity, /tokenize parity on chat prompts and full training rows,
teacher-forced masked NLL on the training rows, greedy repeats with log-probabilities, vLLM's tool parser against the
local parser, and aggregate sampling throughput. Records token IDs and numbers only, no reply text.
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

from spreadsheets.actions import Workbook
from spreadsheets.compare import PROTOCOL, workbook_request
from spreadsheets.episodes import STOP, Server, hub_ids, parse_single, sha256
from spreadsheets.generate import generate


def _messages(row):
    return json.loads(json.dumps(row["prompt"]))


def tokenize_parity(server, tokenizer, requests):
    """vLLM's chat rendering against the release template rendered locally."""
    mismatches = []
    for name, messages, tools, effort, generation in requests:
        body = {
            "model": server.model,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": generation,
            "chat_template_kwargs": {"reasoning_effort": effort},
        }
        served = server.post("/tokenize", body)["tokens"]
        local = (
            hub_ids(tokenizer, messages, tools, effort)
            if generation
            else tokenizer.apply_chat_template(
                _hub_args(messages), tools=tools, reasoning_effort=effort, return_dict=True
            )["input_ids"]
        )
        if served != local:
            first = next(
                (i for i, (a, b) in enumerate(zip(served, local, strict=False)) if a != b),
                min(len(served), len(local)),
            )
            mismatches.append({"name": name, "served": len(served), "local": len(local), "first_difference": first})
    return {"checked": len(requests), "mismatches": mismatches}


def _hub_args(messages):
    for message in messages:
        for call in message.get("tool_calls") or []:
            if isinstance(call["function"]["arguments"], str):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    return messages


def masked_nll(server, datums):
    """Teacher-forced NLL of each row's weighted target tokens, from prompt log-probabilities."""
    rows = []
    for d in datums:
        ids = d["input"] + d["target"][-1:]
        body = {"model": server.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
        (choice,) = server.post("/v1/completions", body)["choices"]
        scored = choice["prompt_logprobs"]
        total = 0.0
        for position, weight in enumerate(d["weights"]):
            if weight:
                entry = scored[position + 1][str(ids[position + 1])]
                total -= entry["logprob"]
        rows.append(total / sum(d["weights"]))
    return {"rows": [round(x, 6) for x in rows], "mean": sum(rows) / len(rows)}


def greedy(server, prompts, max_tokens=96):
    out = []
    for ids in prompts:
        body = {
            "model": server.model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 0,
            "logprobs": 0,
            "stop_token_ids": [STOP],
            "skip_special_tokens": False,
            "return_token_ids": True,
        }
        (choice,) = server.post("/v1/completions", body)["choices"]
        out.append({"tokens": choice["token_ids"], "logprobs": choice["logprobs"]["token_logprobs"]})
    return out


def compare_greedy(first, second):
    same = sum(a["tokens"] == b["tokens"] for a, b in zip(first, second, strict=True))
    diffs = []
    for a, b in zip(first, second, strict=True):
        for x, y, ta, tb in zip(a["logprobs"], b["logprobs"], a["tokens"], b["tokens"], strict=False):
            if ta != tb:
                break
            diffs.append(abs(x - y))
    return {"identical_sequences": same, "of": len(first), "max_abs_logprob_diff": max(diffs, default=0.0)}


def tool_parser_parity(server, renderer, requests):
    """vLLM's inkling tool parser against the local parser on the same greedy reply."""
    rows = []
    for name, request in requests:
        body = {
            "model": server.model,
            "messages": request["prompt"],
            "tools": request["tools"],
            "temperature": 0.0,
            "seed": 0,
            "max_tokens": PROTOCOL["workbook"]["max_tokens_per_turn"],
            "chat_template_kwargs": {"reasoning_effort": request["reasoning_effort"]},
            "return_token_ids": True,
        }
        (choice,) = server.post("/v1/chat/completions", body)["choices"]
        served = [
            {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
            for c in choice["message"].get("tool_calls") or []
        ]
        tokens = list(choice["token_ids"])
        if choice["finish_reason"] in ("stop", "tool_calls") and tokens[-1:] != [STOP]:
            tokens.append(STOP)
        _, parser = renderer.render_for_completion([])
        try:
            local = [
                {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
                for c in parse_single(parser, tokens).get("tool_calls") or []
            ]
        except Exception as exc:  # recorded as a disagreement
            local = f"parse:{type(exc).__name__}"
        rows.append(
            {
                "name": name,
                "finish": choice["finish_reason"],
                "count": len(tokens),
                "agree": served == local,
                "served_calls": len(served),
                "has_reasoning": bool(
                    choice["message"].get("reasoning_content") or choice["message"].get("reasoning")
                ),
                "calls_sha256": sha256(served),
            }
        )
    return {"checked": len(rows), "agree": sum(r["agree"] for r in rows), "rows": rows}


def throughput(server, prompts, concurrency=32, max_tokens=512):
    def one(i):
        body = {
            "model": server.model,
            "prompt": prompts[i % len(prompts)],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": 1000 + i,
            "ignore_eos": True,
            "return_token_ids": True,
        }
        (choice,) = server.post("/v1/completions", body)["choices"]
        return len(choice["token_ids"])

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        counts = list(pool.map(one, range(concurrency)))
    seconds = time.monotonic() - start
    return {
        "concurrency": concurrency,
        "tokens": sum(counts),
        "seconds": round(seconds, 2),
        "tokens_per_second": round(sum(counts) / seconds, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument(
        "--artifacts", type=Path, required=True, help="protocol v3 artifacts: rows.jsonl, tokens.jsonl"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    server = Server(os.environ["VLLM_SERVER_URL"])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    low = renderers.Inkling2(effort=0.2)
    rows = [json.loads(x) for x in (args.artifacts / "rows.jsonl").read_text().splitlines()]
    datums = [json.loads(x) for x in (args.artifacts / "tokens.jsonl").read_text().splitlines()]
    timing = [
        workbook_request(Workbook(generate("timing", PROTOCOL["generation_seeds"]["pilot"], i)).view())
        for i in range(12)
    ]
    report = {"model": server.model, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for path in ("/version", "/v1/models"):
        try:
            report[path] = server._get(path)
        except OSError as exc:
            report[path] = repr(exc)
    requests = [(f"timing-{i}", r["prompt"], r["tools"], "low", True) for i, r in enumerate(timing)]
    for i, row in enumerate(rows):
        tools = json.loads(row["tools"])
        requests.append((f"row-{i}-prefix", _messages(row)[:-1], tools, "low", True))
        requests.append((f"row-{i}-full", _messages(row), tools, "low", False))
    report["tokenize"] = tokenize_parity(server, tokenizer, requests)
    report["nll"] = masked_nll(server, datums)
    prompts = [hub_ids(tokenizer, r["prompt"], r["tools"], "low") for r in timing[:6]]
    first, second = greedy(server, prompts), greedy(server, prompts)
    report["greedy"] = {"repeat": compare_greedy(first, second), "runs": [first, second]}
    report["tool_parser"] = tool_parser_parity(server, low, [(f"timing-{i}", r) for i, r in enumerate(timing)])
    report["throughput"] = throughput(server, prompts)
    (args.out / "probe.json").write_text(json.dumps(report, indent=1))
    sys.stdout.write(
        json.dumps(
            {k: v for k, v in report.items() if k in ("tokenize", "nll", "throughput")}
            | {
                "greedy_repeat": report["greedy"]["repeat"],
                "tool_agree": report["tool_parser"]["agree"],
                "tokenize_mismatches": len(report["tokenize"]["mismatches"]),
            },
            default=str,
        )[:4000]
        + "\n"
    )


if __name__ == "__main__":
    main()
