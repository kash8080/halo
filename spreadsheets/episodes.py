"""Run workbook repair episodes and general checks against one vLLM server at VLLM_SERVER_URL.

Prompts are rendered locally with the pinned Inkling 2 renderer, checked against the release's chat template every turn,
and sent as token IDs to /v1/completions. Replies are parsed locally, so vLLM's tool parser is not on the scoring path.
The final family opens at any generation seed except the pilot seed, after an overlap screen against every pilot-seed
workbook a model or selection has seen. Writes run.json, turns.jsonl, results.jsonl and summary.json under --out.
Reasoning and reply text are written only with --record, to traces.jsonl, and only for training states and the Tinker
development slot.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from tml_renderers import chat, renderers
from transformers import AutoTokenizer

from spreadsheets.actions import Rejected, Workbook
from spreadsheets.audit import audit
from spreadsheets.compare import PROTOCOL, SLOTS, workbook_request
from spreadsheets.generate import VERSION, generate
from spreadsheets.grading import grade
from spreadsheets.probes import build_probes, correct, probe_request

EFFORTS = {"low": 0.2, "high": 0.9}
STOP = PROTOCOL["stop_token_id"]
# Every pilot-seed workbook that sampling, training, selection or timing used, as a count from index 0 per split.
RECORDED = {"train": 248, "dev": 108, "timing": 12}


def check_generation(split, seed):
    """Raise SystemExit unless the split may run at this generation seed."""
    seeds = PROTOCOL["generation_seeds"]
    if split == "final" and seed == seeds["pilot"]:
        raise SystemExit("The final family never runs at the pilot seed that holds training and development")
    if split != "final" and seed == seeds["final"]:
        raise SystemExit("The reported final seed runs only as the final split")


@cache
def _recorded():
    return {
        split: [generate(split, PROTOCOL["generation_seeds"]["pilot"], i) for i in range(n)]
        for split, n in RECORDED.items()
    }


def audit_final(cases):
    """Screen final cases against every recorded pilot-seed workbook. Return the report, or raise SystemExit on an overlap."""
    report = audit({**_recorded(), "final": list(cases)})
    if report["overlaps"]:
        raise SystemExit(f"Final workbooks overlap recorded ones: {report['overlaps'][:5]}")
    return report


def is_recordable(split, index):
    """Only training states and the Tinker development slot may become training or validation rows."""
    kind, indices = SLOTS["tinker"]
    return split == "train" or (split == kind and index in indices)


def sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def flatten(spans):
    return [token for span in spans for token in span.span.tokens]


def hub_ids(tokenizer, history, tools, effort):
    """Render the same history through the release's Jinja template."""
    copy = json.loads(json.dumps(history))
    for message in copy:
        for call in message.get("tool_calls") or []:
            if isinstance(call["function"]["arguments"], str):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    return tokenizer.apply_chat_template(
        copy, tools=tools or None, reasoning_effort=effort, add_generation_prompt=True, return_dict=True
    )["input_ids"]


def reply_tokens(choice):
    """Return the sampled IDs ending at the stop token when the server stopped on it."""
    tokens = list(choice["token_ids"])
    stopped = choice["finish_reason"] == "stop"
    if stopped and tokens[-1:] != [STOP]:
        tokens.append(STOP)
    return tokens, stopped


class Server:
    def __init__(self, url, timeout=600):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.model = self._get("/v1/models")["data"][0]["id"]

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=30) as response:
            return json.load(response)

    def post(self, path, body):
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        retries = PROTOCOL["max_transport_retries"]
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except OSError:
                if attempt == retries:
                    raise
                time.sleep(2)

    def complete(self, ids, max_tokens, temperature, top_p, seed):
        body = {
            "model": self.model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stop_token_ids": [STOP],
            "skip_special_tokens": False,
            "return_token_ids": True,
        }
        (choice,) = self.post("/v1/completions", body)["choices"]
        return reply_tokens(choice)


class Log:
    def __init__(self, path):
        self.stream = path.open("x")
        self.lock = threading.Lock()

    def __call__(self, **record):
        with self.lock:
            self.stream.write(json.dumps(record, sort_keys=True) + "\n")
            self.stream.flush()


def parse_single(parser, tokens):
    (message,) = chat.MessageList.from_messages(parser.parse_tokens(tokens).messages).to_openai_chat_dicts()
    return message


def episode(server, renderer, tokenizer, case, seed, log):
    cfg = PROTOCOL["workbook"]
    book = Workbook(case)
    request = workbook_request(book.view())
    history = list(request["prompt"])
    actions, writes, replies, generated, end, rejected = [], [], [], 0, "turn_limit", None
    start = time.monotonic()
    for turn in range(cfg["max_turns"]):
        spans, parser = renderer.render_for_completion(
            chat.OpenAIMessage.from_openai_chat_dicts(history, request["tools"])
        )
        ids = flatten(spans)
        if ids != hub_ids(tokenizer, history, request["tools"], cfg["reasoning_effort"]):
            end = "render_mismatch"
            break
        cap = min(cfg["max_tokens_per_turn"], cfg["max_generated"] - generated, PROTOCOL["max_context"] - len(ids))
        if cap <= 0:
            end = "budget"
            break
        t0 = time.monotonic()
        tokens, stopped = server.complete(ids, cap, cfg["temperature"], cfg["top_p"], seed)
        generated += len(tokens)
        log(
            kind="turn",
            project=case.project_id,
            seed=seed,
            turn=turn,
            prefix=len(ids),
            cap=cap,
            stopped=stopped,
            count=len(tokens),
            seconds=round(time.monotonic() - t0, 3),
            sha256=sha256(tokens),
        )
        if not stopped:
            end = "truncated"
            break
        try:
            message = parse_single(parser, tokens)
            (call,) = message.get("tool_calls") or []
            name, args = call["function"]["name"], json.loads(call["function"]["arguments"])
            if not isinstance(args, dict) or "op" in args:
                raise ValueError("bad arguments")
        except Exception as exc:  # any parse or shape failure is a malformed call
            end = f"malformed_call:{type(exc).__name__}"
            break
        call["id"] = f"call_{turn}"
        history.append(message)
        replies.append(tokens)
        action = {"op": name, **args}
        actions.append(action)
        if name == "write":
            writes.append({"cell": args.get("cell"), "value": args.get("value")})
        try:
            value = book.step(action)
        except Rejected as exc:
            rejected, end = str(exc), f"rejected:{exc}"
            break
        if book.finished:
            end = "finished"
            break
        history.append(
            {
                "role": "tool",
                "name": name,
                "tool_call_id": call["id"],
                "content": json.dumps(value, sort_keys=True, separators=(",", ":")),
            }
        )
    seconds = time.monotonic() - start
    t0 = time.monotonic()
    status = grade(case, actions).status
    return {
        "kind": "episode",
        "project": case.project_id,
        "category": case.category,
        "seed": seed,
        "end": end,
        "grade": status,
        "turns": len(actions),
        "generated": generated,
        "seconds": round(seconds, 3),
        "grade_seconds": round(time.monotonic() - t0, 3),
        "clean_write_attempt": case.category == "clean" and bool(writes),
        "writes": writes,
        "rejected": rejected,
        "ops": [a["op"] for a in actions],
        "trace": {"history": history, "replies": replies},
    }


def general(server, renderer, tokenizer, row, ids=None, grader=correct):
    """Score one prompt greedily. With ids, send those pinned tokens and record whether the renderer agrees."""
    cfg = PROTOCOL["general"]
    request = probe_request(row)
    spans, parser = renderer.render_for_completion(
        chat.OpenAIMessage.from_openai_chat_dicts(request["prompt"], request["tools"] or None)
    )
    rendered = flatten(spans)
    if ids is None:
        ids = rendered
        parity = ids == hub_ids(tokenizer, request["prompt"], request["tools"], "high")
    else:
        parity = rendered == ids
    t0 = time.monotonic()
    tokens, stopped = server.complete(ids, cfg["max_generated"], cfg["temperature"], cfg["top_p"], cfg["seed"])
    text, call, problem = "", None, None
    if stopped:
        try:
            message = parse_single(parser, tokens)
            text = message.get("content") or ""
            calls = message.get("tool_calls") or []
            if len(calls) > 1:
                problem = "multiple_calls"
            elif calls:
                call = {
                    "name": calls[0]["function"]["name"],
                    "arguments": json.loads(calls[0]["function"]["arguments"]),
                }
        except Exception as exc:  # recorded, scored as incorrect
            problem = f"parse:{type(exc).__name__}"
    return {
        "kind": "general",
        "id": row["id"],
        "domain": row["domain"],
        "parity": parity,
        "prompt": len(ids),
        "count": len(tokens),
        "stopped": stopped,
        "seconds": round(time.monotonic() - t0, 3),
        "problem": problem,
        "correct": problem is None and grader(row, text, call, not stopped),
        "answer_sha256": sha256([text, call]),
    }


def summarize(results, wall):
    episodes = [r for r in results if r["kind"] == "episode"]
    generals = [r for r in results if r["kind"] == "general"]
    summary = {"wall_seconds": round(wall, 1), "episodes": len(episodes), "general": len(generals)}
    if episodes:
        times = sorted(r["seconds"] + r["grade_seconds"] for r in episodes)
        summary |= {
            "pass": sum(r["grade"] == "pass" for r in episodes),
            "grades": dict(Counter(r["grade"] for r in episodes)),
            "ends": dict(Counter(r["end"].split(":")[0] for r in episodes)),
            "by_category": {
                c: f"{sum(r['grade'] == 'pass' for r in episodes if r['category'] == c)}/"
                f"{sum(r['category'] == c for r in episodes)}"
                for c in sorted({r["category"] for r in episodes})
            },
            "clean_write_attempts": sum(r["clean_write_attempt"] for r in episodes),
            "generated_tokens": sum(r["generated"] for r in episodes),
            "episode_p50": statistics.median(times),
            "episode_p90": times[min(len(times) - 1, int(0.9 * len(times)))],
            "grade_seconds": round(sum(r["grade_seconds"] for r in episodes), 2),
        }
    if generals:
        summary |= {
            "general_correct": sum(r["correct"] for r in generals),
            "general_parity": sum(r["parity"] for r in generals),
            "general_truncated": sum(not r["stopped"] for r in generals),
            "general_tokens": {
                "prompt": sum(r["prompt"] for r in generals),
                "generated": sum(r["count"] for r in generals),
            },
            "general_by_domain": {
                d: f"{sum(r['correct'] for r in generals if r['domain'] == d)}/"
                f"{sum(r['domain'] == d for r in generals)}"
                for d in sorted({r["domain"] for r in generals})
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, help="directory holding the release's tokenizer files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="timing", choices=("timing", "dev", "train", "final"))
    parser.add_argument("--generation-seed", type=int, default=PROTOCOL["generation_seeds"]["pilot"])
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=PROTOCOL["workbook"]["seeds"][0])
    parser.add_argument("--general", action="store_true", help="also run the 64 development general prompts")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--record", action="store_true", help="also write each episode's messages and sampled IDs")
    args = parser.parse_args()
    check_generation(args.split, args.generation_seed)
    if args.record and not all(is_recordable(args.split, i) for i in range(args.first, args.first + args.count)):
        raise SystemExit("Only training states and the Tinker development slot may be recorded")
    cases = [generate(args.split, args.generation_seed, i) for i in range(args.first, args.first + args.count)]
    screen = audit_final(cases) if args.split == "final" else None
    args.out.mkdir(parents=True, exist_ok=False)
    if screen:
        (args.out / "audit.json").write_text(json.dumps(screen, indent=1))
    server = Server(os.environ["VLLM_SERVER_URL"])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer_sha = hashlib.sha256((Path(args.tokenizer) / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer_sha != PROTOCOL["tokenizer_sha256"]:
        raise SystemExit("Tokenizer differs from the protocol's")
    low, high = (renderers.Inkling2(effort=EFFORTS[k]) for k in ("low", "high"))
    probes = build_probes() if args.general else []
    run = {
        "server": server.url,
        "model": server.model,
        "protocol": PROTOCOL,
        "generator_version": VERSION,
        "split": args.split,
        "generation_seed": args.generation_seed,
        "projects": [c.project_id for c in cases],
        "audit_max_jaccard": screen and screen["max_jaccard"],
        "inference_seed": args.seed,
        "general": len(probes),
        "concurrency": args.concurrency,
        "record": args.record,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=1))
    log = Log(args.out / "turns.jsonl")
    results_log = Log(args.out / "results.jsonl")
    traces_log = Log(args.out / "traces.jsonl") if args.record else None
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        jobs = [pool.submit(episode, server, low, tokenizer, case, args.seed, log) for case in cases]
        jobs += [pool.submit(general, server, high, tokenizer, row) for row in probes]
        results = []
        for job in jobs:
            try:
                result = job.result()
            except Exception as exc:  # an infrastructure fault: kept and counted, never retried here
                result = {"kind": "error", "error": repr(exc)[:500]}
            trace = result.pop("trace", None)
            if traces_log and trace:
                keys = ("project", "category", "seed", "grade", "end", "turns", "generated")
                traces_log(**{k: result[k] for k in keys}, **trace)
            results_log(**result)
            results.append(result)
    summary = summarize([r for r in results if r["kind"] != "error"], time.monotonic() - start)
    summary["errors"] = sum(r["kind"] == "error" for r in results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
