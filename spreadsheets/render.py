"""Offline comparison of Inkling 2 training, generation and tool-call tokens."""

import argparse
import json
import sys
from pathlib import Path

from tml_renderers import chat, renderers
from transformers import AutoTokenizer

from spreadsheets.audit import digest
from spreadsheets.compare import PROTOCOL, last_weights

EFFORTS = {"low": 0.2, "high": 0.9}


def _flatten(spans):
    return [token for span in spans for token in span.span.tokens]


def _hub(tokenizer, row):
    messages = json.loads(json.dumps(row["prompt"]))
    for message in messages:
        for call in message.get("tool_calls") or []:
            fn = call["function"]
            fn["arguments"] = json.loads(fn["arguments"])
    kwargs = {"tools": row["tools"], "reasoning_effort": row["reasoning_effort"], "return_dict": True}
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(messages, return_assistant_tokens_mask=True, **kwargs)
    return prefix["input_ids"], full["input_ids"], full["assistant_masks"]


def render(row, renderer, tokenizer, limit):
    """Return Tinker input tokens and shifted labels after checking both local renderers."""
    row = {**row, "tools": json.loads(row["tools"])}
    prompt = row["prompt"]
    messages = chat.OpenAIMessage.from_openai_chat_dicts(prompt, row["tools"])
    prefix, parser = renderer.render_for_completion(messages[:-1])
    prefix = _flatten(prefix)
    (example,) = renderer.render_for_sft(messages)
    tokens = _flatten(example.input_token_spans)
    raw = example.per_token_loss_weight_unshifted
    weights = last_weights(prefix, tokens, raw)
    if len(tokens) > limit:
        raise ValueError("Example exceeds token budget")
    if tokens[-1:] != renderer.stop() or tokens[-1] != tokenizer.eos_token_id:
        raise ValueError("Bad sampling stop")
    effort = EFFORTS[row["reasoning_effort"]]
    if renderer.tokenizer.decode(tokens).count(f"Thinking effort level: {effort}") != 1:
        raise ValueError("Wrong thinking effort")
    hub_prefix, hub_tokens, mask = _hub(tokenizer, row)
    if hub_prefix != prefix or hub_tokens != tokens or last_weights(hub_prefix, hub_tokens, mask) != weights:
        raise ValueError("Local template or mask mismatch")
    decoded = parser.parse_tokens(tokens[len(prefix) :]).messages
    (parsed,) = chat.MessageList.from_messages(decoded).to_openai_chat_dicts()
    (call,) = parsed["tool_calls"]
    (expected,) = prompt[-1]["tool_calls"]
    if call["function"]["name"] != expected["function"]["name"] or json.loads(
        call["function"]["arguments"]
    ) != json.loads(expected["function"]["arguments"]):
        raise ValueError("Wrong parsed target")
    datum = {"input": tokens[:-1], "target": tokens[1:], "weights": weights}
    counts = {
        "tokens": len(tokens),
        "target": sum(weights),
        "masked_prior": sum(raw[: len(prefix)]),
        "sha256": digest(datum),
    }
    return datum, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=8192)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    engines = {key: renderers.Inkling2(effort=value) for key, value in EFFORTS.items()}
    if args.data.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Write data outside the checkout")
    audit = json.loads((args.data / "comparison.json").read_text())
    rows = (args.data / "rows.jsonl").read_text().splitlines()
    for split in ("tinker", "halo", "timing", "general"):
        effort = PROTOCOL["general" if split == "general" else "workbook"]["reasoning_effort"]
        renderer = engines[effort]
        lines = (args.data / f"{split}.jsonl").read_text().splitlines()
        if len(lines) != (64 if split == "general" else 12):
            raise ValueError(f"Wrong row count for {split}")
        for i, line in enumerate(lines):
            row = json.loads(line)
            if row["reasoning_effort"] != effort:
                raise ValueError("Request effort mismatch")
            if split != "general" and digest(row) != audit["splits"][split][i]["request_sha256"]:
                raise ValueError("Request mismatch")
            messages = chat.OpenAIMessage.from_openai_chat_dicts(row["prompt"], row["tools"] or None)
            prefix, _ = renderer.render_for_completion(messages)
            ids = tokenizer.apply_chat_template(
                row["prompt"],
                tools=row["tools"] or None,
                reasoning_effort=row["reasoning_effort"],
                add_generation_prompt=True,
                return_dict=True,
            )["input_ids"]
            if _flatten(prefix) != ids or len(ids) >= args.limit:
                raise ValueError(f"Generation prefix mismatch for {split} row {i}")
    with (args.data / "tokens.jsonl").open("x") as stream:
        for line, meta in zip(rows, audit["actions"], strict=True):
            row = json.loads(line)
            if digest(row) != meta["row_sha256"]:
                raise ValueError("Row mismatch")
            datum, report = render(row, engines[PROTOCOL["workbook"]["reasoning_effort"]], tokenizer, args.limit)
            stream.write(json.dumps(datum) + "\n")
            sys.stdout.write(json.dumps({"id": meta["id"], **report}) + "\n")
