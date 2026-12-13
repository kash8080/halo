"""Restricted BFCL static diagnostic. Never invokes a function."""

import json
import re
from math import isfinite
from pathlib import Path

_TYPES = {"integer": int, "boolean": bool, "string": str, "number": float}


def _name(value):
    name = value.replace(".", "_")
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("unsupported_name")
    return name


def _matches(value, schema):
    if schema["type"] == "array":
        return isinstance(value, list) and all(_matches(item, schema["items"]) for item in value)
    if type(value) is not _TYPES[schema["type"]]:
        return False
    return (not isinstance(value, float) or isfinite(value)) and ("enum" not in schema or value in schema["enum"])


def _parameter(spec):
    field = {k: v for k, v in spec.items() if k != "optional"}
    if field["type"] == "float":
        field["type"] = "number"
    elif field["type"] == "array":
        field["items"] = _parameter(field["items"])
    elif field["type"] not in _TYPES:
        raise ValueError("unsupported_parameter")
    if "default" in field and not _matches(field["default"], field):
        raise ValueError("inconsistent_default")
    return field


def _tool(function):
    params = function["parameters"]
    properties = {key: _parameter(value) for key, value in params["properties"].items()}
    if params["type"] != "dict" or not set(params["required"]) <= properties.keys():
        raise ValueError("inconsistent_schema")
    return {
        "type": "function",
        "function": {
            "name": _name(function["name"]),
            "description": function["description"],
            "parameters": {"type": "object", "properties": properties, "required": params["required"]},
        },
    }


def _answer(truth, tools):
    if len(truth) != 1 or len(truth[0]) != 1:
        raise ValueError("not_single_call")
    ((original, arguments),) = truth[0].items()
    name = _name(original)
    if name not in tools:
        raise ValueError("unknown_reference")
    params = tools[name]["parameters"]
    if arguments.keys() != params["properties"].keys():
        raise ValueError("incomplete_reference")
    allowed = {}
    optional = []
    for key, values in arguments.items():
        if not isinstance(values, list) or not values:
            raise ValueError("empty_reference")
        # BFCL marks permissible omission of a non-required argument with an empty string.
        if "" in values:
            if key in params["required"]:
                raise ValueError("ambiguous_required_argument")
            optional.append(key)
        allowed[key] = [v for v in values if v != ""]
        if not all(_matches(v, params["properties"][key]) for v in allowed[key]):
            raise ValueError("reference_schema_mismatch")
    return {"name": name, "allowed": allowed, "optional": optional}


def _read(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def candidates(folder: Path, kind: str):
    """Yield one converted item or explicit exclusion per original source ID."""
    if kind not in ("multiple", "irrelevance"):
        raise ValueError("Expected multiple or irrelevance")
    answers = {}
    if kind == "multiple":
        for row in _read(folder / "answers.json"):
            if row["id"] in answers:
                raise ValueError("Duplicate reference ID")
            answers[row["id"]] = row["ground_truth"]
    for row in _read(folder / f"{kind}.json"):
        source = row["id"]
        try:
            question = row["question"]
            if len(question) != 1 or len(question[0]) != 1 or question[0][0]["role"] != "user":
                raise ValueError("not_single_turn")
            tools = [_tool(f) for f in row["function"]]
            by_name = {t["function"]["name"]: t["function"] for t in tools}
            if not tools or len(by_name) != len(tools):
                raise ValueError("ambiguous_tools")
            answer = _answer(answers[source], by_name) if kind == "multiple" else None
        except ValueError as exc:
            yield source, None, str(exc)
            continue
        yield source, {"domain": "tools", "prompt": question[0][0]["content"], "tools": tools, "answer": answer}, None


def _equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(_equal(a, b) for a, b in zip(actual, expected, strict=True))
    return actual == expected


def correct(row, text, call):
    """Accept one strictly typed call or literal NO_CALL for an irrelevant request."""
    answer = row["answer"]
    if answer is None:
        return call is None and text == "NO_CALL"
    if text not in (None, "") or not isinstance(call, dict) or call.keys() != {"name", "arguments"}:
        return False
    args = call["arguments"]
    if call["name"] != answer["name"] or not isinstance(args, dict):
        return False
    allowed = answer["allowed"]
    if not allowed.keys() - set(answer["optional"]) <= args.keys() <= allowed.keys():
        return False
    return all(any(_equal(value, v) for v in allowed[key]) for key, value in args.items())
