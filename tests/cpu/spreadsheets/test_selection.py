"""Sampled stock episodes become rows only from the shortest passing trace of a recordable state."""

import json

import pytest

pytest.importorskip("tml_renderers")

from spreadsheets.compare import workbook_tools  # noqa: E402
from spreadsheets.episodes import is_recordable  # noqa: E402
from spreadsheets.selection import choose, row_split, rows_for  # noqa: E402

pytestmark = pytest.mark.cpu


def _call(index, name, args):
    call = {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    return {"role": "assistant", "content": None, "reasoning_content": f"step {index}", "tool_calls": [call]}


def _trace(project, seed, grade, ops, generated=100):
    history = [{"role": "user", "content": "{}"}]
    for index, op in enumerate(ops):
        history.append(_call(index, op, {"cells": ["A!B1"]} if op == "inspect" else {}))
        if op != "finish":
            history.append({"role": "tool", "name": op, "tool_call_id": f"call_{index}", "content": "{}"})
    return {
        "project": project,
        "category": "monthly",
        "seed": seed,
        "grade": grade,
        "end": "finished" if grade == "pass" else "truncated",
        "turns": len(ops),
        "generated": generated,
        "history": history,
        "replies": [[index] for index in range(len(ops))],
    }


def test_choose_prefers_fewest_actions_then_tokens_then_seed():
    traces = [
        _trace("train-103-0", 409, "pass", ["inspect", "inspect", "finish"]),
        _trace("train-103-0", 401, "pass", ["inspect", "finish"], generated=300),
        _trace("train-103-0", 419, "pass", ["inspect", "finish"], generated=200),
        _trace("train-103-0", 421, "pass", ["inspect", "finish"], generated=200),
        _trace("train-103-1", 401, "wrong", ["finish"]),
        _trace("train-103-1", 409, "wrong", ["finish"]),
    ]
    chosen, report = choose(traces)
    assert list(chosen) == ["train-103-0"]
    assert chosen["train-103-0"]["seed"] == 419
    assert report["train-103-0"]["passes"] == 4
    assert report["train-103-0"]["distinct_passing"] == 2
    assert report["train-103-1"] == {
        "attempts": 2,
        "passes": 0,
        "distinct_passing": 0,
        "ends": {"truncated": 2},
        "grades": {"wrong": 2},
    }


def test_choose_refuses_a_repeated_seed():
    trace = _trace("train-103-0", 401, "pass", ["finish"])
    with pytest.raises(ValueError, match="seed"):
        choose([trace, dict(trace)])


def test_rows_end_at_each_assistant_turn():
    trace = _trace("train-103-0", 401, "pass", ["inspect", "inspect", "finish"])
    rows = rows_for(trace)
    assert [len(row["prompt"]) for row in rows] == [2, 4, 6]
    assert all(row["prompt"][-1]["role"] == "assistant" for row in rows)
    assert rows[-1]["prompt"] == trace["history"]
    assert json.loads(rows[0]["tools"]) == workbook_tools()
    assert {row["reasoning_effort"] for row in rows} == {"low"}


def test_rows_refuse_replies_out_of_step_with_turns():
    trace = _trace("train-103-0", 401, "pass", ["inspect", "finish"])
    trace["replies"] = trace["replies"][:1]
    with pytest.raises(ValueError, match="replies"):
        rows_for(trace)


def test_only_training_and_tinker_states_are_recordable():
    assert is_recordable("train", 47)
    assert is_recordable("dev", 0) and is_recordable("dev", 11)
    assert not is_recordable("dev", 12)
    assert not is_recordable("timing", 0)
    assert not is_recordable("final", 0)


def test_row_split_follows_the_state():
    assert row_split("train-103-5") == "train"
    assert row_split("dev-103-3") == "validation"
    with pytest.raises(ValueError, match="dev-103-12"):
        row_split("dev-103-12")
    with pytest.raises(ValueError, match="seed"):
        row_split("train-104-0")
