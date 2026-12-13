"""Only complete, verified episodes from recordable states become training or validation rows."""

import hashlib
import json

import pytest

pytest.importorskip("tml_renderers")

from spreadsheets import selection  # noqa: E402
from spreadsheets.compare import PROTOCOL, workbook_tools  # noqa: E402
from spreadsheets.episodes import is_recordable  # noqa: E402
from spreadsheets.generate import VERSION  # noqa: E402
from spreadsheets.selection import rank_passes, row_split, rows_for  # noqa: E402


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


def test_rank_passes_prefers_fewest_actions_then_tokens_then_seed():
    traces = [
        _trace("train-103-0", 409, "pass", ["inspect", "inspect", "finish"]),
        _trace("train-103-0", 401, "pass", ["inspect", "finish"], generated=300),
        _trace("train-103-0", 419, "pass", ["inspect", "finish"], generated=200),
        _trace("train-103-0", 421, "pass", ["inspect", "finish"], generated=200),
        _trace("train-103-1", 401, "wrong", ["finish"]),
        _trace("train-103-1", 409, "wrong", ["finish"]),
    ]
    ranked, report = rank_passes(traces)
    assert list(ranked) == ["train-103-0"]
    assert [t["seed"] for t in ranked["train-103-0"]] == [419, 421, 401, 409]
    assert report["train-103-0"]["passes"] == 4
    assert report["train-103-0"]["distinct_passing"] == 2
    assert report["train-103-1"] == {
        "attempts": 2,
        "passes": 0,
        "distinct_passing": 0,
        "ends": {"truncated": 2},
        "grades": {"wrong": 2},
    }


def test_rank_passes_refuses_a_repeated_seed():
    trace = _trace("train-103-0", 401, "pass", ["finish"])
    with pytest.raises(ValueError, match="seed"):
        rank_passes([trace, dict(trace)])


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


def _record(root, model, traces, **overrides):
    run = root / model / "client-0"
    run.mkdir(parents=True)
    metadata = {
        "model": model,
        "protocol": PROTOCOL,
        "record": True,
        "projects": [t["project"] for t in traces],
        "inference_seed": traces[0]["seed"],
        "split": "train",
        "generation_seed": 103,
        "generator_version": VERSION,
        **overrides,
    }
    (run / "run.json").write_text(json.dumps(metadata))
    (run / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    return run


def test_export_retries_a_complete_trace_or_drops_the_entire_project(tmp_path, monkeypatch):
    monkeypatch.setitem(PROTOCOL, "tokenizer_sha256", hashlib.sha256(b"").hexdigest())
    (tmp_path / "tokenizer.json").touch()
    monkeypatch.setattr(selection.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(selection.renderers, "Inkling2", lambda **kw: None)

    def verify(row, reply, renderer, tokenizer, limit):
        if reply == [1]:
            raise ValueError("Example exceeds token budget")
        return {"input_ids": reply, "trained": [0]}, {"tokens": 1, "target": 1}

    monkeypatch.setattr(selection, "verify", verify)
    short = [_trace(f"train-103-{i}", 401, "pass", ["inspect", "finish"]) for i in range(2)]
    stock = _record(tmp_path, "stock", short)
    longer = _trace("train-103-0", 431, "pass", ["inspect", "inspect", "finish"])
    longer["replies"] = [[7], [8], [9]]
    teacher = _record(tmp_path, "teacher-48", [longer])
    parent = {"label": "teacher-48", "model_dir": "/models/merged"}
    (teacher.parent / "run.json").write_text(json.dumps(parent))
    output = tmp_path / "rows"
    summary = selection.export([stock, teacher], tmp_path, output, 8192)
    assert summary["states_with_pass"] == 2
    assert summary["states_selected"] == 1
    assert summary["excluded_rows"] == {"Example exceeds token budget": 2}
    assert summary["excluded_traces"] == 2
    assert summary["sources"][0]["model"] == "stock"
    assert summary["sources"][1]["model_dir"] == "/models/merged"
    selected = summary["per_state"]["train-103-0"]
    assert selected["chosen_seed"] == 431 and selected["model"] == "teacher-48"
    assert selected["excluded"][0]["seed"] == 401
    assert "chosen_seed" not in summary["per_state"]["train-103-1"]
    assert len((output / "train.jsonl").read_text().splitlines()) == 3
    tokens = [json.loads(line) for line in (output / "tokens-train.jsonl").read_text().splitlines()]
    assert [t["input_ids"] for t in tokens] == [[7], [8], [9]]


@pytest.mark.parametrize(
    "overrides",
    [{"projects": ["train-103-1"]}, {"inference_seed": 419}, {"split": "dev"}, {"generator_version": -1}],
)
def test_export_refuses_inconsistent_recordings(tmp_path, overrides):
    run = _record(tmp_path, "stock", [_trace("train-103-0", 401, "pass", ["finish"])], **overrides)
    with pytest.raises(ValueError, match="metadata"):
        selection.export([run], tmp_path, tmp_path / "rows", 8192)


def test_export_refuses_inconsistent_model_label(tmp_path):
    run = _record(tmp_path, "stock", [_trace("train-103-0", 401, "pass", ["finish"])])
    (run.parent / "run.json").write_text(json.dumps({"label": "teacher-48", "model_dir": "/models/merged"}))
    with pytest.raises(ValueError, match="model"):
        selection.export([run], tmp_path, tmp_path / "rows", 8192)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
