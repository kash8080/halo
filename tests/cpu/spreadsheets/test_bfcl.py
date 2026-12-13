"""Synthetic controls for the local call and abstention diagnostic."""

import json

import pytest

from spreadsheets.bfcl import candidates, correct


def _write(folder, kind, options):
    question = {
        "id": "synthetic",
        "question": [[{"role": "user", "content": "Synthetic request"}]],
        "function": [
            {
                "name": "demo.count",
                "description": "Synthetic tool",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "count": {"type": "integer"},
                        "flag": {"type": "boolean"},
                        "sizes": {"type": "array", "items": {"type": "float"}},
                    },
                    "required": ["count"],
                },
            }
        ],
    }
    truth = {"id": "synthetic", "ground_truth": [{"demo.count": options}]}
    (folder / f"{kind}.json").write_text(json.dumps(question))
    (folder / "answers.json").write_text(json.dumps(truth))
    return next(candidates(folder, kind))


def test_optional_and_typed(tmp_path):
    options = {"count": [1, 3], "flag": ["", False], "sizes": [[1.0, 2.0]]}
    source, row, reason = _write(tmp_path, "multiple", options)
    assert source == "synthetic" and reason is None
    assert row["tools"][0]["function"]["parameters"]["type"] == "object"
    args = {"count": 3, "sizes": [1.0, 2.0]}
    call = {"name": "demo_count", "arguments": args}
    assert correct(row, "", call)
    assert correct(row, "", dict(call, arguments=dict(args, count=1, flag=False)))
    for bad in ({"count": True}, {"count": 1.0}, {"flag": 0}, {"flag": ""}, {"sizes": [1, 2]}, {"other": 2}):
        assert not correct(row, "", dict(call, arguments=args | bad))
    assert not correct(row, "", dict(call, arguments={"count": 1}))
    assert not correct(row, "", dict(call, name="other"))
    assert not correct(row, "", [call, call])
    assert not correct(row, "NO_CALL", call)
    assert not correct(row, "NO_CALL", None)


def test_no_call(tmp_path):
    _, row, reason = _write(tmp_path, "irrelevance", {})
    assert reason is None
    assert correct(row, "NO_CALL", None)
    assert not correct(row, "", None)
    assert not correct(row, "NO_CALL.", None)
    assert not correct(row, "NO_CALL", {})


def test_incomplete_reference(tmp_path):
    _, row, reason = _write(tmp_path, "multiple", {"count": [1]})
    assert row is None and reason


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
