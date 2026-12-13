"""Exercise the development checks without contacting a model."""

from collections import Counter

import pytest

from spreadsheets.probes import build_probes, correct


def test_dev_suite(subtests):
    rows = build_probes()
    assert len({row["id"] for row in rows}) == len({row["prompt"] for row in rows}) == 64
    assert Counter(row["domain"] for row in rows) == {"instruction": 16, "knowledge": 16, "math": 16, "tools": 16}
    assert Counter(row["domain"] for row in rows if row["pilot"]) == {
        "instruction": 2,
        "knowledge": 2,
        "math": 2,
        "tools": 2,
    }
    for row in rows:
        with subtests.test(row["id"]):
            key = row["answer"]
            output = {"call": key} if isinstance(key, dict) else {"text": key}
            assert correct(row, **output)
            assert not correct(row, **output, truncated=True)
            assert not correct(row, text="=SUM(A1:B4)")
    tool, no_call = [r for r in rows if r["domain"] == "tools" and r["pilot"]]
    assert correct(tool, call={"name": "turn", "arguments": {"degrees": 90}})
    assert not correct(tool, call={"name": "turn", "arguments": {"degrees": True}})
    assert not correct(tool, call={"name": "turn", "arguments": {"degrees": 91}})
    assert not correct(tool, text="OK", call=tool["answer"])
    assert not correct(no_call, call=tool["answer"])
    assert correct(no_call, text="NO_CALL")
    math = next(r for r in rows if r["domain"] == "math")
    assert correct(math, text="42.0")
    assert not correct(math, text="42 points")
    assert not correct(math, text="NaN")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
