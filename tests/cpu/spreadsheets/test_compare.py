"""Check the pilot partitions, visible prefixes and last-action loss."""

import json
from collections import Counter

import pytest

from spreadsheets.actions import MAX_READ, MAX_TURNS, Workbook
from spreadsheets.compare import PROTOCOL, build_comparison, build_row, last_weights, workbook_request
from spreadsheets.generate import generate
from spreadsheets.traces import decision


def test_comparison(subtests):
    report = build_comparison(103)
    assert not report["overlaps"]
    assert {key: len(rows) for key, rows in report["splits"].items()} == {
        "train": 48,
        "tinker": 12,
        "halo": 12,
        "timing": 12,
    }
    rows = [r for group in report["splits"].values() for r in group]
    assert len({r["id"] for r in rows}) == len({r["family"] for r in rows}) == 84
    for name, rows in report["splits"].items():
        with subtests.test(name):
            assert sorted(Counter(r["category"] for r in rows).values()) == [len(rows) // 6] * 6
    assert report["splits"]["tinker"][0]["id"] == "dev-103-0"
    assert report["splits"]["halo"][0]["id"] == "dev-103-12"


def test_visible_rows(subtests):
    for i in range(32):
        case = generate("train", 103, i)
        trace = decision(case)
        row = build_row(case, trace)
        with subtests.test(i):
            assert row.keys() == {"prompt", "tools", "reasoning_effort"}
            assert row["reasoning_effort"] == PROTOCOL["workbook"]["reasoning_effort"]
            schemas = json.loads(row["tools"])
            assert [t["function"]["name"] for t in schemas] == ["inspect", "write", "finish"]
            assert schemas[-1]["function"]["parameters"]["properties"] == {}
            book = Workbook(case)
            visible = json.loads(row["prompt"][0]["content"])["workbook"]
            batches = visible.pop("address_batches")
            assert all(1 <= len(batch) <= MAX_READ for batch in batches)
            visible["addresses"] = [address for batch in batches for address in batch]
            assert visible == book.view()
            for index, message in enumerate(row["prompt"][1::2], 1):
                (call,) = message["tool_calls"]
                fn = call["function"]
                action = {"op": fn["name"], **json.loads(fn["arguments"])}
                if index <= len(trace["history"]):
                    result = row["prompt"][index * 2]
                    assert result["tool_call_id"] == call["id"]
                    assert json.loads(result["content"]) == book.step(action)
                else:
                    assert action == trace["target"]
            assert len(row["prompt"]) == 2 + 2 * len(trace["history"])
    trace["view"]["hidden"] = case.scenarios
    with pytest.raises(ValueError, match="trace"):
        build_row(case, trace)


def test_protocol():
    request = workbook_request({"addresses": ["Sheet!A1"]})
    rules = json.loads(request["prompt"][0]["content"])["rules"]
    inspect = request["tools"][0]["function"]
    caps = PROTOCOL["workbook"]
    assert request["reasoning_effort"] == caps["reasoning_effort"] == "low"
    assert inspect["parameters"]["properties"]["cells"]["maxItems"] == caps["max_read"] == MAX_READ
    assert f"{MAX_READ} cells per call" in inspect["description"]
    assert f"{MAX_READ} cells per call" in rules
    assert caps["max_turns"] == MAX_TURNS and f"{MAX_TURNS} calls" in rules
    assert caps["max_tokens_per_turn"] <= caps["max_generated"] < PROTOCOL["max_context"]
    assert PROTOCOL["version"] == 2
    assert "ABS" in request["tools"][1]["function"]["description"]


def test_shifted_weights():
    assert last_weights([7, 1, 2], [7, 1, 2, 4, 6], [0, 1, 0, 1, 1]) == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="prefix"):
        last_weights([8], [7, 1], [0, 1])
    with pytest.raises(ValueError, match="weight"):
        last_weights([7], [7, 1], [0, 0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
