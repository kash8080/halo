"""Selection and scoring controls using invented examples only."""

import json

import pytest

from spreadsheets.gsm8k import build_subset, verify_source
from spreadsheets.probes import correct, probe_request


def test_subset():
    examples = [{"question": f"Find the square of {i}.", "answer": f"scratch work\n#### {i * i:,}"} for i in range(70)]
    examples += [
        {"question": "Find THE square of 1!", "answer": "#### 1"},
        {"question": "What is 7 times 6?", "answer": "#### 42"},
        {"question": "Missing key", "answer": "2"},
        {"question": "Double key", "answer": "#### 2\n#### 3"},
        {"question": "Invalid grouping", "answer": "#### 12,34"},
        {"question": "X" * 8500, "answer": "#### 2"},
    ]
    manifest, rows = build_subset(examples)
    assert len(rows) == len({row["id"] for row in rows}) == 64
    assert manifest == build_subset(examples)[0]
    assert [row["id"] for row in rows] == [record["id"] for record in manifest["items"]]
    assert [entry["reason"] for entry in manifest["excluded"]] == [
        "duplicate",
        "development",
        "answer",
        "answer",
        "answer",
        "length",
    ]
    assert "Find the square" not in json.dumps(manifest)
    assert "scratch work" not in json.dumps(rows)
    for row in rows:
        key = str(int(row["id"].split(":")[-1]) ** 2)
        request = probe_request(row)
        assert request == {
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "tools": [],
            "reasoning_effort": "high",
        }
        assert correct(row, text=key + ".0")
        assert not correct(row, text=key, truncated=True)
        assert not correct(row, text=key + " units")
        assert not correct(row, text=key, call={})
    with pytest.raises(ValueError, match="64"):
        build_subset(examples[:63])


def test_source_drift(tmp_path):
    source = tmp_path / "test.parquet"
    source.write_bytes(b"other source")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_source(source)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
