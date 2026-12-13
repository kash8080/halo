"""Selection invariants and response checks on invented records."""

from pathlib import Path

import pytest

from spreadsheets.general import correct, select
from spreadsheets.general_files import prepare, verify_file
from spreadsheets.mmlu import candidate


def test_sources(tmp_path):
    source = tmp_path / "fixture"
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_file(source, "0" * 64)
    with pytest.raises(ValueError, match="outside"):
        prepare(Path(__file__).parent)


def test_keyed_choice():
    data = {
        "question": "Which is an animal?",
        "category": "biology",
        "answer": "B",
        "answer_index": 1,
        "options": ["Slate", "Cat", "Water"],
        "question_id": 13,
    }
    item, row, reason = candidate(data)
    assert item == "13" and reason is None
    assert row["prompt"].splitlines()[2] == "B. Cat"
    assert correct(row, " B ")
    for text in ("B.", "b", "B and C", ""):
        assert not correct(row, text)
    assert not correct(row, "B", truncated=True)
    assert not correct(row, "B", call={"name": "tool"})
    for bad, why in [
        ({"answer": "A"}, "answer"),
        ({"answer_index": True}, "answer"),
        ({"options": ["Cat", "Cat", "Rat"]}, "options"),
        ({"category": "business"}, "subject"),
        ({"question": "Calculate a stock price in Excel"}, "topic"),
    ]:
        assert candidate(data | bad)[2] == why


def test_selection():
    def example(item, text):
        return item, {"prompt": text, "domain": "instruction", "tools": [], "answer": []}, None

    source = [
        example("a", "Hello?"),
        example("b", "HELLO"),
        example("c", "Which is newer?"),
        example("d", "too long" * 1000),
        ("e", None, "unsupported"),
        example("f", "Known"),
    ]
    subset, report = select(source, {"all": 2}, {"known"})
    assert {r["id"] for r in subset} == {"a", "c"}
    assert [v["reason"] for v in report["excluded"]] == ["duplicate", "length", "unsupported", "development"]
    assert select(source, {"all": 2}, {"known"}) == (subset, report)
    with pytest.raises(ValueError, match="eligible"):
        select(source, {"all": 3}, {"known"})
    with pytest.raises(ValueError, match="duplicate ID"):
        select(source + source, {"all": 2}, set())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
