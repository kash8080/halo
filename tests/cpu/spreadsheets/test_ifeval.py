"""Test the IFEval adapter on invented constraints and responses only."""

import json

import pytest

from spreadsheets.ifeval import candidates, correct


def _sample(key, constraints, kwargs):
    return {
        "key": key,
        "prompt": "Return a quoted phrase without commas.",
        "instruction_id_list": constraints,
        "kwargs": kwargs,
    }


def test_ifeval_candidates(tmp_path):
    source = tmp_path / "synthetic.jsonl"
    valid = _sample(9, ["startend:quotation", "punctuation:no_comma"], [{}, {}])
    examples = [
        valid,
        _sample(7, ["startend:quotation", "language:response_language"], [{}, {"language": "en"}]),
        _sample(4, ["change_case:capital_word_frequency"], [{"capital_frequency": 3, "capital_relation": "at least"}]),
        _sample(5, ["keywords:letter_frequency"], [{"letter": "?", "let_frequency": 2, "let_relation": "less than"}]),
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in examples))
    first, *rejected = candidates(source)
    assert first == (
        "9",
        {
            "domain": "instruction",
            "prompt": valid["prompt"],
            "tools": [],
            "answer": {"instruction_id_list": valid["instruction_id_list"], "kwargs": [{}, {}]},
        },
        None,
    )
    assert rejected == [("7", None, "language_detector"), ("4", None, "punkt"), ("5", None, "random_letter")]
    source.write_text(json.dumps(_sample(2, ["startend:quotation"], [])))
    with pytest.raises(ValueError, match="constraints"):
        list(candidates(source))


def test_ifeval_strict(tmp_path):
    pytest.importorskip("instruction_following_eval.evaluation_lib")
    source = tmp_path / "synthetic.jsonl"
    source.write_text(json.dumps(_sample(1, ["startend:quotation", "punctuation:no_comma"], [{}, {}])))
    _, row, _ = next(candidates(source))
    assert correct(row, '"plain words"')
    assert not correct(row, '"words, words"')
    assert not correct(row, "plain words")
    assert not correct(row, 'preface\n"plain words"')
    assert not correct(row, "  ")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
