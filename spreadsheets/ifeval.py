"""Strict subset of Google Research IFEval at e6890f85757dd84e27ca6df2dd30651dafad28e0."""

import json
from functools import cache
from pathlib import Path
from string import ascii_letters

from spreadsheets.general_files import pins, verify_file

_LANGUAGE_DETECTION = frozenset(
    {"language:response_language", "change_case:english_lowercase", "change_case:english_capital"}
)
_PUNKT = frozenset({"change_case:capital_word_frequency", "length_constraints:number_sentences"})


def _exclusion(instructions, kwargs):
    if not instructions or len(instructions) != len(kwargs):
        raise ValueError("IFEval constraints are missing or misaligned")
    if _LANGUAGE_DETECTION.intersection(instructions):
        return "language_detector"
    if _PUNKT.intersection(instructions):
        return "punkt"
    for name, options in zip(instructions, kwargs, strict=True):
        if name == "keywords:letter_frequency":
            letter = options["letter"]
            if len(letter) != 1 or letter not in ascii_letters:
                return "random_letter"
    return None


def candidates(path):
    """Keep a whole prompt only when every constraint is deterministic and offline."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = str(item["key"])
            answer = {"instruction_id_list": item["instruction_id_list"], "kwargs": item["kwargs"]}
            reason = _exclusion(answer["instruction_id_list"], answer["kwargs"])
            if reason:
                yield key, None, reason
            else:
                yield key, {"domain": "instruction", "prompt": item["prompt"], "tools": [], "answer": answer}, None


@cache
def _checker():
    from instruction_following_eval import evaluation_lib  # noqa: PLC0415

    for name, source in pins()["strict_checker"].items():
        verify_file(Path(evaluation_lib.__file__).with_name(name), source["sha256"])
    return evaluation_lib


def correct(row, text):
    """Score the unmodified response with Google's strict prompt-level checker."""
    evaluation_lib = _checker()
    answer = row["answer"]
    if _exclusion(answer["instruction_id_list"], answer["kwargs"]):
        raise ValueError("Excluded IFEval constraints")
    example = evaluation_lib.InputExample(key=0, prompt=row["prompt"], **answer)
    result = evaluation_lib.test_instruction_following_strict(example, {example.prompt: text})
    return result.follow_all_instructions
