"""Adversarial split and behavior controls."""

from dataclasses import replace

import pytest

from spreadsheets.audit import audit, controls
from spreadsheets.generate import generate


def test_relabelled_project():
    case = generate("train", 103, 0)
    disguised = replace(
        case,
        family="other",
        project_id="other",
        cells={
            k.replace("Loan!", "Model!"): v.replace("Loan!", "Model!") if isinstance(v, str) else v + 1
            for k, v in case.cells.items()
        },
        instruction="Review these monthly figures.",
    )
    assert audit({"train": [case], "dev": [disguised]})["overlaps"]
    assert audit({"a": [case], "b": [case]})["overlaps"]


def test_generated_controls(subtests):
    groups = {s: [generate(s, 103, i) for i in range(12)] for s in ("train", "dev", "timing")}
    assert not audit(groups)["overlaps"]
    for cases in groups.values():
        for case in cases:
            with subtests.test(case.project_id):
                results = controls(case)
                assert results["reference"].status == "pass"
                assert results["protected"].status == "protected"
                if case.repair:
                    assert results["alternate"].status == "pass"
                    assert results["unchanged"].status == "wrong"
                    assert results["pasted"].status == "wrong"
                else:
                    assert results["needless"].status == "clean_edit"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
