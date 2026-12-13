"""Reproducibility and partition controls for synthetic projects."""

import re

import pytest

from spreadsheets.generate import generate
from spreadsheets.grading import grade

_COST = re.compile(r"([+-])((?:Plan|Prior)!B[0-9]+)")


def test_sign_conventions_are_stated(subtests):
    for split in ("train", "timing", "dev", "final"):
        for i in range(24):
            case = generate(split, 29, i)
            with subtests.test(id=case.project_id):
                assert "credit" in case.instruction
                for sheet in ("Plan", "Prior"):
                    negative = case.cells[f"{sheet}!B1"].endswith("entered negative")
                    values = [v for k, v in case.cells.items() if k.startswith(f"{sheet}!B") and k != f"{sheet}!B1"]
                    assert all((v < 0) == negative for v in values)
                for key, formula in case.cells.items():
                    if key in case.repair or not isinstance(formula, str):
                        continue
                    for sign, ref in _COST.findall(formula):
                        assert (sign == "+") == case.cells[ref.split("!")[0] + "!B1"].endswith("entered negative")


def test_credit_scenario_rejects_magnitudes(subtests):
    """A cost entered with the opposite sign is a credit, so ABS rewrites change results."""
    for split in ("train", "timing", "dev", "final"):
        for i in range(24):
            case = generate(split, 29, i)
            formulas = (f for k, f in case.cells.items() if k not in case.repair and isinstance(f, str))
            costs = {ref for f in formulas for _, ref in _COST.findall(f)}
            assert any(all(s[ref] * case.cells[ref] < 0 for ref in costs) for s in case.scenarios)
            if not case.repair:
                continue
            with subtests.test(id=case.project_id):
                finish = [{"op": "finish"}]
                fixed = [{"op": "write", "cell": k, "value": v} for k, v in case.repair.items()]
                assert grade(case, fixed + finish).status == "pass"
                key = next(k for k in case.editable if k not in case.repair and _COST.search(str(case.cells[k])))
                magnitude = _COST.sub(r"-ABS(\2)", case.cells[key])
                assert (
                    grade(case, [*fixed, {"op": "write", "cell": key, "value": magnitude}, *finish]).status == "wrong"
                )
                if case.category == "sign":
                    ((cell, formula),) = case.repair.items()
                    rewrite = {"op": "write", "cell": cell, "value": _COST.sub(r"-ABS(\2)", formula)}
                    assert grade(case, [rewrite, *finish]).status == "wrong"


def test_replay_and_balance(subtests):
    for split in ("train", "timing", "dev"):
        with subtests.test(split=split):
            cases = [generate(split, 103, i) for i in range(12)]
            assert cases == [generate(split, 103, i) for i in range(12)]
            assert len({case.project_id for case in cases}) == len(cases)
            for category in ("monthly", "sign", "range", "anchor", "cross_sheet", "clean"):
                assert sum(case.category == category for case in cases) == 2
            for i, case in enumerate(cases):
                assert case.cells != generate(split, 104, i).cells
                assert len(case.expected) == 4
                assert len(case.scenarios) == 3
                assert set(case.editable) <= case.expected[0].keys()
                assert bool(case.repair) == (case.category != "clean")
                for cell, formula in case.repair.items():
                    assert cell in case.editable
                    assert case.cells[cell] != formula
                    assert case.expected[0][cell] != case.expected[1][cell]


def test_split_boundaries():
    seen = set()
    for split in ("train", "timing", "dev"):
        families = {generate(split, 103, i).family for i in range(12)}
        assert len(families) == 12
        assert families.isdisjoint(seen)
        seen.update(families)
    with pytest.raises(ValueError, match="nonnegative"):
        generate("train", 103, -1)
    with pytest.raises(ValueError, match="train"):
        generate("unknown", 103, 0)


def test_layout_variation():
    cases = [generate("train", 29, i) for i in range(96)]
    assert len({case.instruction for case in cases}) >= 2
    structures = {
        tuple(sorted((key, value) for key, value in (case.cells | case.repair).items() if isinstance(value, str)))
        for case in cases
    }
    assert len(structures) == len(cases)


def test_defects_have_legitimate_counterparts():
    cases = [generate("train", 29, i) for i in range(432)]
    clean = {value for case in cases if not case.repair for value in case.cells.values()}
    assert any("+Plan!B" in str(value) for value in clean)
    assert any("Prior!B" in str(value) for value in clean)
    for category in ("monthly", "anchor", "cross_sheet", "sign", "range"):
        broken = {case.cells[cell] for case in cases if case.category == category for cell in case.repair}
        assert broken & clean, category


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
