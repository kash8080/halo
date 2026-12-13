"""End-to-end spreadsheet repair controls."""

from dataclasses import replace

import pytest

from spreadsheets.actions import Rejected, Workbook
from spreadsheets.grading import grade
from spreadsheets.prepare import verify_engine
from spreadsheets.projects import loan


def test_monthly_interest():
    case = loan()
    result = grade(
        case,
        [
            {"op": "write", "cell": "Debt!B2", "value": "=Inputs!B1*Inputs!B2/12"},
            {"op": "finish"},
        ],
    )
    assert result.status == "pass"
    assert [row["Debt!B2"] for row in result.outputs] == pytest.approx([100, 150, 200, 50])
    assert [row["Debt!B3"] for row in result.outputs] == pytest.approx([12100, 12150, 24200, 6050])


def write(value, cell="Debt!B2"):
    return {"op": "write", "cell": cell, "value": value}


def test_live_equivalence_and_pasted_value():
    case = loan()
    finish = {"op": "finish"}
    assert grade(case, [write("=B1/12*Inputs!$B$2"), finish]).status == "pass"
    pasted = grade(case, [write(100), finish])
    assert pasted.status == "wrong"
    assert pasted.outputs[0] == case.expected[0]
    assert pasted.outputs[1]["Debt!B2"] == 100 != case.expected[1]["Debt!B2"]
    assert grade(case, [finish]).status == "wrong"


def test_protected_and_clean():
    case = loan()
    finish = {"op": "finish"}
    assert grade(case, [write(0.1, "Inputs!B2"), finish]).status == "protected"
    assert grade(case, [write("=B2+B1", "Debt!B3"), finish]).status == "protected"
    clean = replace(case, cells=case.cells | case.repair, repair={}, category="clean")
    assert grade(clean, [finish]).status == "pass"
    assert grade(clean, [write("=B1*Inputs!B2/12"), finish]).status == "clean_edit"
    assert grade(case, [{"op": "finish", "value": 1}]).status == "malformed"
    assert grade(case, []).status == "malformed"
    assert grade(case, [write("=B1*Inputs!B2/12")]).status == "malformed"
    assert grade(case, [finish, finish]).status == "malformed"


def test_broken_reference_is_ungraded():
    case = loan()
    for bad in (
        replace(case, cells=case.cells | {"Debt!B3": "=Z9"}),
        replace(case, repair={"Debt!B2": "=B1*Inputs!B2"}),
        replace(case, scenarios=case.scenarios[:2]),
        replace(case, expected=({},) * 4),
    ):
        assert grade(bad, [{"op": "finish"}]).status == "invalid_reference"


def test_model_errors():
    for bad in ("=B2", "=B1/0", "=Z9", "=#REF!", "=[other]Tab!A1", "=NOW()", "=1+", "text", "=A1", "=SUM(A1:Z99)"):
        assert grade(loan(), [write(bad), {"op": "finish"}]).status == "invalid_formula", bad


def test_absolute_value():
    case = loan()
    finish = {"op": "finish"}
    assert grade(case, [write("=ABS(-Inputs!B1)*abs(Inputs!$B$2 - 0)/12"), finish]).status == "pass"
    assert grade(case, [write("=ABS(Inputs!B1*Inputs!B2)"), finish]).status == "wrong"
    for bad in ("=ABS()", "=ABS(B1,B1)", "=ABS B1", "=ABS(Inputs!B1:B2)", "=ABSB1", "=ABS(B1"):
        assert grade(case, [write(bad), finish]).status == "invalid_formula", bad
    repaired = replace(case, repair={"Debt!B2": "=ABS(-Inputs!B1)*Inputs!B2/12"})
    assert verify_engine([repaired], timeout=120) == 3


def test_inspection_on_copy():
    case = loan()
    book = Workbook(case)
    assert book.view().keys() == {"task", "addresses", "editable"}
    inspect = {"op": "inspect", "cells": ["Debt!B2", "Debt!B3"]}
    assert book.step(inspect)["Debt!B3"] == {"raw": "=B1+B2", "value": 13200}
    book.step(write("=SUM(Inputs!$B$1)*inputs!b2 / 12"))
    assert book.step(inspect)["Debt!B3"]["value"] == 12100
    assert case.cells["Debt!B2"] == "=Inputs!B1*Inputs!B2"
    with pytest.raises(Rejected, match="malformed"):
        book.step({"op": "inspect", "cells": ["Debt!B3"] * 17})


def test_duplicate_scenarios_do_not_reward_fixed_rate():
    case = loan()
    broken = replace(case, scenarios=(case.scenarios[1],) * 3, expected=(case.expected[0],) + (case.expected[2],) * 3)
    assert not grade(broken, [write("=B1*0.1/12"), {"op": "finish"}]).scored


def test_bounded_formulas():
    for bad in ("=" + "(" * 75 + "B1" + ")" * 75, "=" + "-" * 120 + "B1"):
        assert grade(loan(), [write(bad), {"op": "finish"}]).status == "invalid_formula"


def test_equivalent_multi_cell_repair_and_hidden_division_error():
    case = loan()
    finish = {"op": "finish"}
    assert grade(case, [write("=Inputs!$B$1+0", "Debt!B1"), write("=Inputs!B2*(B1/12)"), finish]).status == "pass"
    assert grade(case, [write("=B1/(Inputs!B2-0.15)"), finish]).status == "invalid_formula"
    assert grade(case, [write("=B1*Inputs!B2/12"), write("=Inputs!B1+1", "Debt!B1"), finish]).status == "wrong"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
