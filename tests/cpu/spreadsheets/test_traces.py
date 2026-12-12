"""Reconstruct every training prefix through the visible workbook interface."""

import pytest

from spreadsheets.actions import Workbook
from spreadsheets.generate import generate
from spreadsheets.grading import grade
from spreadsheets.traces import decision


def test_verified_decisions():
    for i in range(12):
        case = generate("train", 103, i)
        row = decision(case)
        book = Workbook(case)
        assert row["view"] == book.view()
        assert row["view"].keys() == {"addresses", "editable", "task"}
        actions = []
        for step in row["history"]:
            assert step["result"] == book.step(step["action"])
            actions.append(step["action"])
        assert row["target"]["op"] == ("write" if case.repair else "finish")
        actions.append(row["target"])
        if case.repair:
            actions.append({"op": "finish"})
        assert grade(case, actions).status == "pass"
    with pytest.raises(ValueError, match="training"):
        decision(generate("dev", 103, 0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
