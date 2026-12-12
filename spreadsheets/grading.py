"""Score a transcript against independent numeric expectations and hidden changes."""

from dataclasses import dataclass
from math import isclose, isfinite

from spreadsheets.actions import Rejected, Workbook
from spreadsheets.arithmetic import FormulaError, recalculate
from spreadsheets.projects import Project


@dataclass(frozen=True)
class Grade:
    status: str
    outputs: tuple[dict[str, float], ...] = ()

    @property
    def scored(self):
        return self.status not in ("invalid_reference", "evaluator_error")


def _outputs(cells, case):
    rows = []
    for change in ({}, *case.scenarios):
        values = recalculate(cells | change)
        rows.append({key: values[key] for key in case.expected[0]})
    return tuple(rows)


def _correct(rows, expected):
    return all(
        isclose(actual[key], value, rel_tol=1e-10, abs_tol=1e-7)
        for actual, target in zip(rows, expected, strict=True)
        for key, value in target.items()
    )


def _valid(case):
    if len(case.expected) != 4 or len(case.scenarios) != 3 or not case.editable:
        return False
    if len({frozenset(change.items()) for change in case.scenarios}) != 3:
        return False
    if (case.category == "clean") != (not case.repair):
        return False
    if not case.repair.keys() <= set(case.editable) <= case.expected[0].keys():
        return False
    if any(row.keys() != case.expected[0].keys() for row in case.expected):
        return False
    if any(
        not change
        or any(
            type(case.cells[key]) not in (int, float)
            or type(value) not in (int, float)
            or not isfinite(value)
            or case.cells[key] == value
            for key, value in change.items()
        )
        for change in case.scenarios
    ):
        return False
    if any(all(isclose(row[key], case.expected[0][key]) for row in case.expected[1:]) for key in case.repair):
        return False
    before = _outputs(case.cells, case)
    if not case.repair:
        return _correct(before, case.expected)
    if _correct(before, case.expected):
        return False
    return _correct(_outputs(case.cells | case.repair, case), case.expected)


def _grade(case: Project, actions: list[dict]) -> Grade:
    """Grade model errors as failures and withhold corrupt references from scoring."""
    try:
        if not _valid(case):
            return Grade("invalid_reference")
    except (FormulaError, KeyError, TypeError, OverflowError):
        return Grade("invalid_reference")
    if not isinstance(actions, list):
        return Grade("malformed")
    book = Workbook(case)
    try:
        for action in actions:
            book.step(action)
    except Rejected as exc:
        return Grade(str(exc))
    if not book.finished:
        return Grade("malformed")
    if book.edited and not case.repair:
        return Grade("clean_edit")
    try:
        rows = _outputs(book.cells, case)
    except FormulaError:
        return Grade("invalid_formula")
    return Grade("pass" if _correct(rows, case.expected) else "wrong", rows)


def grade(case: Project, actions: list[dict]) -> Grade:
    """Handle exhaustion separately from candidate formula errors."""
    try:
        return _grade(case, actions)
    except RecursionError:
        return Grade("evaluator_error")
