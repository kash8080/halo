"""Bounded workbook tools. Only the working copy is visible to the caller."""

from math import isfinite

from spreadsheets.arithmetic import FormulaError, recalculate
from spreadsheets.projects import Project

MAX_TURNS = 16
MAX_READ = 16


class Rejected(ValueError):
    """An attempted action is outside the workbook contract."""


class Workbook:
    def __init__(self, case: Project):
        self.cells = case.cells.copy()
        self.editable = case.editable
        self.instruction = case.instruction
        self.finished = False
        self.edited = False
        self.turns = 0

    def view(self):
        return {
            "task": (
                "Inspect the workbook and repair any incorrect formulas. Keep calculations live. "
                "If it is already correct, finish without writing. " + self.instruction
            ),
            "addresses": sorted(self.cells),
            "editable": sorted(self.editable),
        }

    def step(self, action):
        self.turns += 1
        if self.finished or self.turns > MAX_TURNS or not isinstance(action, dict):
            raise Rejected("malformed")
        if action == {"op": "finish"}:
            self.finished = True
            return {"finished": True}
        if action.get("op") == "inspect" and action.keys() == {"op", "cells"}:
            keys = action["cells"]
            if (
                not isinstance(keys, list)
                or not 1 <= len(keys) <= MAX_READ
                or not all(isinstance(k, str) and k in self.cells for k in keys)
            ):
                raise Rejected("malformed")
            values = recalculate(self.cells)
            return {k: {"raw": self.cells[k], "value": values.get(k, self.cells[k])} for k in keys}
        if action.get("op") != "write" or action.keys() != {"op", "cell", "value"}:
            raise Rejected("malformed")
        key, value = action["cell"], action["value"]
        if not isinstance(key, str) or key not in self.cells:
            raise Rejected("malformed")
        if key not in self.editable:
            raise Rejected("protected")
        if type(value) not in (int, float, str) or (
            not isinstance(value, str) and (abs(value) > 1e15 or not isfinite(value))
        ):
            raise Rejected("malformed")
        candidate = self.cells | {key: value}
        try:
            if key not in recalculate(candidate):
                raise Rejected("invalid_formula")
        except FormulaError as exc:
            raise Rejected("invalid_formula") from exc
        self.cells = candidate
        self.edited = True
        return {"written": key}
