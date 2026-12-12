"""Reference action targets after a fixed scan independent of defect location."""

from spreadsheets.actions import MAX_READ, Workbook
from spreadsheets.audit import actions_for
from spreadsheets.grading import grade


def decision(case):
    if not case.project_id.startswith("train-"):
        raise ValueError("Only training cases can supply reference actions")
    book = Workbook(case)
    view = book.view()
    history = []
    for start in range(0, len(view["addresses"]), MAX_READ):
        inspect = {"op": "inspect", "cells": view["addresses"][start : start + MAX_READ]}
        history.append({"action": inspect, "result": book.step(inspect)})
    actions = actions_for(case)
    if grade(case, [step["action"] for step in history] + actions).status != "pass":
        raise ValueError(f"Unverified trace for {case.project_id}")
    return {"view": view, "history": history, "target": actions[0]}
