"""Cross-split overlap screening and behavioral controls."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from itertools import combinations, product

from spreadsheets.grading import grade


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _fingerprint(case):
    words = set(re.findall(r"[a-z]+", case.instruction.lower()))
    shape, references = Counter(), Counter()
    for key, value in case.cells.items():
        address = key.split("!")[1]
        if isinstance(value, str) and value.startswith("="):
            formula = re.sub(r"[A-Z]+!", "!", value.upper().replace("$", ""))
            references[address, formula] += 1
            shape[address, "formula"] += 1
        else:
            shape[address, "label" if isinstance(value, str) else "number"] += 1
    return words, shape, references


def _similarity(left, right):
    if isinstance(left, Counter):
        return (left & right).total() / max(1, (left | right).total())
    return len(left & right) / max(1, len(left | right))


def audit(groups):
    """Screen both exact content and near matches independent of numeric inputs."""
    rows = {}
    fingerprints = {}
    for split, cases in groups.items():
        rows[split] = []
        for case in cases:
            rows[split].append(
                {
                    "id": case.project_id,
                    "family": case.family,
                    "category": case.category,
                    "project_sha256": digest(asdict(case)),
                    "cells_sha256": digest(case.cells),
                }
            )
            fingerprints[id(case)] = _fingerprint(case)
    overlaps = []
    maxima = {}
    for left, right in combinations(groups, 2):
        peak = [0.0] * 3
        for a, b in product(groups[left], groups[right]):
            scores = [_similarity(x, y) for x, y in zip(fingerprints[id(a)], fingerprints[id(b)], strict=True)]
            peak = [max(x, y) for x, y in zip(peak, scores, strict=True)]
            words, shape, refs = scores
            if (
                a.project_id == b.project_id
                or a.family == b.family
                or a.cells == b.cells
                or shape >= 0.85
                and refs >= 0.75
                or words >= 0.85
                and refs >= 0.5
            ):
                overlaps.append((a.project_id, b.project_id, scores))
        maxima[f"{left}/{right}"] = dict(zip(("words", "shape", "references"), peak, strict=True))
    return {"splits": rows, "max_jaccard": maxima, "overlaps": overlaps}


def actions_for(case):
    return [{"op": "write", "cell": key, "value": value} for key, value in case.repair.items()] + [{"op": "finish"}]


def alternate(formula):
    """Express arithmetic with different operations or operand order."""
    expr = formula[1:]
    if expr.startswith("SUM("):
        return f"=SUM({expr[4:-1]},0)"
    if "*" in expr:
        base, rate = expr.split("*")
        return f"=({rate})*{base}"
    if "-" in expr:
        left, right = expr.split("-")
        return f"={left}+(-{right})"
    left, right = expr.split("+")
    return f"={right}+{left}"


def controls(case):
    """Probe a known repair, an alternative, a fixed value, and collateral writes."""

    def attempt(key, value):
        return grade(case, [{"op": "write", "cell": key, "value": value}, {"op": "finish"}])

    protected = next(key for key in case.cells if key not in case.editable)
    results = {
        "reference": grade(case, actions_for(case)),
        "unchanged": grade(case, [{"op": "finish"}]),
        "protected": attempt(protected, 0),
    }
    if case.repair:
        ((key, formula),) = case.repair.items()
        results["alternate"] = attempt(key, alternate(formula))
        results["pasted"] = attempt(key, case.expected[0][key])
        results["wrong"] = attempt(key, f"=({formula[1:]})+1")
    else:
        key = case.editable[0]
        results["needless"] = attempt(key, f"=({case.cells[key][1:]})*1")
    return results
