"""Generate, audit and replay a synthetic CPU pilot outside the checkout."""

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook as ExcelWorkbook
from openpyxl import load_workbook

from spreadsheets.arithmetic import recalculate
from spreadsheets.audit import alternate, audit, controls, digest
from spreadsheets.generate import generate
from spreadsheets.traces import decision

VERSION = 1


def _xlsx(cells, path):
    book = ExcelWorkbook()
    book.remove(book.active)
    for key, value in sorted(cells.items()):
        name, address = key.split("!")
        sheet = book[name] if name in book else book.create_sheet(name)
        sheet[address] = value
    for sheet in book:
        for column in sheet.columns:
            width = max((len(str(c.value)) for c in column if c.data_type != "f"), default=0)
            sheet.column_dimensions[column[0].column_letter].width = max(18, width + 3)
            for cell in column:
                if cell.data_type == "f":
                    cell.number_format = "#,##0.00"
    book.save(path)
    loaded = load_workbook(path)
    for key, value in cells.items():
        sheet, address = key.split("!")
        saved = loaded[sheet][address].value
        if isinstance(value, float) and math.isclose(saved, value, rel_tol=1e-14):
            continue
        if saved != value:
            raise ValueError(f"Workbook round trip failed at {key} for {path.name}")


def _parity_payload(case, cells):
    changes = ({}, *case.scenarios)
    rows = [recalculate(cells | change) for change in changes]
    return json.dumps({"id": case.project_id, "cells": cells, "changes": changes, "rows": rows}, allow_nan=False)


def verify_engine(cases, timeout):
    """Cross-check validated public and repaired cells under all four scenarios."""
    lines = []
    for case in cases:
        lines.append(_parity_payload(case, case.cells))
        if case.repair:
            lines.append(_parity_payload(case, case.cells | case.repair))
            lines.append(_parity_payload(case, case.cells | {k: alternate(v) for k, v in case.repair.items()}))
    with TemporaryDirectory() as folder:
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve().with_name("check_engine.py"))],
            input="\n".join(lines),
            text=True,
            capture_output=True,
            cwd=folder,
            env={"HOME": folder, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            timeout=timeout,
        )
    if result.returncode or result.stdout.splitlines() != ["ok"] * len(lines):
        raise RuntimeError(f"Engine verification failed. {result.stderr[-1200:]}")
    return len(lines)


def _save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def prepare(root, seed, sizes, timeout):
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Choose an output directory outside the checkout")
    if not sizes or any(n <= 0 or n % 6 or n > 108 for n in sizes.values()):
        raise ValueError("Choose a positive multiple of 6 up to 108 per split")
    root.mkdir(parents=True, exist_ok=False)
    groups = {s: [generate(s, seed, i) for i in range(n)] for s, n in sizes.items()}
    report = audit(groups)
    report.update(
        version=VERSION,
        seed=seed,
        sizes=sizes,
        categories={s: dict(Counter(case.category for case in cases)) for s, cases in groups.items()},
    )
    _save(root / "audit.json", report)
    if report["overlaps"]:
        raise ValueError("Investigate cross-split matches in audit.json")
    totals = Counter()
    for split, cases in groups.items():
        folder = root / split
        folder.mkdir()
        for case in cases:
            results = controls(case)
            expected = {"reference": "pass", "protected": "protected", "unchanged": "pass"}
            if case.repair:
                expected.update(unchanged="wrong", alternate="pass", pasted="wrong", wrong="wrong")
            else:
                expected["needless"] = "clean_edit"
            if {k: v.status for k, v in results.items()} != expected:
                raise ValueError(f"Control failed on {case.project_id}")
            totals.update((k, v.status) for k, v in results.items())
            _save(
                folder / f"{case.project_id}.json",
                {"project": asdict(case), "grades": {name: asdict(result) for name, result in results.items()}},
            )
        sample = next(case for case in cases if case.category == "monthly")
        _xlsx(sample.cells, folder / f"{sample.project_id}.xlsx")
        _xlsx(sample.cells | sample.repair, folder / f"{sample.project_id}-repaired.xlsx")
    examples = [case for cases in groups.values() for case in cases]
    count = verify_engine(examples, timeout)
    provenance = []
    if "train" in groups:
        with (root / "actions.jsonl").open("w") as stream:
            for case in groups["train"][:32]:
                row = decision(case)
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                provenance.append({"id": case.project_id, "action_sha256": digest(row), "target": row["target"]["op"]})
    _save(
        root / "verified.json",
        {
            "actions": provenance,
            "audit_sha256": digest(report),
            "engine_workbooks": count,
            "controls": {f"{k}/{v}": n for (k, v), n in totals.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    for split, count in (("train", 48), ("dev", 24), ("timing", 12), ("final", 0)):
        parser.add_argument(f"--{split}", type=int, default=count)
    args = parser.parse_args()
    prepare(
        args.output,
        args.seed,
        {s: getattr(args, s) for s in ("train", "dev", "timing", "final") if getattr(args, s)},
        args.timeout,
    )
