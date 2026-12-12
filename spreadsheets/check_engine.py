"""Read validated synthetic workbooks from stdin and recalculate with formulas in isolation."""

import json
import math
import sys

import formulas


def check(payload):
    model = formulas.ExcelModel().from_dict({k.upper(): v for k, v in payload["cells"].items()})
    for change, expected in zip(payload["changes"], payload["rows"], strict=True):
        solution = model.calculate({k.upper(): v for k, v in change.items()})
        for key, value in expected.items():
            actual = float(solution[key.upper()].value.item())
            if not math.isclose(value, actual, rel_tol=1e-10, abs_tol=1e-7):
                raise ValueError(f"Engine disagreement for {payload['id']} at {key}")


if __name__ == "__main__":
    for line in sys.stdin:
        check(json.loads(line))
        sys.stdout.write("ok\n")
