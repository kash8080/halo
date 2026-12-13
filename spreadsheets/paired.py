"""Paired comparison of two endpoints' episode and general results, read from their client directories.

Episodes pair by project and inference seed, general prompts by ID. The 95% interval on the pass-rate difference
resamples projects with all their seeds together, so repeated seeds of one workbook never count as independent.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

DRAWS = 10_000


def _key(row):
    return row["project"], row["seed"]


def project_interval(pairs, draws=DRAWS, seed=0):
    """Percentile bootstrap over projects of the difference in pass rate, in points. pairs: project -> [(base, new)]."""
    projects = sorted(pairs)
    rng = Random(seed)
    diffs = []
    for _ in range(draws):
        sample = [pairs[rng.choice(projects)] for _ in projects]
        count = sum(len(attempts) for attempts in sample)
        diffs.append(100 * sum(new - base for attempts in sample for base, new in attempts) / count)
    diffs.sort()
    return diffs[int(0.025 * draws)], diffs[min(draws - 1, int(0.975 * draws))]


def compare_episodes(base, new):
    base_by, new_by = {_key(r): r for r in base}, {_key(r): r for r in new}
    if base_by.keys() != new_by.keys() or len(base_by) != len(base) or len(new_by) != len(new):
        raise ValueError("Episodes must pair one to one by project and seed")
    pairs, per_seed = defaultdict(list), defaultdict(Counter)
    outcomes = Counter()
    for key in sorted(base_by):
        b, n = base_by[key]["grade"] == "pass", new_by[key]["grade"] == "pass"
        pairs[key[0]].append((int(b), int(n)))
        per_seed[str(key[1])].update(base=b, new=n)
        outcomes["wins" if n > b else "losses" if b > n else "ties"] += 1
    total = len(base_by)
    low, high = project_interval(pairs)
    return {
        "pairs": total,
        "projects": len(pairs),
        "base_pass": sum(r["grade"] == "pass" for r in base),
        "new_pass": sum(r["grade"] == "pass" for r in new),
        "wins": outcomes["wins"],
        "losses": outcomes["losses"],
        "ties": outcomes["ties"],
        "points": 100 * (outcomes["wins"] - outcomes["losses"]) / total,
        "interval_95": [round(low, 1), round(high, 1)],
        "per_seed": {seed: {"base": c["base"], "new": c["new"]} for seed, c in sorted(per_seed.items())},
        "clean_write_attempts": {
            "base": sum(r["clean_write_attempt"] for r in base),
            "new": sum(r["clean_write_attempt"] for r in new),
        },
        "grades": {"base": dict(Counter(r["grade"] for r in base)), "new": dict(Counter(r["grade"] for r in new))},
        "ends": {
            "base": dict(Counter(r["end"].split(":")[0] for r in base)),
            "new": dict(Counter(r["end"].split(":")[0] for r in new)),
        },
    }


def compare_general(base, new):
    """Paired counts by domain and overall, each with a 95% interval that resamples items."""
    base_by, new_by = {r["id"]: r for r in base}, {r["id"]: r for r in new}
    if base_by.keys() != new_by.keys() or len(base_by) != len(base) or len(new_by) != len(new):
        raise ValueError("General prompts must pair one to one by ID")
    domains, pairs = defaultdict(Counter), defaultdict(dict)
    for key in sorted(base_by):
        b, n = base_by[key]["correct"], new_by[key]["correct"]
        domain = base_by[key]["domain"]
        domains[domain].update(base=b, new=n, wins=n > b, losses=b > n, n=1)
        pairs[domain][key] = [(int(b), int(n))]
    domains["overall"] = sum(domains.values(), Counter())
    pairs["overall"] = {key: pair for items in list(pairs.values()) for key, pair in items.items()}
    fields = ("base", "new", "wins", "losses", "n")
    report = {
        d: {f: c[f] for f in fields} | {"interval_95": [round(x, 1) for x in project_interval(pairs[d])]}
        for d, c in sorted(domains.items())
    }
    return {
        "overall": report.pop("overall"),
        "by_domain": report,
        "truncated": {"base": sum(not r["stopped"] for r in base), "new": sum(not r["stopped"] for r in new)},
        "problems": {"base": sum(bool(r["problem"]) for r in base), "new": sum(bool(r["problem"]) for r in new)},
    }


def results(folders, kind, split, first):
    """Rows of one kind from every client folder; episodes only from the client that ran the named slot."""
    rows = []
    for client in sorted(c for folder in folders for c in folder.glob("client-*")):
        run = json.loads((client / "run.json").read_text())
        # Sealed-suite clients run no split.
        if kind == "episode" and (
            run.get("split") != split or run["projects"][:1] != [f"{split}-{run['generation_seed']}-{first}"]
        ):
            continue
        rows += [r for r in map(json.loads, (client / "results.jsonl").read_text().splitlines()) if r["kind"] == kind]
    return rows


def general_results(folders):
    """General rows from the first folder that ran the sealed suite. Each seed's run scores the same greedy items."""
    for folder in folders:
        rows = results([folder], "general", "", 0)
        if rows:
            return rows
    return []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs="+", required=True, help="endpoint directories holding client-*")
    parser.add_argument("--new", type=Path, nargs="+", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--first", type=int, default=12, help="first project index of the compared slot")
    args = parser.parse_args()
    report = {
        "episodes": compare_episodes(
            results(args.base, "episode", args.split, args.first),
            results(args.new, "episode", args.split, args.first),
        ),
        "general": compare_general(general_results(args.base), general_results(args.new)),
        "errors": {"base": len(results(args.base, "error", "", 0)), "new": len(results(args.new, "error", "", 0))},
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
