"""Paired comparison matches episodes by project and seed and resamples projects with their seeds together."""

import pytest

from spreadsheets.paired import compare_episodes, compare_general, project_interval


def _episode(project, seed, grade, clean_write=False, category="monthly", end="finished"):
    return {
        "kind": "episode",
        "project": project,
        "seed": seed,
        "grade": grade,
        "category": category,
        "end": end,
        "clean_write_attempt": clean_write,
    }


def test_episodes_pair_by_project_and_seed():
    base = [
        _episode("dev-103-12", 307, "pass"),
        _episode("dev-103-12", 311, "wrong"),
        _episode("dev-103-13", 307, "clean_edit", clean_write=True, category="clean"),
        _episode("dev-103-13", 311, "wrong", end="truncated"),
    ]
    new = [
        _episode("dev-103-13", 311, "pass"),
        _episode("dev-103-12", 307, "wrong", end="malformed_call:JSONDecodeError"),
        _episode("dev-103-12", 311, "pass"),
        _episode("dev-103-13", 307, "pass", category="clean"),
    ]
    report = compare_episodes(base, new)
    assert report["pairs"] == 4
    assert report["base_pass"] == 1 and report["new_pass"] == 3
    assert report["wins"] == 3 and report["losses"] == 1 and report["ties"] == 0
    assert report["points"] == pytest.approx(50.0)
    assert report["per_seed"] == {"307": {"base": 1, "new": 1}, "311": {"base": 0, "new": 2}}
    assert report["clean_write_attempts"] == {"base": 1, "new": 0}
    assert report["ends"]["base"] == {"finished": 3, "truncated": 1}
    assert report["ends"]["new"] == {"finished": 3, "malformed_call": 1}


def test_episodes_refuse_unmatched_pairs():
    with pytest.raises(ValueError, match="pair"):
        compare_episodes([_episode("dev-103-12", 307, "pass")], [_episode("dev-103-12", 311, "pass")])


def test_interval_resamples_projects_not_attempts():
    # Every project gains exactly one of two seeds: the difference is 50 points in every resample.
    pairs = {f"p{i}": [(0, 1), (1, 1)] for i in range(10)}
    low, high = project_interval(pairs, draws=200, seed=0)
    assert low == pytest.approx(50.0) and high == pytest.approx(50.0)


def test_general_pairs_by_id_and_counts_domains():
    base = [
        {"kind": "general", "id": "a", "domain": "math", "correct": True, "stopped": True, "problem": None},
        {"kind": "general", "id": "b", "domain": "math", "correct": False, "stopped": False, "problem": None},
        {"kind": "general", "id": "c", "domain": "tools", "correct": True, "stopped": True, "problem": None},
    ]
    new = [
        {"kind": "general", "id": "c", "domain": "tools", "correct": False, "stopped": True, "problem": "parse:X"},
        {"kind": "general", "id": "a", "domain": "math", "correct": True, "stopped": True, "problem": None},
        {"kind": "general", "id": "b", "domain": "math", "correct": True, "stopped": True, "problem": None},
    ]
    report = compare_general(base, new)
    intervals = {d: c.pop("interval_95") for d, c in report["by_domain"].items()}
    assert report["by_domain"] == {
        "math": {"base": 1, "new": 2, "wins": 1, "losses": 0, "n": 2},
        "tools": {"base": 1, "new": 0, "wins": 0, "losses": 1, "n": 1},
    }
    assert intervals["tools"] == [-100.0, -100.0]
    assert report["overall"]["base"] == 2 and report["overall"]["new"] == 2 and report["overall"]["n"] == 3
    assert report["truncated"] == {"base": 1, "new": 0}
    assert report["problems"] == {"base": 0, "new": 1}


def test_general_refuses_missing_items():
    row = {"kind": "general", "id": "a", "domain": "math", "correct": True, "stopped": True, "problem": None}
    with pytest.raises(ValueError, match="pair"):
        compare_general([row], [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
