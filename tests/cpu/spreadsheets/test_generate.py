"""Reproducibility and partition controls for synthetic projects."""

import pytest

from spreadsheets.generate import generate


def test_replay_and_balance(subtests):
    for split in ("train", "timing", "dev"):
        with subtests.test(split=split):
            cases = [generate(split, 103, i) for i in range(12)]
            assert cases == [generate(split, 103, i) for i in range(12)]
            assert len({case.project_id for case in cases}) == len(cases)
            for category in ("monthly", "sign", "range", "anchor", "cross_sheet", "clean"):
                assert sum(case.category == category for case in cases) == 2
            for i, case in enumerate(cases):
                assert case.cells != generate(split, 104, i).cells
                assert len(case.expected) == 4
                assert len(case.scenarios) == 3
                assert set(case.editable) <= case.expected[0].keys()
                assert bool(case.repair) == (case.category != "clean")
                for cell, formula in case.repair.items():
                    assert cell in case.editable
                    assert case.cells[cell] != formula
                    assert case.expected[0][cell] != case.expected[1][cell]


def test_split_boundaries():
    seen = set()
    for split in ("train", "timing", "dev"):
        families = {generate(split, 103, i).family for i in range(12)}
        assert len(families) == 12
        assert families.isdisjoint(seen)
        seen.update(families)
    with pytest.raises(ValueError, match="nonnegative"):
        generate("train", 103, -1)
    with pytest.raises(ValueError, match="train"):
        generate("unknown", 103, 0)


def test_layout_variation():
    cases = [generate("train", 29, i) for i in range(96)]
    assert len({case.instruction for case in cases}) >= 2
    structures = {
        tuple(sorted((key, value) for key, value in (case.cells | case.repair).items() if isinstance(value, str)))
        for case in cases
    }
    assert len(structures) == len(cases)


def test_defects_have_legitimate_counterparts():
    cases = [generate("train", 29, i) for i in range(432)]
    clean = {value for case in cases if not case.repair for value in case.cells.values()}
    assert any("+Plan!B" in str(value) for value in clean)
    assert any("Prior!B" in str(value) for value in clean)
    for category in ("monthly", "anchor", "cross_sheet", "sign", "range"):
        broken = {case.cells[cell] for case in cases if case.category == category for cell in case.repair}
        assert broken & clean, category


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
