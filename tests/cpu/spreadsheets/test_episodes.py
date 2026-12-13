"""Server replies keep their stop token, and pass summaries count what ran."""

import pytest

pytest.importorskip("tml_renderers")

from spreadsheets import episodes  # noqa: E402
from spreadsheets.episodes import STOP, audit_final, reply_tokens, summarize  # noqa: E402
from spreadsheets.generate import generate  # noqa: E402

FINAL_SEED = str(episodes.PROTOCOL["generation_seeds"]["final"])
PILOT_SEED = str(episodes.PROTOCOL["generation_seeds"]["pilot"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--split", "dev", "--generation-seed", FINAL_SEED],
        ["--split", "train", "--generation-seed", FINAL_SEED],
        ["--split", "final"],
        ["--split", "final", "--generation-seed", PILOT_SEED],
        ["--split", "final", "--generation-seed", FINAL_SEED, "--record"],
        ["--split", "final", "--generation-seed", "211", "--record"],
    ],
)
def test_final_family_never_opens_at_the_pilot_seed_or_recorded(argv, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["episodes", "--tokenizer", str(tmp_path), "--out", str(tmp_path / "o"), *argv])
    with pytest.raises(SystemExit, match="final|pilot|recorded"):
        episodes.main()
    assert not (tmp_path / "o").exists()


def test_fresh_final_seed_is_screened_against_every_recorded_slot():
    report = audit_final([generate("final", 211, i) for i in range(6)])
    assert report["overlaps"] == []
    assert {pair for pair in report["max_jaccard"] if pair.endswith("/final")} == {
        f"{split}/final" for split in episodes.RECORDED
    }


def test_final_audit_refuses_a_recorded_workbook():
    with pytest.raises(SystemExit, match="overlap"):
        audit_final([generate("dev", int(PILOT_SEED), episodes.RECORDED["dev"] - 1)])


def test_stop_token_restored_only_on_stop():
    assert reply_tokens({"token_ids": [1, 2], "finish_reason": "stop"}) == ([1, 2, STOP], True)
    assert reply_tokens({"token_ids": [1, STOP], "finish_reason": "stop"}) == ([1, STOP], True)
    assert reply_tokens({"token_ids": [1, 2], "finish_reason": "length"}) == ([1, 2], False)


def test_summary_counts_passes_and_clean_edits():
    rows = [
        {
            "kind": "episode",
            "category": "clean",
            "grade": "pass",
            "end": "finished",
            "seconds": 1.0,
            "grade_seconds": 0.5,
            "generated": 10,
            "clean_write_attempt": False,
        },
        {
            "kind": "episode",
            "category": "clean",
            "grade": "clean_edit",
            "end": "finished",
            "seconds": 3.0,
            "grade_seconds": 0.5,
            "generated": 30,
            "clean_write_attempt": True,
        },
        {
            "kind": "episode",
            "category": "sign",
            "grade": "wrong",
            "end": "rejected:invalid_formula",
            "seconds": 2.0,
            "grade_seconds": 0.5,
            "generated": 20,
            "clean_write_attempt": False,
        },
    ]
    summary = summarize(rows, 4.0)
    assert summary["pass"] == 1
    assert summary["by_category"] == {"clean": "1/2", "sign": "0/1"}
    assert summary["ends"] == {"finished": 2, "rejected": 1}
    assert summary["clean_write_attempts"] == 1
    assert summary["generated_tokens"] == 60
    assert summary["episode_p50"] == 2.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
