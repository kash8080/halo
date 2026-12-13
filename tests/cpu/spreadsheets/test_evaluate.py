"""The judge entry point serves like the recorded runs, writes outside the checkout and scores the named seeds."""

from pathlib import Path
from unittest.mock import patch

import pytest

from spreadsheets import evaluate

ROOT = Path(evaluate.__file__).resolve().parents[1]


def _flags(argv):
    return {k: v for k, v in zip(argv, argv[1:], strict=False) if k.startswith("--")}


def test_serving_matches_the_recorded_modal_runs():
    jobs = pytest.importorskip("spreadsheets.modal_jobs")
    assert evaluate.serve_args("/m", "label") == jobs._serve_args("/m", "label")


def test_clients_run_every_final_workbook_at_the_given_seeds_then_the_sealed_suite():
    workbooks, sealed = evaluate.clients(Path("/m"), Path("/data"), seed=311, generation_seed=109)
    assert workbooks[0] == "spreadsheets.episodes"
    assert _flags(workbooks) == {
        "--tokenizer": "/m",
        "--split": "final",
        "--generation-seed": "109",
        "--first": "0",
        "--count": str(evaluate.FINAL_PROJECTS),
        "--seed": "311",
        "--concurrency": "24",
    }
    assert sealed[0] == "spreadsheets.sealed"
    assert _flags(sealed) == {"--data": "/data", "--tokenizer": "/m"}


def test_logs_stay_out_of_the_client_folders_paired_reads(tmp_path):
    paths = evaluate.log_paths(tmp_path)
    assert all(not path.name.startswith("client-") for path in paths.values())
    assert {path.parent for path in paths.values()} == {tmp_path / "logs"}


@pytest.mark.parametrize("inside", [ROOT / "out", ROOT / "spreadsheets" / "x"])
def test_refuses_outputs_inside_the_checkout(inside):
    with pytest.raises(ValueError, match="outside"):
        evaluate.require_outside(inside)


def test_hub_models_download_at_a_pinned_revision(tmp_path):
    with patch.object(evaluate, "snapshot_download", return_value=str(tmp_path)) as download:
        assert evaluate.resolve_model(evaluate.PROTOCOL["base"], None) == tmp_path
        evaluate.resolve_model("someone/model", "abc123")
    assert [c.kwargs["revision"] for c in download.call_args_list] == [evaluate.PROTOCOL["revision"], "abc123"]


def test_other_hub_models_need_a_revision():
    with pytest.raises(SystemExit, match="revision"):
        evaluate.resolve_model("someone/model", None)


def test_local_model_directories_are_used_in_place(tmp_path):
    with patch.object(evaluate, "snapshot_download") as download:
        assert evaluate.resolve_model(str(tmp_path), None) == tmp_path
    download.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
