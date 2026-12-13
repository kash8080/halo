"""Check which workbooks the Modal entry point sends to each endpoint."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("modal")
from spreadsheets import modal_jobs as jobs  # noqa: E402


def test_collect_records_only_the_training_range_on_the_named_model():
    with patch.object(jobs.serve_and_run, "remote", return_value={}) as serve:
        jobs.main(
            job="collect", run_id="second", label="teacher", model_dir="/merged", first=48, count=200, seeds="431,433"
        )
    model, label, run, clients = serve.call_args.args
    assert (model, label, run) == ("/merged", "teacher", "second")
    assert len(clients) == 2
    for client, seed in zip(clients, ("431", "433"), strict=True):
        assert client[-1] == "--record"
        assert dict(zip(client[1:-1:2], client[2:-1:2], strict=True)) == {
            "--tokenizer": jobs.RELEASE,
            "--split": "train",
            "--first": "48",
            "--count": "200",
            "--seed": seed,
            "--concurrency": "24",
        }


@pytest.mark.parametrize("seeds", ["431,431", "431,307", "421", "317"])
def test_collect_rejects_duplicate_or_reserved_seeds_before_serving(seeds):
    with patch.object(jobs.serve_and_run, "remote", return_value={}) as serve, pytest.raises(SystemExit, match="seed"):
        jobs.main(job="collect", run_id="second", model_dir="/merged", label="teacher", seeds=seeds)
    serve.assert_not_called()


def test_screen_matches_the_incumbent_batches_without_opening_fresh_dev():
    with patch.object(jobs.serve_and_run, "remote", return_value={}) as serve:
        jobs.main(job="screen", run_id="second", label="challenger", model_dir="/merged", seeds="307,311")
    model, label, run, clients = serve.call_args.args
    assert (model, label, run) == ("/merged", "challenger", "second")
    assert sum("--general" in c for c in clients) == 1
    assert all("--record" not in c for c in clients)
    keys = ("--split", "--first", "--count", "--seed", "--concurrency")
    batches = [tuple(c[c.index(k) + 1] for k in keys) for c in clients if "--general" not in c]
    assert batches == [
        *(("dev", "12", "12", s, "12") for s in ("307", "311", "313")),
        *(("dev", "24", "48", s, "24") for s in ("307", "311", "313")),
        *(("timing", "0", "12", s, "12") for s in ("307", "311")),
    ]


def test_final_runs_both_frozen_endpoints_once_per_seed_and_the_sealed_suite_once_each():
    with patch.object(jobs.serve_final, "spawn") as spawn:
        jobs.main(job="final", run_id="s7", seeds="307,311,313")
    calls = [c.args for c in spawn.call_args_list]
    assert [(model, label) for model, label, _, _ in calls] == [
        (jobs.FINAL_ENDPOINTS[name], f"{name}-{seed}") for seed in (307, 311, 313) for name in ("stock", "ckpt-354")
    ]
    keys = ("--split", "--generation-seed", "--first", "--count", "--seed")
    for _, label, run, clients in calls:
        assert run == "s7"
        episode, *rest = clients
        assert "--record" not in episode
        assert tuple(episode[episode.index(k) + 1] for k in keys) == ("final", "107", "0", "96", label[-3:])
        assert [c[0] for c in rest] == (["spreadsheets.sealed"] if label.endswith("307") else [])


@pytest.mark.parametrize(
    "kwargs",
    [{"seeds": "307,307"}, {"seeds": "401"}, {"seeds": "307", "model_dir": "/other"}, {"seeds": "307", "label": "x"}],
)
def test_final_refuses_other_models_and_seeds_before_serving(kwargs):
    with patch.object(jobs.serve_final, "spawn") as spawn, pytest.raises(SystemExit):
        jobs.main(job="final", run_id="s7", **kwargs)
    spawn.assert_not_called()


def test_rehearsal_scores_stock_and_released_or_one_retrained_model_on_a_fresh_seed():
    with patch.object(jobs.rehearse_eval, "spawn") as spawn:
        jobs.main(job="rehearse-eval", run_id="s8", seeds="307", generation=109)
        jobs.main(job="rehearse-eval", run_id="s8", seeds="307", generation=109, model_dir="/retrained")
    calls = [c.args for c in spawn.call_args_list]
    assert calls == [
        ("s8", "stock-109-307", jobs.MODEL, 307, 109),
        ("s8", "released-109-307", jobs.FINAL_ENDPOINTS["ckpt-354"], 307, 109),
        ("s8", "retrained-109-307", "/retrained", 307, 109),
    ]


@pytest.mark.parametrize("generation", [0, 103, 107])
def test_rehearsal_refuses_recorded_generation_seeds(generation):
    with patch.object(jobs.rehearse_eval, "spawn") as spawn, pytest.raises(SystemExit, match="fresh"):
        jobs.main(job="rehearse-eval", run_id="s8", seeds="307", generation=generation)
    spawn.assert_not_called()


def test_module_imports_without_its_sibling_files(tmp_path):
    # Inside a Modal container the module sits alone, so reading a sibling file at import crash-loops every start.
    copy = tmp_path / "modal_jobs.py"
    copy.write_text(Path(jobs.__file__).read_text())
    spec = importlib.util.spec_from_file_location("lonely_modal_jobs", copy)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
