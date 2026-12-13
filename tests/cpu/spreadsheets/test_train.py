"""The training command rebuilds the recorded run config and refuses rows that differ from the released ones."""

from pathlib import Path

import pytest
import yaml

from spreadsheets import train

RECIPE = Path(train.__file__).with_name("configs") / "mini-repair-lora.yaml"


def test_schedule_gives_the_recorded_354_updates_in_three_saves():
    assert train.schedule(1409, 8) == {"max_steps": 354, "save_steps": 118, "eval_steps": 118}


def test_schedule_matches_the_modal_runs():
    jobs = pytest.importorskip("spreadsheets.modal_jobs")
    for rows in (276, 1409, 1500):
        assert train.schedule(rows, 8) == jobs._schedule(rows, 8)


def test_config_is_the_recipe_with_the_derived_schedule_and_dataset(tmp_path):
    recipe = yaml.safe_load(RECIPE.read_text())
    config = train.build_config(RECIPE, rows=1409, dataset=tmp_path / "dataset")
    assert config == recipe | {
        "max_steps": 354,
        "save_steps": 118,
        "eval_steps": 118,
        "dataset": str(tmp_path / "dataset"),
    }
    assert (config["seed"], config["lora_r"], config["learning_rate"]) == (211, 16, 1e-4)


def test_rows_must_match_the_released_hashes(tmp_path):
    for name in train.ROWS_SHA256:
        (tmp_path / name).write_text("{}\n")
    with pytest.raises(SystemExit, match="train.jsonl"):
        train.verify_rows(tmp_path)


def test_release_files_restored_after_the_merge(tmp_path):
    release, merged = tmp_path / "release", tmp_path / "merged"
    (release / "tiktoken").mkdir(parents=True)
    merged.mkdir()
    for name, text in {
        "model-00001-of-00001.safetensors": "release weights",
        "mtp.safetensors": "head",
        "tokenizer.json": "tok",
        "config.json": "release config",
        "tiktoken/vocab": "v",
    }.items():
        (release / name).write_text(text)
    (merged / "model-00001-of-00001.safetensors").write_text("merged weights")
    (merged / "config.json").write_text("rewritten config")
    restored = train.restore_release_files(release, merged)
    assert restored == {
        "config.json": "differed",
        "mtp.safetensors": "missing",
        "tokenizer.json": "missing",
        "tiktoken/vocab": "missing",
    }
    assert (merged / "model-00001-of-00001.safetensors").read_text() == "merged weights"
    assert (merged / "config.json").read_text() == "release config"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
