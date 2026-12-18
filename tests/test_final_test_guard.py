"""Tests for the guard that keeps the final test file (the Waymo `validation` shard) closed.

Rule 3 of the project: the validation file is read once, in the final test, and never before.
Every test here works on empty files named like the real ones, in a temporary folder, and
replaces TensorFlow with a fake whose TFRecordDataset only records the paths it is given:
no test can open a real file, and "never opened" is checked at the call that would open it.
"""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

TRAINING = "training_20s.tfrecord-00000-of-01000"
TESTING = "testing.tfrecord-00000-of-00150"
VALIDATION = "validation.tfrecord-00000-of-00150"


class StopScript(Exception):
    """Raised after the reader has gone through its files, so that no script writes anything."""


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    folder = tmp_path / "waymo"
    folder.mkdir()
    for name in (TRAINING, TESTING, VALIDATION):
        (folder / name).touch()
    monkeypatch.setenv("WAYMO_DATA_DIR", str(folder))
    return folder


@pytest.fixture
def opened(monkeypatch):
    """Names of the files given to TFRecordDataset, in order."""
    names = []
    fake = types.ModuleType("tensorflow")
    fake.data = types.SimpleNamespace(TFRecordDataset=lambda path: names.append(Path(path).name) or [])
    monkeypatch.setitem(sys.modules, "tensorflow", fake)
    return names


def stop_after_reading(monkeypatch, module):
    """The script's reader is the real one; once it has gone through its files, the script stops."""
    from src.data import tfrecord_reader

    def read_then_stop(*args, **kwargs):
        yield from tfrecord_reader.iter_scenarios(*args, **kwargs)
        raise StopScript

    monkeypatch.setattr(module, "iter_scenarios", read_then_stop)


def run_main(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", [module.__file__, *argv])
    module.main()


# --- The selection helper ----------------------------------------------------------------

def test_selecting_the_validation_file_outside_final_test_mode_is_refused(data_dir):
    from src.data.tfrecord_reader import FinalTestShardError, select_shards

    with pytest.raises(FinalTestShardError, match="--final-test") as error:
        select_shards(["validation*"])
    assert VALIDATION in str(error.value)


def test_selecting_the_validation_file_in_final_test_mode_is_accepted(data_dir):
    from src.data.tfrecord_reader import select_shards

    assert [path.name for path in select_shards(["validation*"], final_test=True)] == [VALIDATION]


def test_a_pattern_that_matches_everything_is_refused_because_of_the_validation_file(data_dir):
    from src.data.tfrecord_reader import FinalTestShardError, select_shards

    with pytest.raises(FinalTestShardError, match="--final-test") as error:
        select_shards(["*"])
    assert VALIDATION in str(error.value)


def test_final_test_mode_refuses_development_files(data_dir):
    # Otherwise "*" --final-test would mix training scenes into the final test set.
    from src.data.tfrecord_reader import FinalTestShardError, select_shards

    with pytest.raises(FinalTestShardError) as error:
        select_shards(["*"], final_test=True)
    assert TRAINING in str(error.value)


def test_training_patterns_select_only_training_files(data_dir):
    from src.data.tfrecord_reader import select_shards

    assert [path.name for path in select_shards(["training*"])] == [TRAINING]


def test_the_validation_file_is_recognised_whatever_the_case_or_prefix():
    from src.data.tfrecord_reader import is_final_test_shard

    assert is_final_test_shard(VALIDATION)
    assert is_final_test_shard("Waymo_VALIDATION.tfrecord-00000-of-00150.bin")
    assert not is_final_test_shard(TRAINING)
    assert not is_final_test_shard(TESTING)


# --- The reader: the one place where a file is opened ------------------------------------

def test_the_reader_refuses_the_validation_file_before_opening_anything(data_dir, opened):
    from src.data.tfrecord_reader import FinalTestShardError, iter_scenarios

    with pytest.raises(FinalTestShardError, match="--final-test"):
        list(iter_scenarios([data_dir / TRAINING, data_dir / VALIDATION]))
    assert opened == []


def test_the_reader_opens_the_validation_file_in_final_test_mode(data_dir, opened):
    from src.data.tfrecord_reader import iter_scenarios

    assert list(iter_scenarios([data_dir / VALIDATION], final_test=True)) == []
    assert opened == [VALIDATION]


def test_the_reader_refuses_a_folder_with_the_validation_file_when_given_no_files(data_dir, opened):
    from src.data.tfrecord_reader import FinalTestShardError, iter_scenarios

    with pytest.raises(FinalTestShardError):
        list(iter_scenarios())
    assert opened == []


# --- extract_planning_scenes.py ----------------------------------------------------------

@pytest.fixture
def extract(monkeypatch, data_dir, tmp_path):
    import scripts.extract_planning_scenes as module

    monkeypatch.setattr(module, "ROOT", tmp_path / "repo")  # the final-test marker is looked up under ROOT

    def run(*argv):
        # The final test only writes under the final-test file names (any folder): see test_final_test_outputs.py.
        scenes, samples = module.FINAL_TEST_OUTPUTS if "--final-test" in argv else ("scenes.pkl", "samples.csv")
        return run_main(monkeypatch, module, *argv, "--out-scenes", str(tmp_path / scenes), "--out-samples", str(tmp_path / samples))

    return run


def test_extract_refuses_validation_without_final_test(extract, opened, capsys):
    with pytest.raises(SystemExit):
        extract("--files", "validation*")
    assert opened == []
    message = capsys.readouterr().err
    assert VALIDATION in message and "is the final test set" in message


def test_extract_reads_validation_with_final_test(extract, opened):
    # The fake file has no scenes, so the script stops with "no samples" after reading it.
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test")
    assert opened == [VALIDATION]


def test_extract_refuses_a_pattern_that_matches_everything(extract, opened, capsys):
    with pytest.raises(SystemExit):
        extract("--files", "*")
    assert opened == []
    message = capsys.readouterr().err
    assert VALIDATION in message and "is the final test set" in message


def test_extract_refuses_development_files_in_final_test_mode(extract, opened, capsys):
    with pytest.raises(SystemExit):
        extract("--files", "*", "--final-test")
    assert opened == []
    assert TRAINING in capsys.readouterr().err


def test_extract_still_reads_training_files(extract, opened):
    with pytest.raises(SystemExit):
        extract("--files", "training*")
    assert opened == [TRAINING]


# --- Scripts that pick their files themselves: training only ------------------------------

def test_preprocess_at_scale_reads_only_training(monkeypatch, data_dir, opened):
    import scripts.preprocess_at_scale as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module)
    assert opened == [TRAINING]


def test_preprocess_pedestrians_reads_only_training(monkeypatch, data_dir, opened, tmp_path):
    import scripts.preprocess_pedestrians as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module, "--out", str(tmp_path / "pedestrians.csv"))
    assert opened == [TRAINING]


def test_preprocess_stop_signs_reads_only_training(monkeypatch, data_dir, opened, tmp_path):
    import scripts.preprocess_stop_signs as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module, "--out", str(tmp_path / "stop_signs.csv"))
    assert opened == [TRAINING]


def test_export_web_scenarios_reads_only_training(monkeypatch, data_dir, opened, tmp_path):
    import scripts.export_web_scenarios as module

    monkeypatch.setattr(module.pd, "read_csv", lambda *args, **kwargs: pd.DataFrame({"scenario_id": []}))
    monkeypatch.setattr(module, "train_benchmark_models", lambda df: types.SimpleNamespace(
        ml=None, quantile=None, train_ids=set(), df_test=None))
    monkeypatch.setattr(module, "make_planners", lambda: None)
    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module, "--out", str(tmp_path / "web"))
    assert opened == [TRAINING]


def test_add_signal_features_reads_only_training(monkeypatch, data_dir, opened):
    import scripts.add_signal_features as module

    monkeypatch.setattr(module.pd, "read_csv", lambda *args, **kwargs: pd.DataFrame(
        {"scenario_id": ["a"], "track_id": [1], "current_time_step": [10]}))
    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module, "--dry-run")
    assert opened == [TRAINING]


def test_explore_dataset_reads_only_training(monkeypatch, data_dir, opened):
    import scripts.explore_dataset as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module)
    assert opened == [TRAINING]


def test_export_csv_reads_only_training(monkeypatch, data_dir, opened, tmp_path):
    import scripts.export_csv as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module, "--output-dir", str(tmp_path / "out"))
    assert opened == [TRAINING]


# --- refresh_5s_targets.py: never a final-test operation ----------------------------------

@pytest.mark.parametrize("pattern", ["validation*", "*"])
def test_refresh_5s_targets_refuses_the_validation_file(monkeypatch, data_dir, opened, tmp_path, capsys, pattern):
    import scripts.refresh_5s_targets as module

    with pytest.raises(SystemExit):
        run_main(monkeypatch, module, "--files", pattern, "--data-dir", str(data_dir),
                 "--input-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"))
    assert opened == []
    assert VALIDATION in capsys.readouterr().err


# --- The validation file inside a folder named "validation" --------------------------------

def test_a_file_in_a_folder_named_validation_is_a_final_test_file():
    from src.data.tfrecord_reader import is_final_test_shard

    assert is_final_test_shard("C:/d/validation/scenario.tfrecord-00000-of-00150")
    assert is_final_test_shard("/data/Validation/scenario.tfrecord-00000-of-00150")
    assert not is_final_test_shard("/data/cross-validation/training_20s.tfrecord-00000-of-01000")
    assert not is_final_test_shard("/data/validation/sub/training_20s.tfrecord-00000-of-01000")


def test_a_folder_named_validation_is_refused_with_a_pattern_that_matches_everything(tmp_path, opened):
    from src.data.tfrecord_reader import FinalTestShardError, iter_scenarios, select_shards

    folder = tmp_path / "validation"
    folder.mkdir()
    (folder / "scenario.tfrecord-00000-of-00150").touch()
    with pytest.raises(FinalTestShardError, match="--final-test"):
        select_shards(["*"], data_dir=folder)
    with pytest.raises(FinalTestShardError):
        list(iter_scenarios([folder / "scenario.tfrecord-00000-of-00150"]))
    assert opened == []


def test_a_folder_whose_name_only_contains_validation_is_not_blocked(tmp_path):
    from src.data.tfrecord_reader import select_shards

    folder = tmp_path / "cross-validation"
    folder.mkdir()
    (folder / TRAINING).touch()
    assert [path.name for path in select_shards(["*"], data_dir=folder)] == [TRAINING]


# --- The test fixture for real scenes: a folder named "validation" is a skip, not an error --

def test_the_real_scenes_fixture_skips_a_data_folder_named_validation(tmp_path, monkeypatch):
    import conftest

    folder = tmp_path / "validation"
    folder.mkdir()
    (folder / TRAINING).touch()
    monkeypatch.setenv("WAYMO_DATA_DIR", str(folder))
    waymo_shards = conftest.waymo_shards._get_wrapped_function()  # the function under @pytest.fixture
    with pytest.raises(pytest.skip.Exception) as skipped:
        waymo_shards(requires_tensorflow=None)  # before: FinalTestShardError, an error for the whole session
    assert "holds the final test set" in str(skipped.value)


# --- The dataset listing leaves out the final test file (not even its name or size) --------

def test_dataset_metadata_leaves_out_the_validation_file(data_dir):
    import json

    from src.data.tfrecord_reader import get_dataset_metadata

    with (data_dir / TRAINING).open("wb") as file:
        file.truncate(1024)
    metadata = get_dataset_metadata()
    assert VALIDATION not in json.dumps(metadata)
    assert [entry["filename"] for entry in metadata["files"]] == [TESTING, TRAINING]
    assert metadata["file_count"] == 2 and metadata["total_bytes"] == 1024


def test_dataset_metadata_of_a_folder_named_validation_lists_nothing(tmp_path):
    from src.data.tfrecord_reader import get_dataset_metadata

    folder = tmp_path / "validation"
    folder.mkdir()
    (folder / "scenario.tfrecord-00000-of-00150").touch()
    metadata = get_dataset_metadata(folder)
    assert metadata["files"] == [] and metadata["file_count"] == 0 and metadata["total_bytes"] == 0


def test_explore_dataset_does_not_print_the_validation_file(monkeypatch, data_dir, opened, capsys):
    import scripts.explore_dataset as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(StopScript):
        run_main(monkeypatch, module)
    out = capsys.readouterr().out
    assert TRAINING in out and VALIDATION not in out


# --- A folder without training files: stop before reading or writing anything ------------

@pytest.fixture
def no_training_dir(tmp_path, monkeypatch):
    folder = tmp_path / "waymo"
    folder.mkdir()
    for name in (TESTING, VALIDATION):
        (folder / name).touch()
    monkeypatch.setenv("WAYMO_DATA_DIR", str(folder))
    return folder


def test_selecting_no_file_is_an_error(no_training_dir):
    from src.data.tfrecord_reader import select_shards

    with pytest.raises(FileNotFoundError, match="training"):
        select_shards(["training*"])


def test_preprocess_pedestrians_stops_without_training_files(monkeypatch, no_training_dir, opened, tmp_path):
    import scripts.preprocess_pedestrians as module

    out = tmp_path / "pedestrians.csv"
    stop_after_reading(monkeypatch, module)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, module, "--out", str(out))
    assert stop.value.code not in (0, None)
    assert "training" in str(stop.value.code)  # sys.exit(message): printed to stderr when Python exits
    assert opened == [] and not out.exists()


def test_preprocess_stop_signs_stops_without_training_files(monkeypatch, no_training_dir, opened, tmp_path):
    import scripts.preprocess_stop_signs as module

    out = tmp_path / "stop_signs.csv"
    stop_after_reading(monkeypatch, module)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, module, "--out", str(out))
    assert stop.value.code not in (0, None)
    assert "training" in str(stop.value.code)  # sys.exit(message): printed to stderr when Python exits
    assert opened == [] and not out.exists()


def test_preprocess_at_scale_stops_without_training_files(monkeypatch, no_training_dir, opened):
    import scripts.preprocess_at_scale as module

    stop_after_reading(monkeypatch, module)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, module)
    assert stop.value.code not in (0, None)
    assert "training" in str(stop.value.code)  # sys.exit(message): printed to stderr when Python exits
    assert opened == []


@pytest.mark.parametrize("name", ["export_web_scenarios", "add_signal_features", "explore_dataset", "export_csv"])
def test_other_scripts_stop_without_training_files(monkeypatch, no_training_dir, opened, tmp_path, name):
    import importlib

    module = importlib.import_module(f"scripts.{name}")
    argv = {"export_web_scenarios": ["--out", str(tmp_path / "web")], "add_signal_features": ["--dry-run"],
            "explore_dataset": [], "export_csv": ["--output-dir", str(tmp_path / "out")]}[name]
    monkeypatch.setattr(module.pd if hasattr(module, "pd") else pd, "read_csv", lambda *args, **kwargs: pd.DataFrame(
        {"scenario_id": ["a"], "track_id": [1], "current_time_step": [10]}))
    if name == "export_web_scenarios":
        monkeypatch.setattr(module, "train_benchmark_models", lambda df: types.SimpleNamespace(
            ml=None, quantile=None, train_ids=set(), df_test=None))
        monkeypatch.setattr(module, "make_planners", lambda: None)
    stop_after_reading(monkeypatch, module)
    with pytest.raises((FileNotFoundError, SystemExit)) as stop:
        run_main(monkeypatch, module, *argv)
    assert "training" in str(stop.value)
    assert opened == []
    assert not (tmp_path / "web" / "index.csv").exists()
