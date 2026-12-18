"""Tests for where extract_planning_scenes.py writes the final test, and that it writes it once.

Rule 3 of the project: the validation file is the final test and runs a single time. Two ways
of wasting it are checked here: writing the validation scenes over the development files
(evaluate_closed_loop.py reads those by default and would cross-validate on the test set), and
running the extraction a second time (caught by the outputs, and by a fixed marker file that does
not depend on the output names), including a partial run with --max-scenarios.

As in test_final_test_guard.py, the TFRecords are empty files in a temporary folder and
TensorFlow is a fake that only records the files it is asked to open. The script's ROOT is
moved to a temporary folder, so its default outputs never land in the repository. After the
real reader has gone through its (empty) files, one fake scene is produced and the parsing,
extraction and cleaning steps are replaced by stand-ins, so that the script reaches the point
where it writes its two outputs.
"""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

TRAINING = "training_20s.tfrecord-00000-of-01000"
VALIDATION = "validation.tfrecord-00000-of-00150"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    folder = tmp_path / "waymo"
    folder.mkdir()
    for name in (TRAINING, VALIDATION):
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


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The script's ROOT, moved to a temporary folder: default outputs go to <root>/data/processed."""
    import scripts.extract_planning_scenes as module

    folder = tmp_path / "repo"
    monkeypatch.setattr(module, "ROOT", folder)
    return folder


@pytest.fixture
def extract(monkeypatch, data_dir, opened, root):
    import scripts.extract_planning_scenes as module
    from src.data import tfrecord_reader

    def read_then_one_scene(*args, **kwargs):
        yield from tfrecord_reader.iter_scenarios(*args, **kwargs)  # the real reader, on the fake files
        yield object()

    class FakeExtractor:
        def __init__(self, **kwargs):
            pass

        def extract_from_scenario(self, scenario):
            return [{"track_id": 1}]

        def samples_to_dataframe(self, samples):
            return pd.DataFrame(samples)

    def write_scenes(scenes, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{len(scenes)} scenes")

    monkeypatch.setattr(module, "iter_scenarios", read_then_one_scene)
    monkeypatch.setattr(module, "SceneLog", types.SimpleNamespace(from_proto=lambda scenario: types.SimpleNamespace(
        scenario_id="fake", dt=0.1, steps=lambda seconds: round(seconds / 0.1))))
    monkeypatch.setattr(module, "SequenceExtractor", FakeExtractor)
    monkeypatch.setattr(module, "PandasFeaturePipeline", types.SimpleNamespace(
        clean_and_filter_outliers=lambda table: table,
        add_vectorized_kinematic_features=lambda table: table,
        assign_maneuver_labels=lambda table: table))
    monkeypatch.setattr(module, "save_scene_logs", write_scenes)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", [module.__file__, *argv])
        module.main()

    return run


def written(folder):
    return sorted(path.name for path in folder.rglob("*") if path.is_file())


# A. The final test goes to the final-test files by default ---------------------------------

def test_final_test_writes_to_the_final_test_files_by_default(extract, opened, root):
    extract("--files", "validation*", "--final-test")
    assert opened == [VALIDATION]
    assert written(root) == ["final_test_done.json", "test_samples.csv", "test_scenes.pkl"]
    assert (root / "data" / "processed" / "test_scenes.pkl").read_text() == "1 scenes"


# B. The final test is refused over the development files -----------------------------------

@pytest.mark.parametrize("option, name", [("--out-scenes", "planning_scenes.pkl"),
                                          ("--out-samples", "planning_samples.csv")])
def test_final_test_refuses_the_development_outputs(extract, opened, root, tmp_path, capsys, option, name):
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test", option, str(tmp_path / "out" / name))
    assert opened == []
    assert not (tmp_path / "out").exists()
    assert written(root) == []
    assert name in capsys.readouterr().err


# C. A development run is refused over the final-test files ---------------------------------

@pytest.mark.parametrize("option, name", [("--out-scenes", "test_scenes.pkl"),
                                          ("--out-samples", "test_samples.csv")])
def test_development_run_refuses_the_final_test_outputs(extract, opened, root, tmp_path, capsys, option, name):
    with pytest.raises(SystemExit):
        extract("--files", "training*", option, str(tmp_path / "out" / name))
    assert opened == []
    assert not (tmp_path / "out").exists()
    assert written(root) == []
    message = capsys.readouterr().err
    assert name in message and "só se grava com --final-test" in message


# D. The final test runs once: it is refused when its outputs already exist -----------------

@pytest.mark.parametrize("name", ["test_scenes.pkl", "test_samples.csv"])
def test_final_test_refuses_to_run_again(extract, opened, root, capsys, name):
    existing = root / "data" / "processed" / name
    existing.parent.mkdir(parents=True)
    existing.write_text("first final test")
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test")
    assert opened == []
    assert written(root) == [name]
    assert existing.read_text() == "first final test"
    assert name in capsys.readouterr().err


# F. The final test reads the whole file: no --max-scenarios ---------------------------------
# A partial extraction would either block the full one (its outputs exist) or be a second read.

@pytest.mark.parametrize("limit", ["50", "0"])
def test_final_test_refuses_max_scenarios(extract, opened, root, capsys, limit):
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test", "--max-scenarios", limit)
    assert opened == []
    assert written(root) == []
    assert "--max-scenarios não é aceite com --final-test" in capsys.readouterr().err


# G. A fixed marker: the validation file is read once, whatever the output names -------------

MARKER = Path("data") / "processed" / "final_test_done.json"


def test_a_successful_final_test_leaves_a_marker(extract, root, tmp_path):
    import json

    # The final-test names in another folder: the folder is free, the names are not (H below).
    scenes, samples = tmp_path / "out" / "test_scenes.pkl", tmp_path / "out" / "test_samples.csv"
    extract("--files", "validation*", "--final-test", "--out-scenes", str(scenes), "--out-samples", str(samples))
    assert scenes.read_text() == "1 scenes" and samples.exists()
    record = json.loads((root / MARKER).read_text(encoding="utf-8"))
    assert record["shards"] == [VALIDATION]
    assert record["outputs"] == [str(scenes), str(samples)]
    assert record["date"]


def test_the_final_test_is_refused_when_the_marker_exists_whatever_the_output_folder(extract, opened, root, tmp_path,
                                                                                    capsys):
    marker = root / MARKER
    marker.parent.mkdir(parents=True)
    marker.write_text('{"date": "2026-12-01T10:00:00", "shards": ["x"], "outputs": []}', encoding="utf-8")
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test", "--out-scenes", str(tmp_path / "out" / "test_scenes.pkl"),
                "--out-samples", str(tmp_path / "out" / "test_samples.csv"))
    assert opened == []
    assert not (tmp_path / "out").exists()
    assert written(root) == ["final_test_done.json"]
    assert "2026-12-01T10:00:00" in capsys.readouterr().err


def test_an_unreadable_marker_still_refuses_the_final_test(extract, opened, root, capsys):
    marker = root / MARKER
    marker.parent.mkdir(parents=True)
    marker.write_text("not json", encoding="utf-8")
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test")
    assert opened == []
    assert written(root) == ["final_test_done.json"]
    assert "final_test_done.json" in capsys.readouterr().err


def test_a_failed_final_test_leaves_no_marker(extract, opened, root, monkeypatch):
    import scripts.extract_planning_scenes as module

    monkeypatch.setattr(module.PandasFeaturePipeline, "clean_and_filter_outliers", lambda table: table.iloc[0:0])
    with pytest.raises(SystemExit):
        extract("--files", "validation*", "--final-test")
    assert opened == [VALIDATION]
    assert not (root / MARKER).exists()


# H. The final test writes only to files named as the final-test files ------------------------
# evaluate_closed_loop.py recognises the final-test files by name. Under another name, the
# validation scenes could be given to it as development data (--scenes other.pkl) and be
# cross-validated. Any folder is accepted (see the marker test above); any other name is not.

@pytest.mark.parametrize("option, name", [("--out-scenes", "other.pkl"),
                                          ("--out-samples", "other.csv"),
                                          ("--out-scenes", "test_samples.csv"),   # each option has its own name
                                          ("--out-samples", "test_scenes.pkl")])
def test_final_test_refuses_any_other_output_name(extract, opened, root, tmp_path, capsys, option, name):
    with pytest.raises(SystemExit) as exit_:
        extract("--files", "validation*", "--final-test", option, str(tmp_path / "out" / name))
    assert exit_.value.code == 2
    assert opened == []
    assert not (tmp_path / "out").exists()
    assert written(root) == []
    expected = "test_scenes.pkl" if option == "--out-scenes" else "test_samples.csv"
    message = capsys.readouterr().err
    assert name in message and expected in message


def test_final_test_accepts_its_names_in_any_case(extract, opened, tmp_path):
    scenes, samples = tmp_path / "out" / "TEST_SCENES.PKL", tmp_path / "out" / "Test_Samples.csv"
    extract("--files", "validation*", "--final-test", "--out-scenes", str(scenes), "--out-samples", str(samples))
    assert opened == [VALIDATION]
    assert scenes.exists() and samples.exists()


# E. Control: a development run works as before --------------------------------------------

def test_development_run_still_writes_the_development_files(extract, opened, root):
    extract("--files", "training*")
    assert opened == [TRAINING]
    assert written(root) == ["planning_samples.csv", "planning_scenes.pkl"]
