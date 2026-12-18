"""Tests for what scripts/evaluate_closed_loop.py accepts as input, before it loads anything.

Rule 3 of the project: the validation scenes are the final test. extract_planning_scenes.py
writes them to test_scenes.pkl and test_samples.csv; given as development data (--scenes,
--samples) they would be cross-validated, and the final test would be spent. The other way
round, development scenes given as --test-scenes would be a "final test" on scenes the planner
was tuned on. Both are refused by file name, as the extractor does, before any file is read.

Rule 4: the location detection (src/planning/locations.py) decides the folds, so its parameters
are command-line options with the function's own defaults, and the run record keeps them.

main() runs in this process with sys.argv replaced. The scene loader is always a stub: the
default --scenes is the real development file, and no test here may read it.
"""

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import scripts.evaluate_closed_loop as module
from scripts.extract_planning_scenes import DEVELOPMENT_OUTPUTS, FINAL_TEST_OUTPUTS
from src.planning.locations import location_groups

ROOT = Path(__file__).resolve().parents[1]
LOCATION_DEFAULTS = {name: p.default for name, p in inspect.signature(location_groups).parameters.items()
                     if p.default is not inspect.Parameter.empty}


class Loaded(Exception):
    """Raised by the stubs: the script got past its checks and started reading data."""


@pytest.fixture
def loads(monkeypatch):
    """Files given to load_scene_logs, in order. Development scenes load as an empty list; test scenes stop the run."""
    calls = []

    def load(path):
        calls.append(Path(path).name)
        if Path(path).name == FINAL_TEST_OUTPUTS[0]:
            raise Loaded(path)
        return []

    monkeypatch.setattr(module, "load_scene_logs", load)
    return calls


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["evaluate_closed_loop.py", *map(str, argv)])
    module.main()


def refused(monkeypatch, capsys, *argv):
    with pytest.raises(SystemExit) as exit_:
        run_main(monkeypatch, *argv)
    assert exit_.value.code == 2  # argparse error, not a crash on a missing file
    return capsys.readouterr().err


# ----------------------------------------------------------------------------- final-test files as development data
@pytest.mark.parametrize("name", [*FINAL_TEST_OUTPUTS, FINAL_TEST_OUTPUTS[0].upper()])
@pytest.mark.parametrize("option", ["--scenes", "--samples"])
def test_final_test_files_are_refused_as_development_data_before_loading(monkeypatch, capsys, loads, tmp_path, option, name):
    err = refused(monkeypatch, capsys, option, tmp_path / name)
    assert "teste final" in err and name in err
    assert loads == []


@pytest.mark.parametrize("name", FINAL_TEST_OUTPUTS)
@pytest.mark.parametrize("option", ["--scenes", "--samples"])
def test_final_test_files_are_refused_as_development_data_also_in_final_test_mode(monkeypatch, capsys, loads, tmp_path, option, name):
    err = refused(monkeypatch, capsys, "--test-scenes", tmp_path / FINAL_TEST_OUTPUTS[0], option, tmp_path / name)
    assert "teste final" in err and name in err
    assert loads == []


# ----------------------------------------------------------------------------- development files as the final test
@pytest.mark.parametrize("name", [*DEVELOPMENT_OUTPUTS, DEVELOPMENT_OUTPUTS[0].upper()])
def test_development_files_are_refused_as_test_scenes_before_loading(monkeypatch, capsys, loads, tmp_path, name):
    err = refused(monkeypatch, capsys, "--test-scenes", tmp_path / name)
    assert "desenvolvimento" in err and name in err
    assert loads == []


# ----------------------------------------------------------------------------- what still runs
def test_documented_final_test_command_gets_to_loading_the_test_scenes(monkeypatch, loads, tmp_path):
    monkeypatch.chdir(tmp_path)  # the relative paths of the documented command point into tmp_path
    with pytest.raises(Loaded):
        run_main(monkeypatch, "--test-scenes", "data/processed/test_scenes.pkl", "--out", "data/processed/final_test_results.csv")
    assert loads == [DEVELOPMENT_OUTPUTS[0], FINAL_TEST_OUTPUTS[0]]  # default development scenes, then the test scenes


def stop_at_location_detection(monkeypatch, target, loaded, received=None):
    """
    Replaces target.location_groups: before anything is loaded the real function runs (the scripts
    try the --location-* values on a small made-up map first); after loading it records the
    settings and stops the run.
    """
    real = location_groups

    def groups(scenes, **settings):
        if not loaded:
            return real(scenes, **settings)
        if received is not None:
            received.update(settings)
        raise Loaded()

    monkeypatch.setattr(target, "location_groups", groups)


def test_development_run_with_other_file_names_gets_to_loading(monkeypatch, loads, tmp_path):
    samples = tmp_path / "other_samples.csv"
    samples.write_text("scenario_id\n", encoding="utf-8")
    stop_at_location_detection(monkeypatch, module, loads)
    with pytest.raises(Loaded):
        run_main(monkeypatch, "--scenes", tmp_path / "other_scenes.pkl", "--samples", samples)
    assert loads == ["other_scenes.pkl"]


# ----------------------------------------------------------------------------- location detection settings (rule 4)
def location_settings_used(monkeypatch, loads, tmp_path, *argv):
    """Keyword arguments evaluate_closed_loop.py gives to location_groups on the loaded scenes."""
    samples = tmp_path / "samples.csv"
    samples.write_text("scenario_id\n", encoding="utf-8")
    received = {}
    stop_at_location_detection(monkeypatch, module, loads, received)
    with pytest.raises(Loaded):
        run_main(monkeypatch, "--scenes", tmp_path / "scenes.pkl", "--samples", samples, *argv)
    assert loads == ["scenes.pkl"]
    return received


def test_location_options_are_on_the_command_line_with_the_function_defaults(capsys, monkeypatch):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--help")
    help_text = capsys.readouterr().out
    for name, value in LOCATION_DEFAULTS.items():
        assert f"--location-{name.replace('_', '-')}" in help_text, name


def test_location_detection_gets_the_function_defaults_when_no_option_is_given(monkeypatch, loads, tmp_path):
    assert LOCATION_DEFAULTS  # the function has parameters to expose
    assert location_settings_used(monkeypatch, loads, tmp_path) == LOCATION_DEFAULTS


def test_location_options_reach_the_location_detection(monkeypatch, loads, tmp_path):
    used = location_settings_used(monkeypatch, loads, tmp_path, "--location-min-shared-lanes", 3, "--location-shift-tolerance", 0.1,
                                  "--location-min-lane-points", 20)
    assert used == {**LOCATION_DEFAULTS, "min_shared_lanes": 3, "shift_tolerance": 0.1, "min_lane_points": 20}


# Values location_groups cannot work with. locations.py has no check of its own: the error comes
# from inside the function, and only when there is a map to work on. The scripts must stop with a
# command-line error before loading anything, not with a traceback after loading the scenes.
INVALID_LOCATION_SETTINGS = [
    ["--location-min-lane-points", "0"],
    ["--location-min-lane-points", "-1"],
    ["--location-shift-tolerance", "0"],
    ["--location-min-lane-points", "20", "--location-shift-tolerance", "0"],  # longer windows than the default
]


def names_the_location_settings(err, argv):
    """The error is the scripts' own (not only argparse's usage line, which lists every option) and shows the value given."""
    option, value = argv[-2], argv[-1]
    value = type(LOCATION_DEFAULTS[option.removeprefix("--location-").replace("-", "_")])(value)  # as argparse reads it
    assert "deteção de locais" in err
    assert f"{option} {value}" in err


@pytest.fixture
def no_loading(monkeypatch):
    """Any load stops the run: a test that expects a command-line error fails with Loaded if the script got that far."""
    def load(path):
        raise Loaded(path)

    monkeypatch.setattr(module, "load_scene_logs", load)
    monkeypatch.setattr(module.pd, "read_csv", load)


@pytest.mark.parametrize("argv", INVALID_LOCATION_SETTINGS)
def test_invalid_location_settings_are_a_command_line_error_before_loading(monkeypatch, capsys, no_loading, argv):
    err = refused(monkeypatch, capsys, *argv)
    names_the_location_settings(err, argv)


def fail_on_the_loaded_scenes(monkeypatch, target, loaded):
    """target.location_groups: the real function before loading; on the loaded scenes, the error of a too small tolerance."""
    real = location_groups

    def groups(scenes, **settings):
        if not loaded:
            return real(scenes, **settings)
        raise ValueError("shift_tolerance too small for these coordinates")

    monkeypatch.setattr(target, "location_groups", groups)


def test_location_error_that_depends_on_the_scenes_is_a_command_line_error(monkeypatch, capsys, loads, tmp_path):
    # Some values only fail on the real map (a tolerance too small for its coordinates): after loading, still exit 2.
    samples = tmp_path / "samples.csv"
    samples.write_text("scenario_id\n", encoding="utf-8")
    fail_on_the_loaded_scenes(monkeypatch, module, loads)
    err = refused(monkeypatch, capsys, "--scenes", tmp_path / "scenes.pkl", "--samples", samples, "--location-shift-tolerance", "1e-30")
    assert "deteção de locais" in err and "--location-shift-tolerance 1e-30" in err and "shift_tolerance too small" in err
    assert loads == ["scenes.pkl"]


SCENES = ROOT / "data" / "processed" / "planning_scenes.pkl"
SAMPLES = ROOT / "data" / "processed" / "planning_samples.csv"


@pytest.mark.slow  # trains a model and drives three real scenes
@pytest.mark.skipif(not (SCENES.exists() and SAMPLES.exists()), reason="needs data/processed/planning_scenes.pkl and planning_samples.csv (Waymo data, not in the repository)")
def test_run_record_keeps_the_location_settings(tmp_path):
    out = tmp_path / "closed_loop_results.csv"
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_closed_loop.py"), "--max-scenes", "3", "--splits", "2",
                           "--bootstrap", "20", "--location-min-shared-lanes", "4", "--out", str(out)],
                          cwd=ROOT, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["locais"] == {**LOCATION_DEFAULTS, "min_shared_lanes": 4}


# ----------------------------------------------------------------------------- the same options in compare_planner_weights.py
def test_compare_planner_weights_passes_its_location_options_to_the_location_detection(monkeypatch, tmp_path):
    import scripts.compare_planner_weights as weights

    samples = tmp_path / "samples.csv"
    samples.write_text("scenario_id\n", encoding="utf-8")
    received, loaded = {}, []
    monkeypatch.setattr(weights, "load_scene_logs", lambda path: loaded.append(path) or [])
    stop_at_location_detection(monkeypatch, weights, loaded, received)
    monkeypatch.setattr(sys, "argv", ["compare_planner_weights.py", "--scenes", str(tmp_path / "scenes.pkl"), "--samples", str(samples),
                                      "--location-min-lane-points", "10"])
    with pytest.raises(Loaded):
        weights.main()
    assert received == {**LOCATION_DEFAULTS, "min_lane_points": 10}


@pytest.mark.parametrize("argv", INVALID_LOCATION_SETTINGS)
def test_compare_planner_weights_refuses_invalid_location_settings_before_loading(monkeypatch, capsys, argv):
    import scripts.compare_planner_weights as weights

    def load(path):
        raise Loaded(path)

    monkeypatch.setattr(weights, "load_scene_logs", load)
    monkeypatch.setattr(weights.pd, "read_csv", load)
    monkeypatch.setattr(sys, "argv", ["compare_planner_weights.py", *argv])
    with pytest.raises(SystemExit) as exit_:
        weights.main()
    assert exit_.value.code == 2
    names_the_location_settings(capsys.readouterr().err, argv)


def test_compare_planner_weights_location_error_that_depends_on_the_scenes_is_a_command_line_error(monkeypatch, capsys, tmp_path):
    import scripts.compare_planner_weights as weights

    samples = tmp_path / "samples.csv"
    samples.write_text("scenario_id\n", encoding="utf-8")
    loaded = []
    monkeypatch.setattr(weights, "load_scene_logs", lambda path: loaded.append(path) or [])
    fail_on_the_loaded_scenes(monkeypatch, weights, loaded)
    monkeypatch.setattr(sys, "argv", ["compare_planner_weights.py", "--scenes", str(tmp_path / "scenes.pkl"), "--samples", str(samples),
                                      "--location-shift-tolerance", "1e-30"])
    with pytest.raises(SystemExit) as exit_:
        weights.main()
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "deteção de locais" in err and "--location-shift-tolerance 1e-30" in err and "shift_tolerance too small" in err
    assert len(loaded) == 1


@pytest.mark.parametrize("option", ["--scenes", "--samples"])
def test_compare_planner_weights_refuses_final_test_files_before_loading(monkeypatch, capsys, tmp_path, option):
    import scripts.compare_planner_weights as weights

    loaded = []
    monkeypatch.setattr(weights, "load_scene_logs", lambda path: loaded.append(path) or [])
    monkeypatch.setattr(sys, "argv", ["compare_planner_weights.py", option, str(tmp_path / FINAL_TEST_OUTPUTS[option == "--samples"])])
    with pytest.raises(SystemExit) as exit_:
        weights.main()
    assert exit_.value.code == 2
    assert "teste final" in capsys.readouterr().err
    assert loaded == []


# ----------------------------------------------------------------------------- compare_planners.py: the location settings must match
def location_record(**changes):
    """A run record as evaluate_closed_loop.py writes it (only what check_runs reads)."""
    record = {"planeador": {"search": "astar", "horizon": 5.0}, "simulacao": {"duration": 8.0}, "previsao": {"history": 1.0},
              "modelo": {"model_type": "random_forest"}, "partes": 5, "cenas": "planning_scenes.pkl", "commit": "abc",
              "planeador_usado": {"tipo": "astar"}, "locais": dict(LOCATION_DEFAULTS)}
    record.update(changes)
    return {key: value for key, value in record.items() if value is not None}


def test_compare_planners_refuses_runs_with_different_location_settings():
    from scripts.compare_planners import check_runs

    check_runs(location_record(), location_record(planeador_usado={"tipo": "topsis"}))
    with pytest.raises(ValueError, match="locais"):
        check_runs(location_record(), location_record(locais={**LOCATION_DEFAULTS, "min_shared_lanes": 3}))


def test_compare_planners_still_compares_two_older_runs_without_location_settings():
    from scripts.compare_planners import check_runs

    check_runs(location_record(locais=None), location_record(locais=None, planeador_usado={"tipo": "topsis"}))


@pytest.mark.parametrize("older", ["astar", "topsis"])
def test_compare_planners_refuses_a_run_from_before_the_location_settings_were_saved(older):
    from scripts.compare_planners import check_runs

    runs = {"astar": location_record(), "topsis": location_record(planeador_usado={"tipo": "topsis"})}
    runs[older] = {key: value for key, value in runs[older].items() if key != "locais"}
    with pytest.raises(ValueError, match="versão anterior"):
        check_runs(runs["astar"], runs["topsis"])


# ----------------------------------------------------------------------------- invalid planner settings
@pytest.mark.parametrize("argv, message", [
    (["--search", "bogus"], "search must be one of"),
    (["--search-weight", "0.5"], "search_weight"),
])
def test_invalid_planner_settings_are_a_command_line_error_before_loading(monkeypatch, capsys, loads, argv, message):
    err = refused(monkeypatch, capsys, *argv)
    assert message in err
    assert loads == []
