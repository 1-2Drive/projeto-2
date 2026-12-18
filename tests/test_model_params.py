"""Tests for --model-params of scripts/evaluate_closed_loop.py and scripts/compare_planner_weights.py.

Rule 4 of the project: the hyperparameters of the prediction model are a command-line option and
the run record keeps them. --model-params takes a JSON object of numbers; the names it may hold
are the ones MLTrajectoryPredictor reads for the model chosen with --model. Anything else is a
command-line error before any file is read: a name the model does not read would be ignored
without a word, and "residual" or "model_type" would change the predictor itself.

main() runs in this process with sys.argv replaced, on made-up scenes (our vehicle alone on a
straight road) and the made-up samples of test_prediction_threads.py. The folds run in this
process too, so that the tests can look at the models they fit. No Waymo data is read.
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

import scripts.compare_planner_weights as weights_script
import scripts.evaluate_closed_loop as evaluation_script
from src.models.trajectory_predictor import MLTrajectoryPredictor
from src.planning.scene_log import SceneLog
from test_prediction_threads import samples  # noqa: F401  fixture: 120 made-up rows from the scenes scene_0 to scene_11

SCRIPTS = [evaluation_script, weights_script]
NAMES = ["evaluate_closed_loop", "compare_planner_weights"]
# Options that only keep the runs short. They are not what is being tested.
SHORT = {evaluation_script: ["--splits", "2", "--bootstrap", "20"], weights_script: ["--splits", "2", "--profiles", "base"]}

GRADIENT_BOOSTING = {"learning_rate": 0.05, "max_iter": 12, "max_depth": 3, "min_samples_leaf": 5, "l2_regularization": 0.5}
FOREST = {"n_estimators": 7, "max_depth": 4, "min_samples_leaf": 2}
# What MLTrajectoryPredictor builds today when it is given no hyperparameters.
FOREST_DEFAULTS = {"n_estimators": 50, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0, "random_state": 42}


class Loaded(Exception):
    """Raised by the stubs: the script got past its checks and started reading data."""


class SameProcess:
    """Stands in for ProcessPoolExecutor: the folds run in this process, where the test can see the models they fit."""

    def __init__(self, max_workers=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def map(self, function, jobs):
        return [function(job) for job in jobs]


def road_scene(scenario_id, seconds, lead_gap=None):
    """
    Our vehicle straight at 8 m/s, alone unless `lead_gap` puts another car that far ahead at the same speed.
    0.5 s is too short for an episode; 10 s and 12 s have room for exactly one of 8 s.
    """
    steps = int(round(seconds / 0.1)) + 1
    starts = [0.0] if lead_gap is None else [0.0, lead_gap]
    positions = np.stack([np.column_stack([start + 0.8 * np.arange(steps), np.zeros(steps)]) for start in starts])
    count = len(starts)
    return SceneLog(scenario_id=scenario_id, dt=0.1, track_ids=np.arange(count) + 1, object_types=np.ones(count, int),
                    positions=positions, headings=np.zeros((count, steps)), velocities=np.tile([8.0, 0.0], (count, steps, 1)),
                    sizes=np.tile([4.5, 2.0], (count, 1)), valid=np.ones((count, steps), bool), ego_index=0)


@pytest.fixture
def run(monkeypatch, tmp_path, samples):  # noqa: F811
    """
    run(script, *argv, seconds=..., scenes=..., lead_gap=...) runs script.main() on made-up
    scenes of that length, named as in the made-up samples (all twelve unless `scenes` says
    which), and returns the file given as --out. run.fitted has the predictors the script
    fitted, one per fold; each counts in `asked` the times it was asked for predictions.
    """
    samples_file = tmp_path / "samples.csv"
    samples.to_csv(samples_file, index=False)
    fitted = []

    class Recorded(MLTrajectoryPredictor):
        asked = 0

        def predict_displacements(self, df):
            self.asked += 1
            return super().predict_displacements(df)

        def fit(self, df_train):
            fitted.append(self)
            # On this thread: gradient boosting would start worker processes to fit its two outputs,
            # which takes longer than everything else here. The models that come out are the same.
            with joblib.parallel_backend("sequential"):
                return super().fit(df_train)

    def run_(script, *argv, seconds, scenes=tuple(f"scene_{i}" for i in range(12)), lead_gap=None):
        made_up = [road_scene(name, seconds, lead_gap) for name in scenes]
        monkeypatch.setattr(script, "load_scene_logs", lambda path: list(made_up))
        monkeypatch.setattr(script, "ProcessPoolExecutor", SameProcess)
        monkeypatch.setattr(script, "MLTrajectoryPredictor", Recorded)
        out = tmp_path / "results.csv"
        monkeypatch.setattr(sys, "argv", ["script.py", "--scenes", str(tmp_path / "scenes.pkl"), "--samples", str(samples_file),
                                          "--out", str(out), *SHORT[script], *argv])
        script.main()
        return out

    run_.fitted = fitted
    return run_


def fit_only(run, capsys, script, *argv):
    """
    The predictors `script` fits for these arguments, on scenes too short for an episode: every
    fold is split and fitted as in a real run, and only then the script stops, with nothing to drive.
    """
    with pytest.raises(SystemExit):
        run(script, *argv, seconds=0.5)
    assert "nenhuma cena tem um episódio" in capsys.readouterr().err  # it stopped for that, not on the command line
    return run.fitted


def estimators(predictor):
    """The fitted scikit-learn estimators: one per horizon, and for gradient boosting one per horizon and output."""
    models = list(predictor.models.values())
    if predictor.model_type != "gradient_boosting":
        return models
    return [estimator for model in models for estimator in model.estimators_]  # inside each MultiOutputRegressor


# ----------------------------------------------------------------------------- the hyperparameters reach the models
@pytest.mark.parametrize("model, params, per_predictor", [("gradient_boosting", GRADIENT_BOOSTING, 6), ("random_forest", FOREST, 3)])
@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_hyperparameters_from_the_command_line_reach_every_fitted_estimator(run, capsys, script, model, params, per_predictor):
    fitted = fit_only(run, capsys, script, "--model", model, "--model-params", json.dumps(params))
    assert len(fitted) == 2  # one predictor per fold
    for predictor in fitted:
        found = estimators(predictor)
        assert len(found) == per_predictor
        for estimator in found:
            assert {name: estimator.get_params()[name] for name in params} == params


@pytest.mark.parametrize("argv", [[], ["--model-params", "{}"]], ids=["no option", "empty object"])
@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_without_hyperparameters_the_model_is_the_one_built_today(run, capsys, script, argv):
    fitted = fit_only(run, capsys, script, *argv)
    assert len(fitted) == 2
    for predictor in fitted:
        assert predictor.model_type == "random_forest" and predictor.kwargs == {}
        for estimator in estimators(predictor):
            assert {name: estimator.get_params()[name] for name in FOREST_DEFAULTS} == FOREST_DEFAULTS


# ----------------------------------------------------------------------------- the run record keeps them
def record_of(run, script, *argv):
    """The .json written next to the results of a whole run: two scenes of 10 s, one episode each."""
    out = run(script, *argv, seconds=10.0, scenes=("scene_10", "scene_11"))  # scenes whose samples have every target
    return json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_run_record_keeps_the_model_and_its_hyperparameters(run, script):
    record = record_of(run, script, "--model", "gradient_boosting", "--model-params", json.dumps(GRADIENT_BOOSTING))
    assert record["modelo"] == {"model_type": "gradient_boosting", **GRADIENT_BOOSTING}


def test_run_record_without_hyperparameters_is_the_one_written_today(run):
    assert record_of(run, evaluation_script)["modelo"] == {"model_type": "random_forest"}


def test_weights_script_run_record_without_hyperparameters_names_only_the_model(run):
    assert record_of(run, weights_script)["modelo"] == {"model_type": "random_forest"}


def test_weights_script_trains_one_model_per_fold_and_every_profile_asks_that_model(run):
    # Two scenes with a car 30 m ahead, so that there is somebody to predict. Each fold drives one scene: one
    # episode of 8 s with a plan every second, so one profile asks the model at most 8 times. More than 16
    # requests to the model of a fold can only come from all three profiles. (With the TOPSIS planner, which
    # takes the same time behind a car as on a free road; the folds are the same code for both planners.)
    profiles = ("base", "conforto x3", "pressa x3")
    out = run(weights_script, "--planner", "topsis", "--profiles", *profiles, seconds=12.0, scenes=("scene_10", "scene_11"), lead_gap=30.0)
    assert len(run.fitted) == 2  # two folds, not one model per profile
    assert [16 < predictor.asked <= 24 for predictor in run.fitted] == [True, True]
    results = pd.read_csv(out)
    assert results.groupby("profile").scenario_id.apply(sorted).to_dict() == {name: ["scene_10", "scene_11"] for name in profiles}


def test_hyperparameters_reach_the_models_and_the_record_of_a_topsis_run_too(run):
    out = run(weights_script, "--planner", "topsis", "--profiles", "base", "conforto x3", "--model", "gradient_boosting",
              "--model-params", json.dumps(GRADIENT_BOOSTING), seconds=10.0, scenes=("scene_10", "scene_11"))
    assert len(run.fitted) == 2
    for predictor in run.fitted:
        for estimator in estimators(predictor):
            assert {name: estimator.get_params()[name] for name in GRADIENT_BOOSTING} == GRADIENT_BOOSTING
    assert set(pd.read_csv(out).planner) == {"topsis"}
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["modelo"] == {"model_type": "gradient_boosting", **GRADIENT_BOOSTING}
    assert record["planeador_usado"] == {"tipo": "topsis"}


# ----------------------------------------------------------------------------- what is refused, before loading anything
@pytest.fixture
def refused(monkeypatch, capsys):
    """refused(script, *argv): the command-line error of script.main(), which must come before any file is read."""
    def load(*args, **kwargs):
        raise Loaded(args)

    def refused_(script, *argv):
        monkeypatch.setattr(script, "load_scene_logs", load)
        monkeypatch.setattr(script.pd, "read_csv", load)
        monkeypatch.setattr(sys, "argv", ["script.py", *argv])
        with pytest.raises(SystemExit) as exit_:
            script.main()
        assert exit_.value.code == 2  # argparse error, not a crash
        err = capsys.readouterr().err
        assert "unrecognized arguments" not in err  # the option exists: it is its value that is refused
        return err

    return refused_


@pytest.mark.parametrize("argv, message", [
    (["--model-params", '{"learning_rate": 0.05}'], "random_forest não lê learning_rate"),  # the forest has no learning rate
    (["--model", "gradient_boosting", "--model-params", '{"max_iter": 80, "n_estimators": 80}'], "gradient_boosting não lê n_estimators"),
    (["--model", "decision_tree", "--model-params", '{"min_samples_leaf": 4}'], "decision_tree não lê min_samples_leaf"),
    (["--model-params", '{"residual": 0}'], "random_forest não lê residual"),  # an argument of the predictor, not of the model
    (["--model-params", '{"model_type": 1}'], "random_forest não lê model_type"),
    # the names are those of the model chosen, also when --model comes after --model-params
    (["--model-params", '{"n_estimators": 80}', "--model", "gradient_boosting"], "gradient_boosting não lê n_estimators"),
])
@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_hyperparameters_the_chosen_model_does_not_read_are_refused(refused, script, argv, message):
    assert message in refused(script, *argv)


@pytest.mark.parametrize("value", ['"8"', "true", "null", "[8]", '{"a": 8}', "NaN", "Infinity", "-Infinity", "1e999"])
@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_values_that_are_not_numbers_are_refused(refused, script, value):
    assert "max_depth tem de ser um número" in refused(script, "--model-params", '{"max_depth": %s}' % value)


@pytest.mark.parametrize("text", ['[["max_depth", 8]]', "8", '"max_depth"', "null"])
@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_json_that_is_not_an_object_is_refused(refused, script, text):
    assert "tem de ser um objeto JSON" in refused(script, "--model-params", text)


@pytest.mark.parametrize("text", ["max_depth=8", "{max_depth: 8}", ""])
@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_text_that_is_not_json_is_refused(refused, script, text):
    assert "não é JSON" in refused(script, "--model-params", text)


@pytest.mark.parametrize("script", SCRIPTS, ids=NAMES)
def test_hyperparameters_for_a_model_that_does_not_exist_are_refused(refused, script):
    assert "Unknown model_type: bogus" in refused(script, "--model", "bogus", "--model-params", '{"max_depth": 8}')


# ----------------------------------------------------------------------------- which names each model reads
@pytest.mark.parametrize("model", ["decision_tree", "random_forest", "knn", "gradient_boosting"])
def test_every_accepted_name_is_a_hyperparameter_the_built_model_gets(model):
    accepted = MLTrajectoryPredictor.hyperparameters(model)
    assert accepted
    for name, default in accepted.items():
        value = default + 1  # every one is a number, and a different number must show up in the model
        built = MLTrajectoryPredictor(model_type=model, **{name: value})._new_model()
        assert value in [v for key, v in built.get_params(deep=True).items() if key.split("__")[-1] == name], name


def test_gradient_boosting_accepts_the_hyperparameters_that_were_tuned():
    assert set(GRADIENT_BOOSTING) <= set(MLTrajectoryPredictor.hyperparameters("gradient_boosting"))


def test_hyperparameters_of_an_unknown_model_are_an_error():
    with pytest.raises(ValueError, match="Unknown model_type"):
        MLTrajectoryPredictor.hyperparameters("bogus")
