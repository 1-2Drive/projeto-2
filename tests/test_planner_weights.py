"""Tests for the weight profiles of scripts/compare_planner_weights.py."""

import json
import sys
from dataclasses import fields, replace

import pandas as pd
import pytest

import scripts.compare_planner_weights as script
from scripts.compare_planner_weights import PROFILES, profile_config
from src.decision.multicriteria import NORMALISATIONS
from src.planning.speed_planner import PlannerConfig, SpeedPlanner
from src.planning.topsis_planner import PROGRESS, TopsisPlanner, TopsisPlannerConfig
from test_model_params import SameProcess, road_scene  # the folds in this process; our vehicle alone on a straight road

WEIGHTS = ("weight_progress", "weight_acceleration", "weight_jerk", "weight_overspeed",
           "weight_lateral_offset", "weight_lateral_speed")


def test_base_profile_keeps_the_default_weights():
    base = PlannerConfig()
    assert profile_config(base, PROFILES["base"]) == base


def test_profiles_multiply_only_the_weights_they_name():
    base = PlannerConfig()
    for factors in PROFILES.values():
        config = profile_config(base, factors)
        for name in WEIGHTS:
            assert getattr(config, name) == pytest.approx(getattr(base, name) * factors.get(name, 1.0))
        # everything that is not a weight stays as it was
        assert config.accelerations == base.accelerations and config.horizon == base.horizon


def test_profiles_do_not_change_the_planner_defaults():
    before = PlannerConfig()
    for factors in PROFILES.values():
        profile_config(PlannerConfig(), factors)
    assert PlannerConfig() == before


def test_comfort_profiles_are_ordered():
    base = PlannerConfig()
    comfort = [profile_config(base, PROFILES[name]).weight_acceleration
               for name in ("sem conforto", "base", "conforto x3", "conforto x10")]
    assert comfort == sorted(comfort) and comfort[0] == 0.0


# ----------------------------------------------------------------------------- the same profiles for the TOPSIS planner
# With --planner topsis the five names above apply the same idea to the weights of the TOPSIS
# criteria (safety, progress, comfort, smoothness), which must sum to one again, and three more
# profiles try the other normalisations and the other progress measure of TopsisPlannerConfig.
ROUND = (0.4, 0.3, 0.2, 0.1)  # safety, progress, comfort, smoothness: round numbers, to check the arithmetic by hand


@pytest.mark.parametrize("name, expected", [
    ("base", (0.4, 0.3, 0.2, 0.1)),
    ("conforto x3", (0.25, 0.1875, 0.375, 0.1875)),  # (0.4, 0.3, 0.6, 0.3) / 1.6
    ("conforto x10", (4 / 37, 3 / 37, 20 / 37, 10 / 37)),  # (0.4, 0.3, 2.0, 1.0) / 3.7
    ("pressa x3", (0.25, 0.5625, 0.125, 0.0625)),  # (0.4, 0.9, 0.2, 0.1) / 1.6
    ("sem conforto", (4 / 7, 3 / 7, 0.0, 0.0)),  # (0.4, 0.3, 0, 0) / 0.7
])
def test_topsis_profile_multiplies_the_criteria_weights_and_makes_them_sum_to_one(name, expected):
    config = script.topsis_profile_config(TopsisPlannerConfig(weights=ROUND), script.TOPSIS_PROFILES[name])
    assert TopsisPlanner(topsis=config).weights == pytest.approx(expected)


# The AHP weights of the official configuration: 0.572 / 0.209 / 0.109 / 0.109 (docs/planeador_ciclo_fechado.md).
@pytest.mark.parametrize("name, expected", [
    ("conforto x3", (0.399, 0.146, 0.228, 0.228)),  # (0.572, 0.209, 0.327, 0.327) / 1.435
    ("conforto x10", (0.193, 0.071, 0.368, 0.368)),  # (0.572, 0.209, 1.09, 1.09) / 2.961
    ("pressa x3", (0.404, 0.442, 0.077, 0.077)),  # (0.572, 0.627, 0.109, 0.109) / 1.417
    ("sem conforto", (0.732, 0.268, 0.0, 0.0)),  # (0.572, 0.209, 0, 0) / 0.781
])
def test_topsis_profiles_of_the_official_configuration_start_from_the_ahp_weights(name, expected):
    official = TopsisPlannerConfig()
    config = script.topsis_profile_config(official, script.TOPSIS_PROFILES[name])
    assert config.weights == pytest.approx(expected, abs=2e-3)  # given to the planner as explicit weights
    assert sum(config.weights) == pytest.approx(1.0)
    assert replace(config, weights=None) == official  # nothing else changes


def test_topsis_base_profile_is_the_official_configuration():
    official = TopsisPlannerConfig()
    assert script.topsis_profile_config(official, script.TOPSIS_PROFILES["base"]) == official
    assert (official.normalisation, official.progress, official.weights) == ("min-max", "distance", None)


def test_topsis_has_the_profiles_of_the_search_under_the_same_names():
    assert list(script.TOPSIS_PROFILES)[: len(PROFILES)] == list(PROFILES)


def test_topsis_only_profiles_are_the_other_normalisations_and_the_other_progress_measure_one_at_a_time():
    official = TopsisPlannerConfig()
    changes = []
    for name, profile in script.TOPSIS_PROFILES.items():
        if name in PROFILES:
            continue
        config = script.topsis_profile_config(official, profile)
        assert config.weights is None, name  # the AHP weights
        changes.append({(f.name, getattr(config, f.name)) for f in fields(config) if getattr(config, f.name) != getattr(official, f.name)})
    expected = [{("normalisation", other)} for other in NORMALISATIONS if other != official.normalisation]
    expected += [{("progress", other)} for other in PROGRESS if other != official.progress]
    assert sorted(changes, key=sorted) == sorted(expected, key=sorted)


def test_topsis_profiles_do_not_change_the_configuration_they_start_from():
    official, untouched = TopsisPlannerConfig(), TopsisPlannerConfig()
    for profile in script.TOPSIS_PROFILES.values():
        script.topsis_profile_config(official, profile)
    assert official == untouched


# What each name must give, written here and not read from the script: the planner that drives a profile.
@pytest.mark.parametrize("name, normalisation, progress, weights", [
    ("base", "min-max", "distance", (0.572, 0.209, 0.109, 0.109)),
    ("sem conforto", "min-max", "distance", (0.732, 0.268, 0.0, 0.0)),
    ("normalização vetorial", "vector", "distance", (0.572, 0.209, 0.109, 0.109)),
    ("normalização z-score", "z-score", "distance", (0.572, 0.209, 0.109, 0.109)),
    ("progresso por défice", "min-max", "shortfall", (0.572, 0.209, 0.109, 0.109)),
])
def test_topsis_planner_of_a_profile_has_the_options_and_the_weights_its_name_says(name, normalisation, progress, weights):
    planner = script.profile_planner("topsis", PlannerConfig(), name)
    assert isinstance(planner, TopsisPlanner)
    assert (planner.topsis.normalisation, planner.topsis.progress) == (normalisation, progress)
    assert planner.weights == pytest.approx(weights, abs=2e-3)


def test_search_planner_of_a_profile_has_the_cost_weights_of_the_profile():
    planner = script.profile_planner("astar", PlannerConfig(), "conforto x10")
    assert type(planner) is SpeedPlanner
    # acceleration 0.3 and jerk 0.1 ten times dearer; progress stays at 1 (docs/planeador_ciclo_fechado.md)
    assert (planner.config.weight_progress, planner.config.weight_acceleration, planner.config.weight_jerk) == pytest.approx((1.0, 3.0, 1.0))


def test_every_profile_is_described_in_the_documentation_of_the_script():
    for name in [*PROFILES, *script.TOPSIS_PROFILES]:
        assert name in script.__doc__, name


# ----------------------------------------------------------------------------- the script, with each planner
# main() runs in this process on two made-up scenes (our vehicle alone on a straight road, one
# episode each), with the constant-velocity prediction, so that no model and no Waymo data are needed.
def run_script(monkeypatch, folder, *argv, seconds=10.0):
    """Runs the script as if the repository were `folder`, and returns its data/processed folder."""
    samples = folder / "samples.csv"
    samples.write_text("scenario_id\n", encoding="utf-8")
    scenes = [road_scene(f"scene_{i}", seconds) for i in range(2)]
    monkeypatch.setattr(script, "load_scene_logs", lambda path: list(scenes))
    monkeypatch.setattr(script, "ProcessPoolExecutor", SameProcess)
    monkeypatch.setattr(script, "ROOT", folder)  # where the results go when --out is not given
    monkeypatch.setattr(sys, "argv", ["compare_planner_weights.py", "--samples", str(samples), "--splits", "2",
                                      "--sources", "velocidade constante", *argv])
    script.main()
    return folder / "data" / "processed"


TOPSIS_RUN = ("base", "conforto x3", "sem conforto", "progresso por défice")


@pytest.fixture(scope="module")
def topsis_run(tmp_path_factory):
    """One run with the TOPSIS planner: three profiles with names it shares with the search, and one of its own."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        return run_script(monkeypatch, tmp_path_factory.mktemp("topsis"), "--planner", "topsis",
                          "--profiles", *TOPSIS_RUN)


@pytest.fixture(scope="module")
def search_run(tmp_path_factory):
    """One run as before the TOPSIS profiles existed: no --planner, no --profiles, no --out."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        return run_script(monkeypatch, tmp_path_factory.mktemp("search"))


def test_topsis_run_labels_every_row_with_the_planner_and_the_profile(topsis_run):
    results = pd.read_csv(topsis_run / "planner_weights_results_topsis.csv")
    assert set(results.planner) == {"topsis"}
    assert results.groupby("profile").scenario_id.apply(sorted).to_dict() == {name: ["scene_0", "scene_1"] for name in TOPSIS_RUN}


def test_topsis_run_drives_each_profile_with_the_weights_of_that_profile(topsis_run):
    # The scenes start at 8 m/s on a free road with a limit of 13.4 m/s, and an episode lasts 8 s. With
    # "conforto x3" comfort and smoothness weigh 0.456 together against 0.146 for progress, so holding
    # the speed is the best candidate: 8 m/s x 8 s = 64 m and no acceleration. (The search with its own
    # "conforto x3" still speeds up.) With "sem conforto" only progress counts, so no profile gets
    # further; the official weights give some of that distance up for comfort.
    results = pd.read_csv(topsis_run / "planner_weights_results_topsis.csv").set_index(["profile", "scenario_id"])
    for scene in ("scene_0", "scene_1"):
        base, comfort, no_comfort = (results.loc[(name, scene)] for name in ("base", "conforto x3", "sem conforto"))
        assert comfort.progress == pytest.approx(64.0, abs=0.1) and comfort.mean_abs_acceleration == pytest.approx(0.0, abs=1e-6)
        assert base.progress > comfort.progress + 3.0
        assert no_comfort.progress > base.progress + 0.5


def test_topsis_results_do_not_overwrite_those_of_the_search(topsis_run):
    assert sorted(path.name for path in topsis_run.iterdir()) == [
        "planner_weights_results_topsis.csv", "planner_weights_results_topsis.json", "planner_weights_results_topsis_resumo.csv"]


def test_run_record_of_a_topsis_run_keeps_the_planner_and_the_weights_of_each_profile(topsis_run):
    record = json.loads((topsis_run / "planner_weights_results_topsis.json").read_text(encoding="utf-8"))
    assert record["planeador_usado"] == {"tipo": "topsis"}
    assert list(record["perfis"]) == list(TOPSIS_RUN)
    criteria = ("safety", "progress", "comfort", "smoothness")
    # The AHP weights are 0.572 / 0.209 / 0.109 / 0.109 (docs/planeador_ciclo_fechado.md); the hand sums are the ones above.
    weights = {name: profile["pesos"] for name, profile in record["perfis"].items()}
    assert weights["base"] == pytest.approx(dict(zip(criteria, (0.572, 0.209, 0.109, 0.109))), abs=1e-3)
    assert weights["conforto x3"] == pytest.approx(dict(zip(criteria, (0.399, 0.146, 0.228, 0.228))), abs=2e-3)
    assert weights["sem conforto"] == pytest.approx(dict(zip(criteria, (0.732, 0.268, 0.0, 0.0))), abs=2e-3)
    assert weights["progresso por défice"] == pytest.approx(dict(zip(criteria, (0.572, 0.209, 0.109, 0.109))), abs=1e-3)
    options = {name: (profile["topsis"]["normalisation"], profile["topsis"]["progress"]) for name, profile in record["perfis"].items()}
    assert options == {"base": ("min-max", "distance"), "conforto x3": ("min-max", "distance"),
                       "sem conforto": ("min-max", "distance"), "progresso por défice": ("min-max", "shortfall")}


def test_without_options_the_search_runs_its_five_profiles_into_the_same_file_as_before(search_run):
    results = pd.read_csv(search_run / "planner_weights_results.csv")
    assert list(dict.fromkeys(results.profile)) == list(PROFILES)
    assert results.groupby("profile").scenario_id.apply(sorted).to_dict() == {name: ["scene_0", "scene_1"] for name in PROFILES}


def test_search_run_drives_each_profile_with_the_weights_of_that_profile(search_run):
    # The same scenes: 8 m/s on a free road, episodes of 8 s. With acceleration and jerk ten times dearer the
    # search holds the speed (8 m/s x 8 s = 64 m, no acceleration); with its own weights it speeds up. This is
    # what the search did before the TOPSIS profiles existed: a profile that is no longer applied shows here.
    results = pd.read_csv(search_run / "planner_weights_results.csv").set_index(["profile", "scenario_id"])
    for scene in ("scene_0", "scene_1"):
        base, comfort = results.loc[("base", scene)], results.loc[("conforto x10", scene)]
        assert comfort.progress == pytest.approx(64.0, abs=0.1) and comfort.mean_abs_acceleration == pytest.approx(0.0, abs=1e-6)
        assert base.progress > 70.0


def test_search_run_is_labelled_with_its_planner_too(search_run):
    results = pd.read_csv(search_run / "planner_weights_results.csv")
    assert "planner" in results.columns and set(results.planner) == {"astar"}


def test_run_record_of_a_search_run_keeps_the_planner_and_the_weights_of_each_profile(search_run):
    record = json.loads((search_run / "planner_weights_results.json").read_text(encoding="utf-8"))
    assert record["planeador_usado"] == {"tipo": "astar"}
    base = PlannerConfig()
    assert record["perfis"]["base"] == pytest.approx({name: getattr(base, name) for name in WEIGHTS})
    assert record["perfis"]["conforto x3"] == pytest.approx({
        **record["perfis"]["base"], "weight_acceleration": 3 * base.weight_acceleration, "weight_jerk": 3 * base.weight_jerk})


def test_without_profiles_the_topsis_planner_runs_all_of_its_own(monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit):
        run_script(monkeypatch, tmp_path, "--planner", "topsis", seconds=0.5)  # too short for an episode: it says what it would run, and stops
    said = capsys.readouterr()
    assert "nenhuma cena tem um episódio" in said.err
    for name in script.TOPSIS_PROFILES:
        assert f"\n  {name} " in said.out, name


@pytest.mark.parametrize("name", ["normalização vetorial", "normalização z-score", "progresso por défice"])
def test_topsis_only_profile_is_refused_with_the_search_before_loading(monkeypatch, capsys, name):
    def load(*args, **kwargs):
        raise AssertionError("the script started reading data")

    monkeypatch.setattr(script, "load_scene_logs", load)
    monkeypatch.setattr(script.pd, "read_csv", load)
    monkeypatch.setattr(sys, "argv", ["compare_planner_weights.py", "--profiles", "base", name])
    with pytest.raises(SystemExit) as exit_:
        script.main()
    assert exit_.value.code == 2
    assert f"{name}: só com --planner topsis" in capsys.readouterr().err
