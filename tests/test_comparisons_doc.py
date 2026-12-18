"""
Tests for scripts/make_comparisons_doc.py, which writes docs/comparacoes.md from the results of
evaluate_closed_loop.py, compare_planner_weights.py and compare_search_strategies.py.

The inputs are small tables built here with the columns those three scripts write.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.compare_planner_weights as weights
import scripts.evaluate_closed_loop as evaluation
import scripts.make_comparisons_doc as doc
from scripts.evaluate_closed_loop import LOCATION_DEFAULTS, planner_record
from src.planning.predictions import FeatureSettings
from src.planning.scene_planning import SimulationConfig
from src.planning.speed_planner import PlannerConfig
from src.planning.topsis_planner import TopsisPlannerConfig

ROOT = Path(__file__).resolve().parents[1]
LEARNED = "floresta aleatória"  # LearnedPrediction.name: what the results call the learned source, whatever the model
SOURCES = ("nenhuma", "velocidade constante", LEARNED, "futuro real", "futuro real + sinais")
EPISODES = (("a", 10, 0), ("a", 50, 0), ("b", 10, 1), ("c", 10, 2))  # scene, start step, location
GRADIENT_BOOSTING = {"model_type": "gradient_boosting", "max_iter": 300}
# Profiles of compare_planner_weights.py --planner topsis: the default, one that changes the weights, one that changes an option.
TOPSIS_PROFILES = ("base", "pressa x3", "normalização vetorial")
OTHER_SCENES = r"D:\outra pasta\cenas_novas.pkl"  # a recorded path as the scripts write it on Windows


# ----------------------------------------------------------------------------- inputs
def episodes(planner="astar", learned_jerk=0.0, collisions=(), where=EPISODES):
    """Results per episode as evaluate_closed_loop.py writes them: four episodes in three locations for each source."""
    rows = []
    for source in SOURCES:
        for i, (scenario, start, location) in enumerate(where):
            rows.append({
                "scenario_id": scenario, "start_step": start, "source": source,
                "at_fault_collision": (source, i) in collisions, "other_collision": False, "left_logged_path": False,
                "simulated_time": 8.0, "red_light_crossed": False, "initial_overlaps": 0,
                "progress": 60.0 + i, "logged_progress": 60.0, "hard_brake_steps": i, "infeasible_plans": 0,
                "search_limits": 0, "followers_ignored": 0.5, "mean_expanded": 400.0, "mean_abs_acceleration": 0.5,
                "max_lateral_offset": 0.0, "mean_abs_jerk": 1.0 + i + (learned_jerk if source == LEARNED else 0.0),
                "mean_prediction_ms": 1.0, "mean_planning_ms": 100.0, "max_cycle_ms": 300.0,
                "planner": planner, "location": location,
            })
    return pd.DataFrame(rows)


def record(planner="astar", **changes):
    """The .json evaluate_closed_loop.py writes next to its results, with the default settings."""
    written = {
        "modo": "desenvolvimento (validação cruzada por local)", "commit": "0123456789abcdef0123456789abcdef01234567",
        "cenas": r"C:\dados\planning_scenes.pkl", "amostras": r"C:\dados\planning_samples.csv", "cenas_de_teste": None,
        "planeador": asdict(PlannerConfig()), "planeador_usado": planner_record(planner, TopsisPlannerConfig()),
        "simulacao": asdict(SimulationConfig()), "previsao": asdict(FeatureSettings()), "locais": dict(LOCATION_DEFAULTS),
        "modelo": {"model_type": "random_forest"}, "partes": 5,
        "sinais_futuros": {"comparacao_principal": False, "analise_isolada": "futuro real + sinais"},
    }
    for key, value in changes.items():
        written[key] = {**written[key], **value} if isinstance(value, dict) and key != "modelo" else value
    return json.loads(json.dumps(written))


STRATEGY_COLUMNS = (
    "estratégia", "encontra plano (%)", "custo / ótimo (média)", "custo / ótimo (mediana)", "planos ótimos (%)",
    "mais barato que o A* (%)", "estados expandidos (mediana)", "estados guardados (mediana)", "limite atingido (%)",
    "tempo (ms, mediana)", "tempo (ms, p95)",
)


def strategies(*rows):
    """
    estrategias.csv as compare_search_strategies.py writes it. Each row gives what the judge reads: name, problems
    with a plan (%), mean cost relative to A*, problems that hit the limit (%), median ms and median states stored.
    The other columns get values the judge must not pick up. A strategy without a plan in any problem (cost NaN)
    has no cost to take the median, the share of optimal plans or the share of cheaper plans from: four empty cells.
    """
    table = []
    for name, finds, cost, limit, ms, stored in rows:
        median, optimal, cheaper = (9.9, 33.0, 0.0) if cost == cost else (float("nan"),) * 3
        table.append(dict(zip(STRATEGY_COLUMNS, (name, finds, cost, median, optimal, cheaper, 5555.0, stored, limit, ms, 999.0))))
    return pd.DataFrame(table, columns=list(STRATEGY_COLUMNS))


# The case worked by hand in test_judge_ranks_a_case_worked_by_hand.
BY_HAND = (("astar", 100.0, 1.0, 0.0, 30.0, 800.0), ("greedy", 100.0, 2.0, 0.0, 20.0, 400.0), ("dfbnb", 100.0, 2.0, 50.0, 60.0, 100.0))


def weight_results(profiles=("base", "conforto x3"), planner=None):
    """Results per episode of compare_planner_weights.py: the learned source driven with each profile."""
    learned = episodes()[lambda d: d.source == LEARNED].drop(columns=["planner", "location"])
    frames = []
    for i, profile in enumerate(profiles):
        frame = learned.assign(mean_abs_jerk=learned.mean_abs_jerk / (i + 1), profile=profile, ms_per_cycle=100.0 + i)
        frames.append(frame if planner is None else frame.assign(planner=planner))
    return pd.concat(frames, ignore_index=True)


def weights_record(planner="astar", profiles=("base", "conforto x3"), **changes):
    """
    The .json compare_planner_weights.py writes next to its results: the commit, what each profile is (as that
    script records it), the model and the splits, without the mode.
    """
    recorded = {name: weights.profile_record(planner, PlannerConfig(), name) for name in profiles}
    written = {
        "commit": "fedcba9876543210fedcba9876543210fedcba98",
        "cenas": r"C:\dados\planning_scenes.pkl", "amostras": r"C:\dados\planning_samples.csv",
        "planeador": asdict(PlannerConfig()), "planeador_usado": {"tipo": planner}, "perfis": recorded,
        "simulacao": asdict(SimulationConfig()), "previsao": asdict(FeatureSettings()), "locais": dict(LOCATION_DEFAULTS),
        "modelo": {"model_type": "random_forest"}, "fontes": [LEARNED], "partes": 5, **changes,
    }
    return json.loads(json.dumps(written))


# The files each comparison reads. A test that looks at one comparison writes only its files: the
# intervals of the others would be resampled for nothing.
STRATEGIES = ("estrategias.csv",)
PLANNERS = ("astar_rf.csv", "astar_rf.json", "topsis_rf.csv", "topsis_rf.json")
MODELS = ("astar_rf.csv", "astar_rf.json", "astar_histgb.csv", "astar_histgb.json")
WEIGHTS = ("pesos_astar.csv", "pesos_topsis.csv")


def write_inputs(folder, skip=(), only=None, **replace):
    """
    The inputs of the document, in `folder`: all of them, or the ones named in `only`, less the ones
    in `skip`. `replace` swaps or adds one (a table for a .csv, a dict for a .json).
    """
    files = {
        "estrategias.csv": strategies(*BY_HAND),
        "astar_rf.csv": episodes("astar"), "astar_rf.json": record("astar"),
        "topsis_rf.csv": episodes("topsis", learned_jerk=0.5, collisions={(LEARNED, 2)}), "topsis_rf.json": record("topsis"),
        "astar_histgb.csv": episodes("astar", learned_jerk=-0.25), "astar_histgb.json": record("astar", modelo=GRADIENT_BOOSTING),
        "pesos_astar.csv": weight_results(), "pesos_topsis.csv": weight_results(TOPSIS_PROFILES, planner="topsis"),
    }
    replaced = {name.replace("_csv", ".csv").replace("_json", ".json"): content for name, content in replace.items()}
    files.update(replaced)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if name in skip or (only is not None and name not in only and name not in replaced):
            continue
        if isinstance(content, pd.DataFrame):
            content.to_csv(folder / name, index=False)
        else:
            (folder / name).write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


def generate(monkeypatch, folder, out, *argv):
    """Runs the script in this process and returns the document it wrote."""
    monkeypatch.setattr(sys, "argv", [doc.__file__, "--dir", str(folder), "--out", str(out), "--bootstrap", "50", *argv])
    doc.main()
    return out.read_text(encoding="utf-8")


def refused(monkeypatch, capsys, folder, out):
    """Runs the script expecting it to refuse: returns the error message, after checking the exit code and that nothing was written."""
    with pytest.raises(SystemExit) as stop:
        generate(monkeypatch, folder, out)
    assert stop.value.code not in (0, None)
    assert not out.exists()
    return capsys.readouterr().err


def build(folder):
    """The document for the results in `folder`, naming the folder as the default one."""
    return doc.build_document(folder, n_boot=50, shown="data/processed/comparacoes")


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    """The document for a folder with every input, built once for the tests that only read it."""
    return build(write_inputs(tmp_path_factory.mktemp("complete")))


def no_missing_numbers(text):
    """No "nan" written where a number should be."""
    return re.search(r"\bnan\b", text.lower()) is None


def section(text, number):
    """The text of section `number` of the document, from its title to the next section."""
    start = text.index(f"\n## {number}. ")
    end = text.find("\n## ", start + 1)
    return text[start:end if end != -1 else len(text)]


# ----------------------------------------------------------------------------- 1. the TOPSIS judge of the search strategies
def test_judge_weights_are_the_ones_fixed_before_the_results():
    # Quality 2x reliability, 3x time, 5x memory; reliability 2x time, 3x memory; time 2x memory.
    assert [c.name for c in doc.JUDGE_CRITERIA] == ["qualidade do plano", "fiabilidade", "tempo por plano", "memória"]
    assert [c.benefit for c in doc.JUDGE_CRITERIA] == [False, True, False, False]
    ahp = doc.judge_weights()
    assert ahp.weights == pytest.approx([0.482, 0.272, 0.158, 0.088], abs=5e-4)
    assert ahp.consistency_ratio == pytest.approx(0.005, abs=5e-4)


def test_judge_reads_each_criterion_from_its_column():
    table = strategies(("astar", 100.0, 1.0, 0.0, 281.0, 1025.0), ("greedy", 90.0, 2.11, 0.0, 154.0, 210.0))
    matrix = doc.judge_matrix(table)
    assert list(matrix.index) == ["astar", "greedy"]
    assert matrix.loc["astar"].tolist() == [1.0, 100.0, 281.0, 1025.0]   # cost relative to A*, reliability, ms, states stored
    assert matrix.loc["greedy"].tolist() == [2.11, 90.0, 154.0, 210.0]


def test_reliability_is_a_plan_found_without_reaching_the_expansion_limit():
    table = strategies(
        ("astar", 100.0, 1.0, 0.0, 1.0, 1.0),
        ("idastar", 41.0, 1.0, 59.0, 1.0, 1.0),   # out of budget means no plan: only the 41% that finished count
        ("dfbnb", 100.0, 1.0, 28.0, 1.0, 1.0),    # always returns its best plan, but 28% of them hit the limit
        ("lenta", 90.0, 1.0, 0.0, 1.0, 1.0),      # never hits the limit and still has no plan in 10%
    )
    assert doc.judge_matrix(table)["fiabilidade"].tolist() == [100.0, 41.0, 72.0, 90.0]


def test_judge_ranks_a_case_worked_by_hand():
    # AHP weights by hand: each column of the judgments is divided by its sum (61/30, 23/6, 13/2, 11) and the
    # weight of a criterion is the mean of its row.
    w = np.array([
        (30 / 61 + 12 / 23 + 6 / 13 + 5 / 11) / 4,   # quality
        (15 / 61 + 6 / 23 + 4 / 13 + 3 / 11) / 4,    # reliability
        (10 / 61 + 3 / 23 + 2 / 13 + 2 / 11) / 4,    # time
        (6 / 61 + 2 / 23 + 1 / 13 + 1 / 11) / 4,     # memory
    ])
    # Decision matrix (rows astar, greedy, dfbnb) and the norm of each column:
    #   cost relative to A*   1, 2, 2       norm 3
    #   reliability (%)       100, 100, 50  norm 150   (dfbnb: a plan in 100%, the limit in 50%)
    #   time (ms)             30, 20, 60    norm 70
    #   states stored         800, 400, 100 norm 900
    # Vector normalisation: (1/3, 2/3, 3/7, 8/9), (2/3, 2/3, 2/7, 4/9), (2/3, 1/3, 6/7, 1/9).
    # Ideal: 1/3 (cost), 2/3 (benefit), 2/7 (cost), 1/9 (cost). Anti-ideal: 2/3, 1/3, 6/7, 8/9. Times the weights.
    to_ideal = np.array([
        np.sqrt((w[2] / 7) ** 2 + (7 * w[3] / 9) ** 2),                        # astar: slower than greedy, most memory
        np.sqrt((w[0] / 3) ** 2 + (w[3] / 3) ** 2),                            # greedy: twice the cost, 3/9 more memory
        np.sqrt((w[0] / 3) ** 2 + (w[1] / 3) ** 2 + (4 * w[2] / 7) ** 2),      # dfbnb: cost, reliability and time
    ])
    to_anti = np.array([
        np.sqrt((w[0] / 3) ** 2 + (w[1] / 3) ** 2 + (3 * w[2] / 7) ** 2),
        np.sqrt((w[1] / 3) ** 2 + (4 * w[2] / 7) ** 2 + (4 * w[3] / 9) ** 2),
        7 * w[3] / 9,
    ])
    closeness = to_anti / (to_ideal + to_anti)
    assert closeness == pytest.approx([0.731, 0.450, 0.251], abs=1e-3)   # the same sums on a calculator

    ranking = doc.judge_ranking(doc.judge_matrix(strategies(*BY_HAND)))
    assert ranking["proximidade"].tolist() == pytest.approx(closeness)
    assert ranking["posição"].to_dict() == {"astar": 1, "greedy": 2, "dfbnb": 3}


def test_judge_order_depends_on_the_weights():
    # The same case with equal weights (0.25 each), by hand: closeness 0.446 (astar), 0.628 (greedy), 0.512 (dfbnb).
    # A* loses its lead because memory, where it is the worst, weighs as much as the cost of the plan.
    ranking = doc.judge_ranking(doc.judge_matrix(strategies(*BY_HAND)), weights=[1, 1, 1, 1])
    assert ranking["proximidade"].tolist() == pytest.approx([0.446, 0.628, 0.512], abs=1e-3)
    assert ranking["posição"].to_dict() == {"astar": 3, "greedy": 1, "dfbnb": 2}


def test_strategy_that_never_finds_a_plan_is_left_out_of_the_ranking(tmp_path, monkeypatch):
    # With no plan there is no cost to compare (the CSV has an empty cell): TOPSIS cannot place it.
    table = strategies(*BY_HAND, ("idastar", 0.0, float("nan"), 100.0, 9000.0, 10.0))
    matrix = doc.judge_matrix(table)
    ranking = doc.judge_ranking(matrix)
    assert list(ranking.index) == ["astar", "greedy", "dfbnb"]
    assert ranking["proximidade"].tolist() == pytest.approx([0.731, 0.450, 0.251], abs=1e-3)   # as if it was not there

    text = generate(monkeypatch, write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=table), tmp_path / "out.md")
    judge = section(text, 1)
    assert "IDA* não encontrou plano em nenhum problema" in judge and "fica fora da ordenação" in judge
    assert "| IDA* | — | 0,0% |" in judge                                 # in the decision matrix, without a cost
    assert "| 3 | Branch and bound em profundidade | 0,251 |" in judge and "| 4 |" not in judge
    assert no_missing_numbers(text)


# ----------------------------------------------------------------------------- 3. random forest against HistGB: the checks
def test_model_runs_may_differ_only_in_the_model():
    forest, boosting = record(), record(modelo=GRADIENT_BOOSTING, commit="another commit")
    doc.check_model_runs(forest, boosting)   # the model (and the commit) differ: accepted
    with pytest.raises(ValueError, match="partes"):
        doc.check_model_runs(forest, record(modelo=GRADIENT_BOOSTING, partes=2))
    with pytest.raises(ValueError, match="planeador.horizon"):
        doc.check_model_runs(forest, record(modelo=GRADIENT_BOOSTING, planeador={"horizon": 4.0}))
    with pytest.raises(ValueError, match="locais"):
        doc.check_model_runs(forest, record(modelo=GRADIENT_BOOSTING, locais={"min_shared_lanes": 3}))


@pytest.mark.parametrize("part, other", [
    ("cenas", r"C:\dados\outras_cenas.pkl"),                # other scenes
    ("amostras", r"C:\dados\outras_amostras.csv"),          # another training table: the episodes would still be the same
    ("modo", "teste final"),
    ("cenas_de_teste", r"C:\dados\test_scenes.pkl"),
    ("previsao", {"max_distance": 40.0}),                   # the features of the prediction
    ("simulacao", {"replan_interval": 0.5}),
    ("sinais_futuros", {"comparacao_principal": True}),
])
def test_model_runs_are_refused_when_anything_but_the_model_differs(part, other):
    with pytest.raises(ValueError, match=part):
        doc.check_model_runs(record(), record(modelo=GRADIENT_BOOSTING, **{part: other}))


def test_model_runs_must_both_use_the_astar_planner():
    forest = record()
    with pytest.raises(ValueError, match="planeador_usado"):
        doc.check_model_runs(forest, record("topsis", modelo=GRADIENT_BOOSTING))
    with pytest.raises(ValueError, match="search"):
        doc.check_model_runs(forest, record(modelo=GRADIENT_BOOSTING, planeador={"search": "greedy"}))
    with pytest.raises(ValueError, match="search"):   # the same strategy in both, but not A*
        doc.check_model_runs(record(planeador={"search": "greedy"}), record(modelo=GRADIENT_BOOSTING, planeador={"search": "greedy"}))


def test_model_runs_with_the_same_model_are_not_a_comparison():
    with pytest.raises(ValueError, match="mesmo modelo"):
        doc.check_model_runs(record(), record(commit="another commit"))


def test_model_differences_are_paired_on_the_learned_source():
    forest, boosting = episodes(), episodes(learned_jerk=-0.25, collisions={(LEARNED, 3)})
    table = doc.model_differences(forest, boosting, n_boot=200).set_index("measure")
    jerk = table.loc["mean_abs_jerk"]
    assert jerk["first"] == pytest.approx(2.5) and jerk["second"] == pytest.approx(2.25)   # jerk 1, 2, 3, 4 and 0.25 less
    assert jerk["difference"] == pytest.approx(-0.25) and jerk["low"] == pytest.approx(-0.25) and jerk["high"] == pytest.approx(-0.25)
    hits = table.loc["at_fault_collision"]
    assert hits["episodes"] == 4 and hits["first"] == 0.0 and hits["second"] == pytest.approx(25.0)   # one in four: 25%
    assert hits["difference"] == pytest.approx(25.0)


def two_locations(planner="astar", shift=0.0):
    """
    Twenty episodes in each of two locations. `shift` moves the jerk of the learned source up in every episode of one
    location and down in every episode of the other: resampling the two locations gives a mean difference anywhere
    from -shift to +shift, while resampling the forty episodes would keep it near zero (about 0.3 x shift either way).
    """
    table = episodes(planner, where=tuple((f"s{i:02d}", 10, i % 2) for i in range(40)))
    side = np.where(table.location == 0, shift, -shift)
    return table.assign(mean_abs_jerk=table.mean_abs_jerk + side * (table.source == LEARNED))


def test_model_intervals_come_from_resampling_locations_and_not_episodes():
    jerk = doc.model_differences(two_locations(), two_locations(shift=1.0), n_boot=400).set_index("measure").loc["mean_abs_jerk"]
    assert jerk["episodes"] == 40 and jerk["difference"] == pytest.approx(0.0)
    assert jerk["low"] == pytest.approx(-1.0) and jerk["high"] == pytest.approx(1.0)


def test_planner_intervals_come_from_resampling_locations_and_not_episodes(tmp_path):
    folder = write_inputs(tmp_path / "in", only=PLANNERS, astar_rf_csv=two_locations(), topsis_rf_csv=two_locations("topsis", shift=1.0))
    learned = section(build(folder), 2).split("**Previsão: floresta aleatória**")[1].split("**Previsão:")[0]
    jerk = [line for line in learned.splitlines() if line.startswith("| Jerk médio |")]
    assert len(jerk) == 1 and jerk[0].endswith("| 0,00 m/s³ | [−1,00; +1,00] |")
    assert "reamostragem dos 2 locais" in section(build(folder), 2)


def test_model_differences_refuse_results_that_do_not_cover_the_same_episodes():
    forest = episodes()
    with pytest.raises(ValueError, match="mesmos episódios"):
        doc.model_differences(forest, episodes().iloc[1:], n_boot=10)
    moved = episodes().assign(location=lambda d: np.where(d.scenario_id == "c", 0, d.location))
    with pytest.raises(ValueError, match="local"):
        doc.model_differences(forest, moved, n_boot=10)
    with pytest.raises(ValueError, match="repetidos"):
        doc.model_differences(forest, pd.concat([episodes(), episodes().iloc[:1]]), n_boot=10)
    with pytest.raises(ValueError, match="planner"):   # a TOPSIS file given as the second A* run
        doc.model_differences(forest, episodes("topsis"), n_boot=10)


def test_sources_that_do_not_use_the_model_are_compared_between_the_two_runs():
    forest = episodes()
    # The learned source changes with the model and the times change from run to run: neither is a difference here.
    boosting = episodes(learned_jerk=-0.25).assign(mean_planning_ms=250.0, mean_prediction_ms=9.0, max_cycle_ms=700.0)
    same = doc.unchanged_sources(forest, boosting)
    assert list(same.source) == ["nenhuma", "velocidade constante", "futuro real", "futuro real + sinais"]
    assert same.episodes.tolist() == [4, 4, 4, 4] and same.different.tolist() == [0, 0, 0, 0]

    row = boosting.index[(boosting.source == "velocidade constante") & (boosting.scenario_id == "b")][0]
    boosting.loc[row, "progress"] += 0.5
    changed = doc.unchanged_sources(forest, boosting).set_index("source")
    assert changed.different.to_dict() == {"nenhuma": 0, "velocidade constante": 1, "futuro real": 0, "futuro real + sinais": 0}
    assert changed.loc["velocidade constante", "columns"] == "progress"


def test_sources_that_do_not_use_the_model_are_compared_in_every_column_of_the_results():
    # Not only the measures the tables show: a search that hit its limit in one run and not in the other is a difference too.
    forest, boosting = episodes(), episodes(learned_jerk=-0.25)
    row = boosting.index[(boosting.source == "nenhuma") & (boosting.scenario_id == "b")][0]
    boosting.loc[row, "search_limits"] = 1
    changed = doc.unchanged_sources(forest, boosting).set_index("source")
    assert changed.different.to_dict() == {"nenhuma": 1, "velocidade constante": 0, "futuro real": 0, "futuro real + sinais": 0}
    assert changed.loc["nenhuma", "columns"] == "search_limits"


def test_a_value_missing_in_both_runs_is_not_a_difference():
    # A column that is not one of the measures of the tables may have an empty cell: empty in the two files is the same value.
    forest, boosting = episodes(), episodes(learned_jerk=-0.25)
    for table in (forest, boosting):
        table.loc[(table.source == "futuro real") & (table.scenario_id == "c"), "followers_ignored"] = np.nan
    assert doc.unchanged_sources(forest, boosting).different.tolist() == [0, 0, 0, 0]
    boosting.loc[(boosting.source == "futuro real") & (boosting.scenario_id == "c"), "followers_ignored"] = 2.0   # missing in one only
    assert doc.unchanged_sources(forest, boosting).set_index("source").different["futuro real"] == 1


# ----------------------------------------------------------------------------- the document
def test_document_starts_with_the_notice_and_has_the_five_sections(complete):
    first = complete.splitlines()[0]
    assert "scripts/make_comparisons_doc.py" in first and "Não editar à mão" in first
    titles = [line for line in complete.splitlines() if line.startswith("## ")]
    assert [title.split(".")[0] for title in titles] == ["## 1", "## 2", "## 3", "## 4", "## 5"]
    assert "ainda não foi corrida" not in complete and no_missing_numbers(complete)
    assert complete.endswith("\n") and "\r" not in complete


def test_document_ranks_the_strategies_with_the_judge_and_labels_the_sensitivity(complete):
    judge = section(complete, 1)
    assert "0,482" in judge and "0,272" in judge and "0,158" in judge and "0,088" in judge   # weights, decimal comma
    assert "razão de consistência 0,005" in judge
    assert "nos problemas em que a estratégia encontra plano" in judge   # what the mean cost is taken over
    assert "| 1 | A* | 0,731 |" in judge and "| 2 | Gulosa | 0,450 |" in judge
    assert "| 3 | Branch and bound em profundidade | 0,251 |" in judge
    official, sensitivity = judge.split("sensibilidade", 1)
    assert "| 1 | A* | 0,731 |" in official and "não é o resultado oficial" in sensitivity
    # Each alternative under the official judge and under the three variations: position (closeness). The last two
    # columns by hand, as in test_judge_ranks_a_case_worked_by_hand but with the decision matrix normalised column by
    # column to (x - min) / (max - min) and to (x - mean) / standard deviation: with min-max the A* is at the ideal in
    # cost and reliability and at the anti-ideal only in memory, which weighs least, so it gets closer to 1.
    assert "| Estratégia | Juiz oficial (pesos do AHP, vetorial) | Pesos iguais, vetorial | Pesos do AHP, min-max | Pesos do AHP, z-score |" in sensitivity
    assert "| A* | 1 (0,731) | 3 (0,446) | 1 (0,854) | 1 (0,837) |" in sensitivity
    assert "| Gulosa | 2 (0,450) | 1 (0,628) | 2 (0,397) | 2 (0,404) |" in sensitivity
    assert "| Branch and bound em profundidade | 3 (0,251) | 2 (0,512) | 3 (0,133) | 3 (0,149) |" in sensitivity


def test_document_shows_every_measure_of_each_strategy(complete):
    # The table before the judge: each column of estrategias.csv in its place (the inputs give each a value of its own).
    measured = section(complete, 1).split("### O juiz")[0]
    assert ("| Estratégia | Encontra plano | Custo face ao A* (média) | Custo face ao A* (mediana) | Planos ótimos | Mais baratos que o A* "
            "| Estados expandidos (mediana) | Estados guardados (mediana) | Limite atingido | Tempo (ms, mediana) | Tempo (ms, percentil 95) |") in measured
    assert "| A* | 100,0% | 1,00 | 9,90 | 33,0% | 0,0% | 5555 | 800 | 0,0% | 30 | 999 |" in measured
    assert "| Gulosa | 100,0% | 2,00 | 9,90 | 33,0% | 0,0% | 5555 | 400 | 0,0% | 20 | 999 |" in measured
    assert "| Branch and bound em profundidade | 100,0% | 2,00 | 9,90 | 33,0% | 0,0% | 5555 | 100 | 50,0% | 60 | 999 |" in measured
    # What each column is taken over, as compare_search_strategies.py computes it: the cost and the two shares of plans
    # compared with the A* only count the problems the strategy itself solved.
    notes = [line for line in measured.splitlines() if line.startswith("- ")]
    assert "«Planos ótimos» e «Mais baratos que o A*»" in notes[0] and "em que a própria estratégia encontra plano" in notes[0]


def test_document_counts_each_weighted_astar_weight_as_an_alternative(tmp_path):
    table = strategies(*BY_HAND, ("weighted_astar w=1.5", 100.0, 1.2, 0.0, 25.0, 600.0), ("weighted_astar w=2", 100.0, 1.5, 0.0, 22.0, 500.0))
    judge = section(build(write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=table)), 1)
    assert "A* com peso, w = 1,5 |" in judge and "A* com peso, w = 2 |" in judge
    ranked = [line for line in judge.split("sensibilidade")[0].splitlines() if line.startswith(("| 1 |", "| 2 |", "| 3 |", "| 4 |", "| 5 |"))]
    assert len(ranked) == 5
    assert sum("A* com peso" in line for line in ranked) == 2


def test_judge_says_when_two_positions_are_tied_at_the_precision_shown(tmp_path, complete):
    # A fourth alternative equal to the A* but for a hundredth of a millisecond: the same closeness to three decimals.
    table = strategies(*BY_HAND, ("weighted_astar w=2", 100.0, 1.0, 0.0, 30.01, 800.0))
    judge = section(build(write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=table)), 1)
    assert "As posições 1 e 2 diferem em menos de 0,001" in judge
    assert "diferem em menos de 0,001" not in section(complete, 1)         # 0,731, 0,450 and 0,251: no tie to report


def test_official_is_said_to_be_the_judge_and_not_the_strategy_the_planner_uses(complete):
    judge = section(complete, 1)
    assert "resultado oficial desta comparação" in judge
    assert "por omissão é `astar` (`PlannerConfig.search`)" in judge       # whatever the judge puts first


def test_reliability_is_said_to_be_exact_only_for_speed_only_searches(complete):
    judge = section(complete, 1)
    assert "o A* tem 100% por construção" in judge                         # both percentages are over the problems A* solved
    assert "desvio lateral" in judge and "limite superior" in judge


def test_a_single_strategy_is_shown_but_not_ranked(tmp_path):
    # With one alternative there is nothing to order (and the others may have been left out for lack of a plan).
    table = strategies(BY_HAND[0], ("idastar", 0.0, float("nan"), 100.0, 9000.0, 10.0))
    judge = section(build(write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=table)), 1)
    assert "| A* | 1,00 | 100,0% | 30 | 800 |" in judge                    # the decision matrix is still there
    assert "pelo menos duas estratégias" in judge and "| Posição |" not in judge and "sensibilidade" not in judge
    assert no_missing_numbers(judge)


def test_no_strategy_with_a_plan_leaves_the_ranking_out(tmp_path):
    table = strategies(("idastar", 0.0, float("nan"), 100.0, 9000.0, 10.0))
    judge = section(build(write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=table)), 1)
    assert "IDA* não encontrou plano em nenhum problema" in judge
    assert "pelo menos duas estratégias" in judge and "| Posição |" not in judge


def test_document_compares_the_planners_per_prediction_source(complete):
    planners = section(complete, 2)
    for source in ("nenhuma", "velocidade constante", "floresta aleatória", "futuro real"):
        assert f"**Previsão: {source}** (4 episódios)" in planners
    learned = planners.split("**Previsão: floresta aleatória**")[1].split("**Previsão:")[0]
    # One collision more in four episodes with TOPSIS; jerk 2.5 against 3.0 in every episode.
    assert "| Colisões por culpa do planeador | 0,00 | 25,00 | +25,00 pp |" in learned
    assert "| Jerk médio | 2,50 | 3,00 | **+0,50 m/s³** | [+0,50; +0,50] |" in learned
    # The slower planner collides less because it travels less: distance and time right below the collisions.
    rows = [line.split("|")[1].strip() for line in learned.splitlines() if line.startswith("| ")]
    assert rows.index("Distância percorrida") < 6 and rows.index("Tempo simulado") < 6
    assert "anda menos colide menos" in planners
    # The A* is the cheapest in the graph of merged states, not among every sequence of actions (the planner's own document says so).
    assert "no grafo de estados fundidos" in planners and "entre todas as sequências de ações" not in planners


def test_planner_comparison_sets_the_analysis_with_future_signals_apart(complete):
    # evaluate_closed_loop.py keeps this fifth source out of its main comparison (the .json of the run says which it is).
    main, apart = section(complete, 2).split("**Previsão: futuro real + sinais**")
    assert "fora da comparação principal" in apart.split("| Medida |")[0].lower()
    assert "fora da comparação principal" not in main.lower()


def test_document_says_which_numbers_are_development_ones(complete):
    for comparison in (2, 3):                                              # the mode each pair of runs recorded
        assert "**Números de desenvolvimento**" in section(complete, comparison)
    for comparison in (1, 4):                                              # these two scripts take no final-test scenes
        assert "cenas de desenvolvimento" in section(complete, comparison)


def test_document_says_when_the_numbers_are_those_of_the_final_test(tmp_path):
    final = {"modo": "teste final", "cenas_de_teste": "D:/teste/test_scenes.pkl", "partes": 1}
    folder = write_inputs(
        tmp_path / "in", only=(*PLANNERS, *MODELS), astar_rf_json=record("astar", **final), topsis_rf_json=record("topsis", **final),
        astar_histgb_json=record("astar", modelo=GRADIENT_BOOSTING, **final),
    )
    text = build(folder)
    for comparison in (2, 3):
        assert "**Números do teste final**" in section(text, comparison) and "Números de desenvolvimento" not in section(text, comparison)
    commands = [line for line in section(text, 5).splitlines() if line.startswith("python scripts/evaluate_closed_loop.py")]
    assert all("--test-scenes test_scenes.pkl " in command and "--splits" not in command for command in commands)


def test_intervals_come_with_the_number_of_locations_in_the_results(complete):
    for comparison in (2, 3):                                              # four episodes in three locations
        assert "reamostragem dos 3 locais" in section(complete, comparison)


def test_planning_time_comes_with_the_warning_that_it_depends_on_the_machine(complete):
    for comparison in (2, 3):
        assert "depende do computador" in section(complete, comparison)


def test_document_labels_the_learned_source_from_the_model_of_each_run(complete):
    models = section(complete, 3)
    assert "| Medida | Floresta aleatória | Gradient boosting (HistGB) |" in models
    assert "| Jerk médio | 2,50 | 2,25 | **−0,25 m/s³** | [−0,25; −0,25] |" in models
    # The three sources that do not use the model (and the oracle with future signals) are the same in both runs.
    assert "| nenhuma | 4 | 0 |" in models and "| futuro real + sinais | 4 | 0 |" in models
    assert "iguais nas duas execuções" in models and "ATENÇÃO" not in models


def test_model_comparison_says_the_hyperparameters_each_model_ran_with(complete):
    models = section(complete, 3)
    assert "Floresta aleatória: os do modelo, por omissão." in models      # nothing given in --model-params
    assert "Gradient boosting (HistGB): `max_iter=300`." in models         # the ones the .json of that run holds


def test_runs_of_different_commits_are_compared_and_the_document_says_so(tmp_path, complete):
    # The commit is not an option of the run: two runs that differ only in it are a valid pair, and the reader is told.
    other = "89abcdef0123456789abcdef0123456789abcdef"
    folder = write_inputs(tmp_path / "in", only=(*PLANNERS, *MODELS), topsis_rf_json=record("topsis", commit=other),
                          astar_histgb_json=record("astar", modelo=GRADIENT_BOOSTING, commit=other))
    text = build(folder)
    for comparison in (2, 3):
        note = [line for line in section(text, comparison).splitlines() if "não são do mesmo commit" in line]
        assert len(note) == 1 and "`0123456`" in note[0] and "`89abcde`" in note[0]
        assert "| Medida |" in section(text, comparison)                    # compared all the same
        assert "não são do mesmo commit" not in section(complete, comparison)


def test_document_says_when_the_sources_that_do_not_use_the_model_differ(tmp_path):
    boosting = episodes("astar", learned_jerk=-0.25)
    boosting.loc[(boosting.source == "nenhuma") & (boosting.scenario_id == "b"), "hard_brake_steps"] = 7
    models = section(build(write_inputs(tmp_path / "in", only=MODELS, astar_histgb_csv=boosting)), 3)
    assert "| nenhuma | 4 | 1 | `hard_brake_steps` |" in models and "| velocidade constante | 4 | 0 |" in models
    assert "ATENÇÃO" in models and "iguais nas duas execuções" not in models


def test_document_has_a_table_of_profiles_for_each_planner(complete):
    astar, topsis = section(complete, 4).split("pesos_topsis.csv", 1)
    # Hard-brake steps 0, 1, 2, 3 and jerk 1, 2, 3, 4 with the first profile, half that jerk with the second.
    assert "| base | 4 | 0,0% | 0,0% | 1,50 | 0,50 | 2,50 |" in astar and "| conforto x3 | 4 | 0,0% | 0,0% | 1,50 | 0,50 | 1,25 |" in astar
    assert "| pressa x3 | 4 |" in topsis and "| normalização vetorial | 4 |" in topsis and "| conforto x3 |" not in topsis


def test_weight_results_table_gives_every_measure_of_a_profile(tmp_path):
    # With the first profile: a collision in one episode of four, a follower hit in two, a plan without solution in three,
    # progress 1.0, 1.05, 1.15 and 1.5 times the real driver's and one slow cycle. Medians where the script takes medians.
    table = weight_results()
    base = table.index[table.profile == "base"]
    table.loc[base[:1], "at_fault_collision"] = True
    table.loc[base[:2], "other_collision"] = True
    table.loc[base[:3], "infeasible_plans"] = 1
    table.loc[base, "progress"] = [60.0, 63.0, 69.0, 90.0]
    table.loc[base, "mean_expanded"] = [100.0, 200.0, 300.0, 801.0]
    table.loc[base, "ms_per_cycle"] = [100.0, 100.0, 100.0, 500.0]
    astar = section(build(write_inputs(tmp_path / "in", only=("pesos_astar.csv",), pesos_astar_csv=table)), 4)
    # episodes | at fault | follower | hard-brake steps (0, 1, 2, 3) | acceleration | jerk (1, 2, 3, 4) | progress (median) |
    # plans without solution | states expanded (mean) | ms per cycle (median)
    assert "| base | 4 | 25,0% | 50,0% | 1,50 | 0,50 | 2,50 | 1,10 | 0,75 | 350 | 100 |" in astar
    assert "| conforto x3 | 4 | 0,0% | 0,0% | 1,50 | 0,50 | 1,25 |" in astar   # the other profile keeps its own episodes


def test_weight_results_with_a_json_say_what_each_profile_is_and_which_model_drove(tmp_path):
    folder = write_inputs(
        tmp_path / "in", only=WEIGHTS, pesos_astar_json=weights_record("astar", modelo=GRADIENT_BOOSTING),
        pesos_topsis_json=weights_record("topsis", TOPSIS_PROFILES),
    )
    astar, topsis = section(build(folder), 4).split("pesos_topsis.csv", 1)
    # The cost weights of each A* profile: the second one has three times the weights of the acceleration and of the jerk.
    assert "| Perfil | `weight_progress` | `weight_acceleration` | `weight_jerk` | `weight_overspeed` |" in astar
    assert "| base | 1 | 0,3 | 0,1 | 2 |" in astar and "| conforto x3 | 1 | 0,9 | 0,3 | 2 |" in astar
    assert "Fonte de previsão: gradient boosting (HistGB)." in astar       # the learned source gets the name of the model
    # The weights of the four criteria of each TOPSIS profile, and the two options a profile may change. Progress
    # three times heavier: 0.209 x 3 over the new sum (1.418) is 0.442, and the others shrink by the same sum.
    assert "| Perfil | Segurança | Progresso | Conforto | Suavidade | Normalização | Medida de progresso |" in topsis
    assert "| base | 0,572 | 0,209 | 0,109 | 0,109 | `min-max` | `distance` |" in topsis
    assert "| pressa x3 | 0,403 | 0,442 | 0,077 | 0,077 | `min-max` | `distance` |" in topsis
    assert "| normalização vetorial | 0,572 | 0,209 | 0,109 | 0,109 | `vector` | `distance` |" in topsis
    assert "Fonte de previsão: floresta aleatória." in topsis and "Sem `pesos_topsis.json`" not in topsis


def test_weight_results_without_a_json_keep_the_name_the_file_gives_the_learned_source(complete):
    astar = section(complete, 4).split("pesos_topsis.csv", 1)[0]
    assert "Fonte de previsão: floresta aleatória." in astar and "Sem `pesos_astar.json`, não se sabe que modelo" in astar
    assert "`weight_jerk`" not in astar                                    # nothing recorded about the profiles
    left_out = [line for line in section(complete, 5).splitlines() if line.startswith("Fora da tabela")]
    assert len(left_out) == 1 and "`pesos_astar` e `pesos_topsis`" in left_out[0] and "astar_rf" not in left_out[0]


def test_configuration_includes_the_weight_runs_that_have_a_json(tmp_path):
    # The weights run drove one scene less than the others: its counts are its own.
    folder = write_inputs(tmp_path / "in", pesos_astar_json=weights_record("astar", modelo=GRADIENT_BOOSTING, partes=3),
                          pesos_astar_csv=weight_results()[lambda d: d.scenario_id != "c"])
    setup = section(build(folder), 5)
    assert "|  | `astar_rf` | `topsis_rf` | `astar_histgb` | `pesos_astar` |" in setup
    assert "| Planeador | A* | TOPSIS | A* | A* |" in setup
    assert ("| Modelo de previsão | floresta aleatória | floresta aleatória | gradient boosting (HistGB) "
            "| gradient boosting (HistGB) |") in setup
    assert "| Partes da validação cruzada | 5 | 5 | 5 | 3 |" in setup
    assert "| Cenas com episódios | 3 | 3 | 3 | 2 |" in setup and "| Episódios por fonte | 4 | 4 | 4 | 3 |" in setup
    assert "| Commit | `0123456` | `0123456` | `0123456` | `fedcba9` |" in setup
    assert "| Modo | " in setup and setup.split("| Modo | ")[1].splitlines()[0].endswith("| não gravado |")   # the weights .json has no mode
    left_out = [line for line in setup.splitlines() if line.startswith("Fora da tabela")]
    assert len(left_out) == 1 and "`pesos_topsis`" in left_out[0] and "`pesos_astar`" not in left_out[0]
    # The command of the run with a .json says its model, splits and profiles; the other one is the command it is asked for with.
    assert ("python scripts/compare_planner_weights.py --model gradient_boosting --model-params '{\"max_iter\": 300}' --splits 3 "
            "--profiles base 'conforto x3' --out data/processed/comparacoes/pesos_astar.csv") in setup
    assert "python scripts/compare_planner_weights.py --planner topsis --out data/processed/comparacoes/pesos_topsis.csv" in setup


def test_document_gives_the_configuration_of_each_run_from_its_json(tmp_path):
    six_seconds = {"simulacao": {"duration": 6.0}}
    folder = write_inputs(
        tmp_path / "in", astar_rf_json=record("astar", **six_seconds), topsis_rf_json=record("topsis", **six_seconds),
        astar_histgb_json=record("astar", modelo=GRADIENT_BOOSTING, **six_seconds),
    )
    setup = section(build(folder), 5)
    assert "| Planeador | A* | TOPSIS | A* |" in setup
    assert "segurança 0,572, progresso 0,209, conforto 0,109, suavidade 0,109" in setup   # the weights the TOPSIS run recorded
    assert "| Modelo de previsão | floresta aleatória | floresta aleatória | gradient boosting (HistGB) |" in setup
    assert "max_iter=300" in setup                                     # the hyperparameters the .json holds
    assert "| Partes da validação cruzada | 5 | 5 | 5 |" in setup
    assert "| Cenas com episódios | 3 | 3 | 3 |" in setup and "| Locais dessas cenas | 3 | 3 | 3 |" in setup
    assert "| Episódios por fonte | 4 | 4 | 4 |" in setup
    assert "0123456" in setup and "planning_scenes.pkl" in setup
    assert "C:" not in setup and "\\" not in setup                     # no paths of the computer where it ran
    commands = [line for line in setup.splitlines() if line.startswith("python scripts/evaluate_closed_loop.py")]
    assert len(commands) == 3 and all("--duration 6 " in command and "--splits 5 " in command for command in commands)
    assert "--planner topsis" in commands[1] and commands[1].endswith("--out data/processed/comparacoes/topsis_rf.csv")
    assert "--model gradient_boosting --model-params '{\"max_iter\": 300}'" in commands[2]
    assert "--planner" not in commands[2] and "--model" not in commands[0]
    assert "python scripts/compare_search_strategies.py" in setup and "python scripts/compare_planner_weights.py" in setup
    # What a rebuilt command carries, said as it is: the splits always, the model and the files only when they are not the default ones.
    assert "levam sempre as partes (`--splits`)" in setup
    assert "`random_forest`, `planning_scenes.pkl` e `planning_samples.csv`" in setup


def test_command_of_a_run_with_the_default_files_leaves_them_to_the_script(monkeypatch):
    # The recorded scenes are the default ones, so the command names none: the real script goes for its own default file.
    command = doc.evaluation_command("astar_rf", record(), "x")
    assert "--scenes" not in command and "--samples" not in command
    stops_when_it_loads_the_scenes(monkeypatch, evaluation, command, scenes="planning_scenes.pkl")


@pytest.mark.parametrize("script", [evaluation, weights])
def test_defaults_the_document_goes_by_are_the_ones_of_the_real_scripts(monkeypatch, script):
    # The model and the files are left out of a rebuilt command when they are the default ones, and the check with the real
    # future uses the default limit of the evaluation: if one of the scripts changes a default, this has to be noticed.
    parsed = []
    parse = argparse.ArgumentParser.parse_args
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda parser, *given: parsed.append(parse(parser, *given)) or parsed[-1])
    stops_when_it_loads_the_scenes(monkeypatch, script, "python script.py", scenes="planning_scenes.pkl")
    options = parsed[0]
    assert options.model == doc.DEFAULT_MODEL
    assert Path(options.scenes).name == doc.DEFAULT_FILES["cenas"] and Path(options.samples).name == doc.DEFAULT_FILES["amostras"]
    if script is evaluation:
        assert options.max_oracle_rate == doc.DEFAULT_MAX_ORACLE_RATE


def recorded_with_other_options():
    """The .json of a TOPSIS run in which one option of each kind is not the default."""
    return record(
        "topsis", partes=3, cenas=OTHER_SCENES, simulacao={"duration": 6.0}, planeador={"max_expansions": 20000},
        previsao={"max_distance": 40.0}, locais={"min_shared_lanes": 3},
        planeador_usado={"topsis": {**asdict(TopsisPlannerConfig()), "switch_every": 2, "weights": [0.4, 0.3, 0.2, 0.1]}},
    )


def test_command_of_a_run_carries_the_recorded_options_that_are_not_the_defaults():
    command = doc.evaluation_command("topsis_rf", recorded_with_other_options(), "data/processed/comparacoes")
    assert command == (
        "python scripts/evaluate_closed_loop.py --planner topsis --scenes cenas_novas.pkl --splits 3 --max-expansions 20000 "
        "--duration 6 --feature-max-distance 40 --location-min-shared-lanes 3 --topsis-switch-every 2 "
        "--topsis-weights 0.4 0.3 0.2 0.1 --out data/processed/comparacoes/topsis_rf.csv"
    )
    # A run with the defaults needs none of them, and one without a .json gets the command it is asked for with.
    assert doc.evaluation_command("astar_rf", record(), "x") == "python scripts/evaluate_closed_loop.py --splits 5 --out x/astar_rf.csv"
    # The boosting run is asked for with its hyperparameters: pasted as it is, the command stops instead of running with the defaults.
    assert doc.evaluation_command("astar_histgb", None, "x") == (
        "python scripts/evaluate_closed_loop.py --model gradient_boosting --model-params '{...}' --out x/astar_histgb.csv")


def recorded_with_other_judgments():
    """The .json of a TOPSIS run with its own AHP comparisons (progress as important as safety) in place of the default ones."""
    judgments = [[1, 1, 5, 5], [1, 1, 2, 2], [1 / 5, 1 / 2, 1, 1], [1 / 5, 1 / 2, 1, 1]]
    return record("topsis", cenas=OTHER_SCENES,
                  planeador_usado={"topsis": {**asdict(TopsisPlannerConfig()), "judgments": judgments}})


def test_command_of_a_run_keeps_every_digit_of_a_recorded_number():
    weights = [0.4032843, 0.4424531, 0.0771313, 0.0771313]
    recorded = record("topsis", planeador={"lateral_margin": 0.0123456789},
                      planeador_usado={"topsis": {**asdict(TopsisPlannerConfig()), "weights": weights}})
    command = doc.evaluation_command("topsis_rf", recorded, "x")
    assert "--lateral-margin 0.0123456789 " in command
    assert "--topsis-weights 0.4032843 0.4424531 0.0771313 0.0771313 " in command


def test_command_of_the_document_says_the_resamplings_it_was_made_with(tmp_path):
    folder = write_inputs(tmp_path / "in", only=STRATEGIES)
    assert "python scripts/make_comparisons_doc.py --bootstrap 50\n" in build(folder)                       # build() asks for 50
    default = doc.build_document(folder, shown="data/processed/comparacoes")
    assert "python scripts/make_comparisons_doc.py\n" in default           # the default number of resamplings is not written


class Loaded(Exception):
    """Raised in place of reading the scenes: the script under test got as far as that, so it accepted its command line."""


def stops_when_it_loads_the_scenes(monkeypatch, script, command, scenes="cenas_novas.pkl"):
    """Runs main() of a real script with a command of the document; the scenes it asks for (`scenes`) are not read."""
    def load(path):
        raise Loaded(path)

    monkeypatch.setattr(script, "load_scene_logs", load)
    monkeypatch.setattr(sys, "argv", shlex.split(command)[1:])
    with pytest.raises(Loaded, match=scenes):
        script.main()


@pytest.mark.parametrize("recorded, said", [
    (recorded_with_other_options, "--topsis-weights 0.4 0.3 0.2 0.1"),
    (recorded_with_other_judgments, "--topsis-judgments '[[1, 1, 5, 5]"),
])
def test_command_of_a_run_is_one_evaluate_closed_loop_accepts(monkeypatch, recorded, said):
    # The options written in the document have to exist: the real script reads them and only stops when it goes for the scenes.
    command = doc.evaluation_command("topsis_rf", recorded(), "data/processed/comparacoes")
    assert said in command
    stops_when_it_loads_the_scenes(monkeypatch, evaluation, command)


def test_command_that_asks_for_the_boosting_run_stops_until_it_gets_the_hyperparameters(monkeypatch, capsys):
    # Pasted as the document writes it for a run that was not made yet: an error, not a run with the default hyperparameters.
    monkeypatch.setattr(sys, "argv", shlex.split(doc.evaluation_command("astar_histgb", None, "x"))[1:])
    with pytest.raises(SystemExit) as stop:
        evaluation.main()
    assert stop.value.code not in (0, None) and "--model-params" in capsys.readouterr().err


# The hyperparameters fixed for the boosting run: whole numbers and decimals, which scikit-learn tells apart.
FIXED_BOOSTING = {"model_type": "gradient_boosting", "learning_rate": 0.05, "max_iter": 100, "max_depth": 8,
                  "min_samples_leaf": 20, "l2_regularization": 0.0}


def test_command_of_a_run_gives_back_the_hyperparameters_its_json_holds(monkeypatch):
    command = doc.evaluation_command("astar_histgb", record(modelo=FIXED_BOOSTING, cenas=OTHER_SCENES), "x")
    stops_when_it_loads_the_scenes(monkeypatch, evaluation, command)       # the real script takes these names for this model
    arguments = shlex.split(command)
    given = evaluation.parse_model_params(arguments[arguments.index("--model-params") + 1])
    assert {"model_type": arguments[arguments.index("--model") + 1], **given} == FIXED_BOOSTING
    assert [type(value) for value in given.values()] == [float, int, int, int, float]


@pytest.mark.parametrize("name, planner, profiles", [
    ("pesos_astar", "astar", ("base", "conforto x3", "sem conforto")),
    ("pesos_topsis", "topsis", ("base", "pressa x3", "normalização z-score", "progresso por défice")),
])
def test_command_of_a_weights_run_is_one_compare_planner_weights_accepts(monkeypatch, name, planner, profiles):
    recorded = weights_record(planner, profiles, modelo=FIXED_BOOSTING, partes=3, cenas=OTHER_SCENES,
                              locais={**LOCATION_DEFAULTS, "min_shared_lanes": 3}, fontes=["velocidade constante", LEARNED])
    command = doc.weights_command(name, recorded, "data/processed/comparacoes")
    for said in ("--model gradient_boosting --model-params '{", "--scenes cenas_novas.pkl", "--splits 3", "--location-min-shared-lanes 3",
                 "--profiles base ", "--sources 'velocidade constante' 'floresta aleatória'", f"--out data/processed/comparacoes/{name}.csv"):
        assert said in command
    assert ("--planner topsis" in command) == (planner == "topsis")
    stops_when_it_loads_the_scenes(monkeypatch, weights, command)
    # And the command a weights run is asked for with, when it has no .json: it goes for the default scenes.
    stops_when_it_loads_the_scenes(monkeypatch, weights, doc.weights_command(name, None, "x"), scenes="planning_scenes.pkl")


# ----------------------------------------------------------------------------- refusals
def test_refuses_planner_runs_with_different_options(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=PLANNERS, topsis_rf_json=record("topsis", partes=2))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_rf" in message and "topsis_rf" in message and "opções diferentes (partes)" in message


def test_refuses_planner_runs_with_missing_episodes(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=PLANNERS, topsis_rf_csv=episodes("topsis").iloc[:-1])
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_rf" in message and "topsis_rf" in message and "mesmos episódios" in message


def test_refuses_model_runs_with_different_options(tmp_path, monkeypatch, capsys):
    other = record("astar", modelo=GRADIENT_BOOSTING, simulacao={"duration": 6.0})
    folder = write_inputs(tmp_path / "in", only=MODELS, astar_histgb_json=other)
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_rf" in message and "astar_histgb" in message and "simulacao.duration" in message


def test_refuses_model_runs_with_different_episodes(tmp_path, monkeypatch, capsys):
    other = episodes("astar").assign(start_step=lambda d: np.where(d.scenario_id == "c", 20, d.start_step))
    folder = write_inputs(tmp_path / "in", only=MODELS, astar_histgb_csv=other)
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_rf" in message and "astar_histgb" in message and "mesmos episódios" in message


def test_refuses_weight_profiles_that_do_not_cover_the_same_episodes(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=WEIGHTS, pesos_astar_csv=weight_results().iloc[:-1])
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "pesos_astar.csv" in message and "mesmos episódios" in message


def test_refuses_weight_results_with_an_episode_twice_in_a_profile(tmp_path, monkeypatch, capsys):
    twice = pd.concat([weight_results(), weight_results().iloc[:1]], ignore_index=True)
    folder = write_inputs(tmp_path / "in", only=WEIGHTS, pesos_astar_csv=twice)
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "pesos_astar.csv" in message and "repetidos" in message


@pytest.mark.parametrize("name, content", [
    ("estrategias.csv", ""),                        # an empty file
    ("astar_rf.json", '{"modo": "desenvolv'),       # a record cut short
    ("pesos_astar.json", "[1, 2]"),                 # JSON, but not the record of a run
])
def test_refuses_a_file_it_cannot_read_and_says_which(tmp_path, monkeypatch, capsys, name, content):
    folder = write_inputs(tmp_path / "in")
    (folder / name).write_text(content, encoding="utf-8")
    assert f"`{name}`" in refused(monkeypatch, capsys, folder, tmp_path / "out.md")


def test_refuses_weight_results_of_the_other_planner(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=WEIGHTS, pesos_topsis_csv=weight_results(planner="astar"))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "pesos_topsis.csv" in message and "planner" in message


def test_refuses_weight_results_without_the_planner_column_as_topsis_results(tmp_path, monkeypatch, capsys):
    # The version of compare_planner_weights.py that writes no planner column only runs the A*.
    folder = write_inputs(tmp_path / "in", only=WEIGHTS, pesos_topsis_csv=weight_results(TOPSIS_PROFILES))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "pesos_topsis.csv" in message and "planner" in message


@pytest.mark.parametrize("file, written, said", [
    ("pesos_topsis_json", lambda: weights_record("astar", TOPSIS_PROFILES[:2]), "planeador"),      # the record of an A* run
    ("pesos_astar_json", lambda: weights_record("astar", ("base", "pressa x3")), "perfis"),            # other profiles
    ("pesos_astar_json", lambda: weights_record("astar", fontes=["velocidade constante"]), "fontes"),  # another source
])
def test_refuses_a_weights_json_that_is_not_the_record_of_those_results(tmp_path, monkeypatch, capsys, file, written, said):
    folder = write_inputs(tmp_path / "in", only=WEIGHTS, **{file: written()})
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert file.replace("_json", ".json") in message and said in message


def test_refuses_a_json_that_is_not_of_the_run_its_name_says(tmp_path, monkeypatch, capsys):
    # The record of the A* run saved as the record of the TOPSIS run: the document would describe the wrong planner.
    folder = write_inputs(tmp_path / "in", only=PLANNERS, topsis_rf_json=record("astar"))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "topsis_rf.json" in message and "planeador" in message


def test_refuses_a_model_run_whose_model_is_not_the_one_its_name_says(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=MODELS, astar_histgb_json=record("astar", modelo={"model_type": "knn"}))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_histgb.json" in message and "modelo" in message and "knn" in message


def test_refuses_a_run_whose_results_are_not_those_of_the_evaluation(tmp_path, monkeypatch, capsys):
    # A run on its own (nothing to pair it with) is still read for the configuration section.
    other = pd.DataFrame({"a": [1], "b": [2]})
    folder = write_inputs(tmp_path / "in", only=("astar_histgb.json",), astar_histgb_csv=other)
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_histgb.csv" in message and "colunas" in message


def test_refuses_results_of_another_planner_than_the_one_the_file_is_named_for(tmp_path, monkeypatch, capsys):
    # A run on its own, so nothing pairs it: its .json says A*, but the episodes in the .csv were driven by the TOPSIS planner.
    folder = write_inputs(tmp_path / "in", only=("astar_histgb.json",), astar_histgb_csv=episodes("topsis"))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_histgb.csv" in message and "coluna planner" in message and "topsis" in message


def test_refuses_a_run_record_without_the_settings_of_the_run(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=PLANNERS, astar_rf_json=record("astar", planeador=None))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_rf.json" in message and "planeador" in message


def test_refuses_a_folder_that_does_not_exist(tmp_path, monkeypatch, capsys):
    # A mistyped --dir must not replace the document with one that says nothing was run.
    message = refused(monkeypatch, capsys, tmp_path / "pasta_errada", tmp_path / "out.md")
    assert "pasta_errada" in message and "não existe" in message


def test_default_folder_not_there_yet_is_a_document_that_says_nothing_was_run(tmp_path, monkeypatch):
    # Before the first comparison is run the default folder does not exist: that is a missing input, not a mistyped option.
    monkeypatch.setattr(doc, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [doc.__file__])
    doc.main()
    text = (tmp_path / "docs" / "comparacoes.md").read_text(encoding="utf-8")
    assert all("ainda não foi corrida" in section(text, number) for number in (1, 2, 3, 4))


def colliding_with_the_real_future(planner="astar", **more):
    """Results in which the planner, knowing the real future and the signals, is at fault in one episode of four (25%)."""
    return episodes(planner, collisions={("futuro real + sinais", 0)}, **more)


def test_refuses_an_astar_run_that_failed_its_own_check_with_the_real_future(tmp_path, monkeypatch, capsys):
    # evaluate_closed_loop.py writes the results before it stops with "VERIFICAÇÃO FALHADA": the files of a failed run are there.
    folder = write_inputs(tmp_path / "in", only=("astar_histgb.json",), astar_histgb_csv=colliding_with_the_real_future())
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "astar_histgb.csv" in message and "futuro real + sinais" in message and "25,0%" in message and "--max-oracle-rate" in message


def test_limit_of_the_check_with_the_real_future_is_an_option(tmp_path, monkeypatch):
    # The limit the run was made with is not in its .json: whoever raised it there gives it here too.
    folder = write_inputs(tmp_path / "in", only=("astar_histgb.json",), astar_histgb_csv=colliding_with_the_real_future())
    text = generate(monkeypatch, folder, tmp_path / "out.md", "--max-oracle-rate", "0.25")   # 25% is not above 25%
    setup = section(text, 5)
    assert "| Colisões com o futuro real e os sinais | 25,0% |" in setup
    assert f"--dir {folder.as_posix()} --bootstrap 50 --max-oracle-rate 0.25\n" in setup


def test_topsis_run_is_not_held_to_the_check_with_the_real_future(tmp_path):
    # For the TOPSIS planner that rate is a result about the planner (evaluate_closed_loop.py reports it and goes on).
    folder = write_inputs(tmp_path / "in", only=("topsis_rf.json",), topsis_rf_csv=colliding_with_the_real_future("topsis"))
    assert "| Colisões com o futuro real e os sinais | 25,0% |" in section(build(folder), 5)


def test_configuration_says_which_checks_of_a_run_the_document_cannot_see(complete):
    setup = section(complete, 5)
    assert "| Colisões com o futuro real e os sinais | 0,0% | 0,0% | 0,0% |" in setup
    assert "não regista se as verificações automáticas" in setup and "condutor real" in setup
    assert "`--max-scenes`, `--workers`, `--bootstrap` e `--max-oracle-rate` não ficam gravados" in setup


@pytest.mark.parametrize("name, results, column", [
    ("astar_histgb.csv", lambda: episodes("astar", learned_jerk=-0.25), "mean_abs_jerk"),
    ("pesos_astar.csv", weight_results, "mean_expanded"),
])
def test_refuses_results_with_an_empty_cell_in_a_measure(tmp_path, monkeypatch, capsys, name, results, column):
    # A row cut short or edited by hand: the means would be taken over fewer episodes than the document says.
    table = results()
    table.loc[table.index[-1], column] = np.nan
    folder = write_inputs(tmp_path / "in", **{name.replace(".csv", "_csv"): table})
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert f"`{name}`" in message and column in message and "vazi" in message


def test_refuses_a_table_with_the_same_strategy_twice(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=strategies(*BY_HAND, BY_HAND[0]))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "estrategias.csv" in message and "repetidas" in message and "astar" in message


def test_refuses_a_table_of_strategies_without_the_columns_of_the_judge(tmp_path, monkeypatch, capsys):
    folder = write_inputs(tmp_path / "in", only=STRATEGIES, estrategias_csv=strategies(*BY_HAND).drop(columns="limite atingido (%)"))
    message = refused(monkeypatch, capsys, folder, tmp_path / "out.md")
    assert "estrategias.csv" in message and "limite atingido (%)" in message


def test_a_refusal_leaves_the_existing_document_as_it_was(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.md"
    before = generate(monkeypatch, write_inputs(tmp_path / "good", only=STRATEGIES), out)
    folder = write_inputs(tmp_path / "bad", only=PLANNERS, topsis_rf_json=record("topsis", partes=2))
    with pytest.raises(SystemExit) as stop:
        generate(monkeypatch, folder, out)
    assert stop.value.code not in (0, None) and "partes" in capsys.readouterr().err
    assert "| 1 | A* | 0,731 |" in before and out.read_text(encoding="utf-8") == before


def test_script_exits_with_an_error_and_a_readable_message(tmp_path):
    # The real command, in its own process: what the user sees when a pair cannot be compared.
    folder = write_inputs(tmp_path / "in", only=PLANNERS, topsis_rf_csv=episodes("topsis").iloc[:-1])
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    env.pop("PYTHONUTF8", None)   # the script has to write its message in UTF-8 by itself: here it is read as UTF-8
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_comparisons_doc.py"), "--dir", str(folder), "--out", str(tmp_path / "out.md")],
        cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=300,
    )
    assert done.returncode != 0 and not (tmp_path / "out.md").exists()
    assert "os dois resultados não cobrem os mesmos episódios" in done.stderr


# ----------------------------------------------------------------------------- missing inputs
@pytest.mark.parametrize("missing, not_run, still_there", [
    ("estrategias.csv", [1], [2, 3, 4]),
    ("astar_rf.csv", [2, 3], [1, 4]),
    ("astar_rf.json", [2, 3], [1, 4]),
    ("topsis_rf.csv", [2], [1, 3, 4]),
    ("topsis_rf.json", [2], [1, 3, 4]),
    ("astar_histgb.csv", [3], [1, 2, 4]),
    ("astar_histgb.json", [3], [1, 2, 4]),
])
def test_missing_input_makes_its_section_say_it_was_not_run(tmp_path, monkeypatch, missing, not_run, still_there):
    text = generate(monkeypatch, write_inputs(tmp_path / "in", skip=[missing]), tmp_path / "out.md")
    for number in not_run:
        assert "ainda não foi corrida" in section(text, number) and f"`{missing}`" in section(text, number)
        assert "| Medida |" not in section(text, number) and "| Estratégia |" not in section(text, number)
    for number in still_there:
        assert "ainda não foi corrida" not in section(text, number) and "\n|---" in section(text, number)


def test_missing_boosting_run_is_asked_for_with_its_hyperparameters(tmp_path, monkeypatch):
    models = section(generate(monkeypatch, write_inputs(tmp_path / "in", only=("astar_rf.csv", "astar_rf.json")), tmp_path / "out.md"), 3)
    assert "--model gradient_boosting --model-params '{...}' --out" in models
    assert "sem essa opção o modelo corre com os valores por omissão" in models   # why the command is not ready to paste


def test_configuration_says_what_the_recorded_commit_does_not_guarantee(complete):
    # evaluate_closed_loop.py reads the commit when it writes the results, at the end of the run.
    assert "O commit é lido no fim da execução" in section(complete, 5)


@pytest.mark.parametrize("missing, other", [("pesos_astar.csv", "pesos_topsis.csv"), ("pesos_topsis.csv", "pesos_astar.csv")])
def test_missing_weight_results_are_said_per_planner(tmp_path, monkeypatch, missing, other):
    weights = section(generate(monkeypatch, write_inputs(tmp_path / "in", only=WEIGHTS, skip=[missing]), tmp_path / "out.md"), 4)
    assert weights.count("| Perfil |") == 1                               # the table of the planner that was run
    not_run = [line for line in weights.splitlines() if "ainda não foi corrida" in line]
    assert len(not_run) == 1 and f"`{missing}`" in not_run[0] and f"`{other}`" not in not_run[0]


def test_empty_folder_gives_a_document_that_says_nothing_was_run(tmp_path, monkeypatch):
    (tmp_path / "in").mkdir()
    text = generate(monkeypatch, tmp_path / "in", tmp_path / "out.md")
    for number in (1, 2, 3, 4):
        assert "ainda não foi corrida" in section(text, number)
    assert not any(header in text for header in ("| Estratégia |", "| Medida |", "| Perfil |"))   # no table of results
    assert "0,482" in section(text, 1)                                    # the judge was fixed before the results: it is there


# ----------------------------------------------------------------------------- determinism
def test_same_inputs_give_the_same_file(tmp_path, monkeypatch):
    # Twelve locations and a difference that grows from one to the next: the intervals depend on which
    # locations each resampling draws, so they only repeat if the resampling does.
    twelve = tuple((f"s{i:02d}", 10, i) for i in range(12))

    def results(planner, growth):
        table = episodes(planner, where=twelve)
        return table.assign(mean_abs_jerk=table.mean_abs_jerk + growth * table.location ** 2 * (table.source == LEARNED))

    folder = write_inputs(tmp_path / "in", astar_rf_csv=results("astar", 0.0), topsis_rf_csv=results("topsis", 0.01),
                          astar_histgb_csv=results("astar", -0.02))
    generate(monkeypatch, folder, tmp_path / "one.md")
    generate(monkeypatch, folder, tmp_path / "two.md")
    one, two = (tmp_path / "one.md").read_bytes(), (tmp_path / "two.md").read_bytes()
    text = one.decode("utf-8")
    for jerk in (section(text, 2).split("**Previsão: floresta aleatória**")[1], section(text, 3)):
        low, high = re.search(r"\| Jerk médio \|.*\[(.+?); (.+?)\] \|", jerk).groups()
        assert low != high                             # an interval that comes from the resampling, in both comparisons
    assert one == two and b"\r" not in one


def test_two_processes_give_the_same_file_whatever_the_hash_seed(tmp_path):
    # Sets and dicts of strings come out in an order that changes from one process to the next (PYTHONHASHSEED), and
    # the clock moves: neither may reach the document. Some comparisons are there and others are missing.
    folder = write_inputs(tmp_path / "in", skip=["astar_histgb.csv", "astar_histgb.json", "topsis_rf.json", "pesos_topsis.csv"])
    written = []
    for seed in ("1", "2"):
        out = tmp_path / f"seed_{seed}.md"
        env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}", "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_comparisons_doc.py"), "--dir", str(folder), "--out", str(out), "--bootstrap", "50"],
            cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=300,
        )
        assert done.returncode == 0, done.stderr
        written.append(out.read_bytes())
    assert written[0] == written[1]
    text = written[0].decode("utf-8")
    assert "| 1 | A* | 0,731 |" in section(text, 1) and "| base | 4 |" in section(text, 4)   # what is there is compared
    for comparison, files in ((2, "`topsis_rf.json`"), (3, "`astar_histgb.csv` e `astar_histgb.json`")):
        assert f"ainda não foi corrida: falta{'m' if ' e ' in files else ''} {files} em" in section(text, comparison)
    # No day and no time of day: nothing like 2026-12-18, 18/12/2026 or 00:13.
    assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b\d{1,2}:\d{2}\b", text.replace(folder.as_posix(), ""))


def test_without_options_it_reads_the_default_folder_and_writes_the_document_of_the_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(doc, "ROOT", tmp_path)                             # a repository of its own, with one comparison made
    write_inputs(tmp_path / "data" / "processed" / "comparacoes", only=STRATEGIES)
    monkeypatch.setattr(sys, "argv", [doc.__file__])
    doc.main()
    text = (tmp_path / "docs" / "comparacoes.md").read_text(encoding="utf-8")
    assert "resultados em `data/processed/comparacoes/`" in text.splitlines()[0]
    assert "| 1 | A* | 0,731 |" in text and "--out data/processed/comparacoes/astar_rf.csv" in text
    assert "python scripts/make_comparisons_doc.py\n" in text              # the command that repeats it needs no options
    assert tmp_path.name not in text                                       # the folder is named from the root of the repository


def test_document_does_not_depend_on_where_the_results_are(tmp_path):
    # Without the TOPSIS run, to resample less: the paths that could leak are the same.
    here = build(write_inputs(tmp_path / "here", skip=["topsis_rf.csv"]))
    there = build(write_inputs(tmp_path / "there" / "deeper", skip=["topsis_rf.csv"]))
    assert "--out data/processed/comparacoes/astar_rf.csv" in here
    assert here == there and tmp_path.name not in here
