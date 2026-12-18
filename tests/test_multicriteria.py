"""Tests for AHP weights, TOPSIS ranking and the script that ranks the prediction sources with them."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.rank_prediction_sources import (
    CRITERIA,
    JUDGMENTS,
    REQUIRED_COLUMNS,
    check_results,
    decision_matrix,
    parse_judgments,
    rank,
)
from src.decision.multicriteria import MAX_CONSISTENCY_RATIO, RANDOM_INDEX, ahp_weights, topsis

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rank_prediction_sources.py"

# The worked example of the PLNTDIA lecture: criteria of a location problem, in the order
# market, income, infrastructure, transportation.
LECTURE_PAIRWISE = [
    [1, 1 / 5, 3, 4],
    [5, 1, 9, 7],
    [1 / 3, 1 / 9, 1, 2],
    [1 / 4, 1 / 7, 1 / 2, 1],
]


# ----------------------------------------------------------------------------- AHP
def test_ahp_reproduces_the_lecture_example():
    result = ahp_weights(LECTURE_PAIRWISE)
    # Every number below is printed on the lecture's slides.
    assert result.weights == pytest.approx([0.19934746, 0.65348332, 0.08599584, 0.06117339], abs=1e-8)
    assert result.consistency_measures == pytest.approx([4.17725517, 4.36491153, 4.03974246, 4.04363606], abs=1e-8)
    assert result.lambda_max == pytest.approx(4.15638631, abs=1e-8)
    assert result.consistency_index == pytest.approx(0.0521, abs=1e-4)
    assert result.consistency_ratio == pytest.approx(0.0579, abs=1e-4)
    assert result.consistent                                              # "degree of consistency is satisfactory"


def test_ahp_weights_sum_to_one_and_follow_the_definitions():
    result = ahp_weights(LECTURE_PAIRWISE)
    assert result.weights.sum() == pytest.approx(1.0)
    assert result.lambda_max == pytest.approx(result.consistency_measures.mean())
    assert result.consistency_index == pytest.approx((result.lambda_max - 4) / 3)
    assert result.consistency_ratio == pytest.approx(result.consistency_index / RANDOM_INDEX[3])


def test_ahp_consistent_judgments_have_zero_consistency_ratio():
    importance = np.array([6.0, 3.0, 1.0])
    result = ahp_weights(importance[:, None] / importance[None, :])
    assert result.weights == pytest.approx(importance / importance.sum())
    assert result.consistency_measures == pytest.approx([3.0, 3.0, 3.0])
    assert result.consistency_ratio == pytest.approx(0.0, abs=1e-9) and result.consistent


def test_ahp_flags_contradictory_judgments():
    # a > b, b > c, and yet c > a
    result = ahp_weights([[1, 5, 1 / 5], [1 / 5, 1, 5], [5, 1 / 5, 1]])
    assert result.consistency_ratio > MAX_CONSISTENCY_RATIO and not result.consistent


def test_ahp_with_one_or_two_criteria_is_always_consistent():
    assert ahp_weights([[1]]).weights == pytest.approx([1.0])
    two = ahp_weights([[1, 3], [1 / 3, 1]])
    assert two.weights == pytest.approx([0.75, 0.25]) and two.consistency_ratio == 0.0


def test_random_index_is_the_table_of_the_lecture():
    assert RANDOM_INDEX == (0.00, 0.00, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48, 1.56, 1.57, 1.59)
    ahp_weights(np.ones((15, 15)))                                        # the largest size the table covers
    with pytest.raises(ValueError):
        ahp_weights(np.ones((16, 16)))


@pytest.mark.parametrize(
    "pairwise",
    [
        [[1, 2], [2, 1]],                 # not reciprocal
        [[2, 1], [1, 2]],                 # diagonal is not one
        [[1, 2, 3], [0.5, 1, 2]],         # not square
        [[1, -2], [-0.5, 1]],             # negative
        [[1, 0], [0, 1]],                 # zero
        [[1, np.nan], [np.nan, 1]],       # missing
        [1, 2, 3],                        # not a matrix
        [],                               # empty
    ],
)
def test_ahp_rejects_invalid_matrices(pairwise):
    with pytest.raises(ValueError):
        ahp_weights(pairwise)


# ----------------------------------------------------------------------------- TOPSIS
def test_topsis_by_hand():
    # Two criteria of equal weight, the first a benefit and the second a cost.
    # A is best on both, C worst on both, so the ideal is A and the anti-ideal is C.
    matrix = [[4.0, 1.0], [2.0, 2.0], [1.0, 4.0]]
    result = topsis(matrix, weights=[0.5, 0.5], benefit=[True, False])
    weighted = np.array(matrix) / np.sqrt(21.0) * 0.5                     # both columns have norm sqrt(16 + 4 + 1)
    assert result.weighted == pytest.approx(weighted)
    assert result.ideal == pytest.approx(weighted[0]) and result.anti_ideal == pytest.approx(weighted[2])
    to_ideal = np.hypot(*(weighted[1] - weighted[0]))
    to_anti = np.hypot(*(weighted[1] - weighted[2]))
    assert result.distance_to_ideal == pytest.approx([0.0, to_ideal, np.hypot(*(weighted[2] - weighted[0]))])
    assert result.distance_to_anti_ideal[1] == pytest.approx(to_anti)
    assert result.closeness == pytest.approx([1.0, to_anti / (to_ideal + to_anti), 0.0])
    assert list(result.ranking) == [1, 2, 3]


def test_topsis_direction_and_weights_matter():
    matrix = [[10.0, 1.0], [1.0, 10.0]]
    assert list(topsis(matrix, [0.9, 0.1], [True, True]).ranking) == [1, 2]
    assert list(topsis(matrix, [0.1, 0.9], [True, True]).ranking) == [2, 1]
    assert list(topsis(matrix, [0.9, 0.1], [False, False]).ranking) == [2, 1]   # the same numbers as costs


def test_topsis_ignores_criteria_on_which_everyone_is_equal_and_units():
    matrix = np.array([[3.0, 0.0, 200.0], [1.0, 0.0, 100.0], [2.0, 0.0, 400.0]])
    base = topsis(matrix, [1, 1, 1], [True, False, False])
    assert np.isfinite(base.closeness).all()                                      # the all-zero column does no harm
    rescaled = topsis(matrix * [1.0, 1.0, 0.001], [1, 1, 1], [True, False, False])  # metres instead of millimetres
    assert rescaled.closeness == pytest.approx(base.closeness)
    assert topsis(matrix, [2, 2, 2], [True, False, False]).closeness == pytest.approx(base.closeness)  # weights are rescaled


def test_topsis_ties_keep_the_order_given():
    same = topsis([[1.0, 2.0], [1.0, 2.0]], [1, 1], [True, False])
    assert same.closeness == pytest.approx([0.5, 0.5])                    # identical alternatives: no ideal to be close to
    assert list(same.ranking) == [1, 2]
    tied = topsis([[2.0, 1.0], [1.0, 2.0], [0.0, 0.0]], [1, 1], [True, True])
    assert tied.closeness[0] == pytest.approx(tied.closeness[1])
    assert list(tied.ranking) == [1, 2, 3]


def test_topsis_min_max_normalisation_by_hand():
    # The lecture's min-max (new_min 0, new_max 1): v' = (v - min) / (max - min), the same for benefit
    # and cost columns; the direction only decides, in step 3, whether the ideal is the max or the min.
    # Its exercise: 200, 300, 400, 600, 1000 -> 0, 0.125, 0.25, 0.5, 1.
    exercise = topsis(np.array([[200.0, 300.0, 400.0, 600.0, 1000.0]]).T, [1.0], [True], normalisation="min-max")
    assert exercise.weighted[:, 0] == pytest.approx([0.0, 0.125, 0.25, 0.5, 1.0])
    # Columns: a benefit (200, 400, 1000), a cost (3, 1, 5) and a constant one; weights 2:1:1.
    matrix = [[200.0, 3.0, 7.0], [400.0, 1.0, 7.0], [1000.0, 5.0, 7.0]]
    result = topsis(matrix, weights=[2, 1, 1], benefit=[True, False, False], normalisation="min-max")
    # normalised: (0, 0.25, 1), (0.5, 0, 1) and zeros (a constant column cannot rank anyone)
    assert result.weighted == pytest.approx(np.array([[0.0, 0.125, 0.0], [0.125, 0.0, 0.0], [0.5, 0.25, 0.0]]))
    assert result.ideal == pytest.approx([0.5, 0.0, 0.0])                    # largest benefit, smallest cost
    assert result.anti_ideal == pytest.approx([0.0, 0.25, 0.0])
    assert result.distance_to_ideal == pytest.approx([np.hypot(0.5, 0.125), 0.375, 0.25])
    assert result.distance_to_anti_ideal == pytest.approx([0.125, np.hypot(0.125, 0.25), 0.5])
    assert result.closeness == pytest.approx([0.125 / (0.125 + np.hypot(0.5, 0.125)),
                                              np.hypot(0.125, 0.25) / (np.hypot(0.125, 0.25) + 0.375), 2 / 3])
    assert list(result.ranking) == [3, 2, 1]


def test_topsis_z_score_normalisation_by_hand():
    # The lecture's z-score: v' = (v - mean) / sigma, with the population standard deviation.
    # Benefit (1, 2, 3): mean 2, sigma sqrt(2/3). Cost (2, 2, 8): mean 4, sigma sqrt(8). Constant: zeros.
    # 22.4 is the clearance cap, which every candidate gets on a free road: numpy gives its three copies
    # a standard deviation of 3.6e-15, not 0, and dividing by it would turn rounding into +-1.
    matrix = [[1.0, 2.0, 22.4], [2.0, 2.0, 22.4], [3.0, 8.0, 22.4]]
    result = topsis(matrix, weights=[1, 1, 2], benefit=[True, False, True], normalisation="z-score")
    z_benefit = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)
    z_cost = np.array([-2.0, -2.0, 4.0]) / np.sqrt(8.0)
    assert result.weighted == pytest.approx(np.column_stack([z_benefit * 0.25, z_cost * 0.25, np.zeros(3)]))
    assert result.ideal == pytest.approx([z_benefit[2] * 0.25, z_cost[0] * 0.25, 0.0])
    assert result.anti_ideal == pytest.approx([z_benefit[0] * 0.25, z_cost[2] * 0.25, 0.0])
    # B: middle on the benefit, best on the cost. C: best on the benefit, worst on the cost.
    to_ideal = np.hypot(np.sqrt(1.5) * 0.25, 0.0), np.hypot(0.0, 6 / np.sqrt(8.0) * 0.25)
    to_anti = np.hypot(np.sqrt(1.5) * 0.25, 6 / np.sqrt(8.0) * 0.25), np.hypot(2 * np.sqrt(1.5) * 0.25, 0.0)
    assert result.distance_to_ideal[1:] == pytest.approx(to_ideal)
    assert result.distance_to_anti_ideal[1:] == pytest.approx(to_anti)
    assert result.closeness[1:] == pytest.approx([to_anti[0] / (to_anti[0] + to_ideal[0]), to_anti[1] / (to_anti[1] + to_ideal[1])])


def test_vector_normalisation_is_the_default():
    matrix, weights, benefit = [[4.0, 1.0], [2.0, 2.0], [1.0, 4.0]], [0.3, 0.7], [True, False]
    assert topsis(matrix, weights, benefit).weighted == pytest.approx(topsis(matrix, weights, benefit, normalisation="vector").weighted)


def test_linear_normalisations_do_not_depend_on_where_a_column_starts_and_vector_does():
    """
    A constant added to a column (distance still to go instead of distance travelled, as a cost) does
    not change min-max or z-score, which only look at differences. Vector normalisation divides by the
    norm, which the constant inflates, so the same differences count for less.
    """
    travelled = np.array([[0.0, 0.0], [10.0, 1.0], [25.0, 2.0]])           # distance (benefit), effort (cost)
    to_go = np.column_stack([60.0 - travelled[:, 0], travelled[:, 1]])        # distance still to go (cost)
    for normalisation in ("min-max", "z-score"):
        a = topsis(travelled, [1, 1], [True, False], normalisation=normalisation)
        b = topsis(to_go, [1, 1], [False, False], normalisation=normalisation)
        assert b.closeness == pytest.approx(a.closeness), normalisation
    a = topsis(travelled, [1, 1], [True, False])
    b = topsis(to_go, [1, 1], [False, False])
    assert a.ranking[2] == 1 and b.ranking[0] == 1                            # with "to go", the vehicle that went nowhere wins


def test_topsis_rejects_an_unknown_normalisation():
    with pytest.raises(ValueError, match="normalisation"):
        topsis([[1.0, 2.0]], [1, 1], [True, True], normalisation="x/max")


@pytest.mark.parametrize(
    "matrix, weights, benefit",
    [
        ([[1.0, 2.0]], [1.0], [True, False]),               # one weight for two criteria
        ([[1.0, 2.0]], [1.0, 1.0], [True]),                 # one direction for two criteria
        ([1.0, 2.0], [1.0, 1.0], [True, True]),             # not a matrix
        ([[1.0, np.nan]], [1, 1], [True, True]),            # missing value
        ([[1.0, np.inf]], [1, 1], [True, True]),            # infinite value
        ([[1.0, 2.0]], [0, 0], [True, True]),               # no criterion counts
        ([[1.0, 2.0]], [1, -1], [True, True]),              # negative weight
        ([[1.0, 2.0]], [1, np.nan], [True, True]),          # missing weight
    ],
)
def test_topsis_rejects_bad_input(matrix, weights, benefit):
    with pytest.raises(ValueError):
        topsis(matrix, weights, benefit)


# ----------------------------------------------------------------------------- ranking the prediction sources
def episodes() -> pd.DataFrame:
    """Four sources over four episodes: 'boa' is best on everything, 'má' worst, plus the two that know the future."""
    def rows(source, collisions, brakes, progress):
        return [
            {"scenario_id": f"s{i}", "start_step": 10, "source": source, "at_fault_collision": i < collisions,
             "other_collision": False, "red_light_crossed": False, "infeasible_plans": 0, "hard_brake_steps": brakes,
             "progress": progress, "logged_progress": 50.0}
            for i in range(4)
        ]
    return pd.DataFrame(
        rows("má", 2, 6, 40.0) + rows("boa", 0, 1, 55.0) + rows("média", 1, 3, 50.0)
        + rows("futuro real", 0, 0, 56.0) + rows("futuro real + sinais", 0, 0, 56.0)
    )


def test_default_judgments_are_valid_consistent_and_put_safety_first():
    as_json = str([list(row) for row in JUDGMENTS])
    assert np.allclose(parse_judgments(as_json), JUDGMENTS)               # within Saaty's scale
    result = ahp_weights(JUDGMENTS)
    assert result.consistent
    assert len(result.weights) == len(CRITERIA)
    assert list(np.argsort(-result.weights)) == list(range(len(CRITERIA)))    # collisions first, progress last


def test_judgments_file_accepts_fractions_written_as_text():
    assert parse_judgments('[[1, 3], ["1/3", 1]]') == [[1.0, 3.0], [pytest.approx(1 / 3), 1.0]]
    ahp_weights(parse_judgments('[[1, 3, 5], ["1/3", 1, 3], ["1/5", "1/3", 1]]'))   # reciprocal without rounding


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"a": 1}',                   # not a matrix
        "[1, 2, 3]",                  # not a matrix either
        '[[1, "um terço"], [3, 1]]',  # not a number
        '[[1, "1/0"], [3, 1]]',       # division by zero
        "[[1, 12], [0.0833, 1]]",     # outside Saaty's scale
        "[[1, 0.05], [9, 1]]",        # below 1/9
        "[[1, null], [3, 1]]",        # missing
    ],
)
def test_judgments_file_rejects_what_is_not_a_saaty_matrix(text):
    with pytest.raises(ValueError):
        parse_judgments(text)


def test_decision_matrix_and_ranking_of_the_sources():
    matrix = decision_matrix(episodes())
    assert list(matrix.index) == ["má", "boa", "média"]                        # the oracles are not real options
    assert list(matrix.columns) == [criterion.name for criterion in CRITERIA]
    assert matrix.loc["má", "colisões por culpa do planeador (%)"] == pytest.approx(50.0)
    assert matrix.loc["média", "travagens fortes por episódio"] == pytest.approx(3.0)
    assert matrix.loc["boa", "progresso face ao veículo real (mediana)"] == pytest.approx(1.1)
    ranking = rank(matrix, ahp_weights(JUDGMENTS).weights)
    assert list(ranking["posição"]) == [3, 1, 2]
    assert ranking.loc["boa", "proximidade ao ideal"] == pytest.approx(1.0)
    assert ranking.loc["má", "proximidade ao ideal"] == pytest.approx(0.0)
    with_oracles = decision_matrix(episodes(), include_oracle=True)
    assert list(with_oracles.index) == ["má", "boa", "média", "futuro real", "futuro real + sinais"]


def test_results_must_have_every_column_and_the_same_episodes_for_every_source():
    check_results(episodes())
    with pytest.raises(ValueError, match="hard_brake_steps"):
        check_results(episodes().drop(columns="hard_brake_steps"))
    assert set(REQUIRED_COLUMNS) <= set(episodes().columns)
    one_missing = episodes().iloc[1:]                                           # 'má' loses an episode
    with pytest.raises(ValueError, match="mesmos episódios"):
        check_results(one_missing)


# ----------------------------------------------------------------------------- the script, end to end
def run_script(*arguments):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)], capture_output=True, text=True, encoding="utf-8")


def test_script_prints_the_ranking(tmp_path):
    results = tmp_path / "results.csv"
    episodes().to_csv(results, index=False)
    done = run_script("--results", results)
    assert done.returncode == 0, done.stderr
    ranking = done.stdout.split("Ordenação TOPSIS")[1].splitlines()[2:5]        # after the title and the header
    assert [line.split()[0] for line in ranking] == ["boa", "média", "má"]
    assert "futuro real" not in done.stdout
    assert "razão de consistência: 0.027 (aceitável)" in done.stdout
    assert "futuro real + sinais" in run_script("--results", results, "--include-oracle").stdout


def test_script_takes_other_judgments_and_explains_bad_input(tmp_path):
    results = tmp_path / "results.csv"
    episodes().to_csv(results, index=False)
    equal = tmp_path / "equal.json"
    equal.write_text(str([[1] * len(CRITERIA)] * len(CRITERIA)), encoding="utf-8")
    done = run_script("--results", results, "--judgments", equal)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count(" 0.167  ") == len(CRITERIA)                       # six equal weights
    assert "de equal.json" in done.stdout

    too_small = tmp_path / "small.json"
    too_small.write_text('[[1, 3], ["1/3", 1]]', encoding="utf-8")
    for arguments, message in (
        (("--results", results, "--judgments", too_small), "comparações entre os 6 critérios"),
        (("--results", results, "--judgments", tmp_path / "missing.json"), "comparações inválidas"),
        (("--results", tmp_path / "missing.csv"), "resultados inválidos"),
    ):
        failed = run_script(*arguments)
        assert failed.returncode == 2 and message in failed.stderr
        assert "Traceback" not in failed.stderr
