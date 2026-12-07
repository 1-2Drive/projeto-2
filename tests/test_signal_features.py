"""Traffic-signal features of the vehicle samples (SequenceExtractor.signal_features)."""

import numpy as np
import pytest

from src.preprocessing.sequence_extractor import SequenceExtractor

STOP, CAUTION, GO, UNKNOWN, ARROW_STOP = 4, 5, 6, 0, 1


def features(signals, x=0.0, y=0.0, heading=0.0):
    return SequenceExtractor().signal_features(np.array(signals, dtype=float).reshape(-1, 4), x, y, heading)


def test_no_signal_gives_the_none_values():
    assert features([]) == (SequenceExtractor.SIGNAL_NONE_DIST, 0, 0, 0)


def test_signal_of_the_own_lane_ahead_with_its_state():
    assert features([(30, 0.5, 0, STOP)]) == (pytest.approx(30), 1, 0, 0)
    assert features([(30, 0, 0, CAUTION)])[1:] == (0, 1, 0)
    assert features([(30, 0, 0, GO)])[1:] == (0, 0, 1)
    assert features([(30, 0, 0, ARROW_STOP)])[1:] == (1, 0, 0)
    dist, *flags = features([(30, 0, 0, UNKNOWN)])
    assert dist == pytest.approx(30) and flags == [0, 0, 0]  # a signal is there, state unknown


def test_signals_that_do_not_apply_are_ignored():
    none = (SequenceExtractor.SIGNAL_NONE_DIST, 0, 0, 0)
    assert features([(-10, 0, 0, STOP)]) == none  # behind
    assert features([(90, 0, 0, STOP)]) == none  # too far
    assert features([(30, 3.5, 0, STOP)]) == none  # the next lane
    assert features([(30, 0, np.pi, STOP)]) == none  # the other way
    assert features([(30, 0, np.pi / 2, STOP)]) == none  # a crossing street


def test_the_nearest_stop_point_ahead_wins_and_a_front_over_the_line_still_counts():
    assert features([(50, 0, 0, GO), (20, 0, 0, STOP)])[:2] == (pytest.approx(20), 1)
    assert features([(-0.5, 0, 0, STOP)])[:2] == (pytest.approx(-0.5), 1)


def test_the_lane_frame_is_used_so_a_heading_error_does_not_move_the_signal_out_of_the_lane():
    # 60 m away with a 5 degree heading error: across the agent's own axis the point is 5 m off,
    # across the lane it is on the line.
    assert features([(60, 0, 0, STOP)], heading=np.radians(5))[1] == 1


def test_models_use_the_signal_features_only_when_the_training_table_has_them():
    import pandas as pd

    from src.features.pandas_feature_pipeline import SIGNAL_COLS
    from src.models.trajectory_predictor import MLTrajectoryPredictor

    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "scenario_id": [str(i // 10) for i in range(n)], "agent_heading": rng.uniform(-3, 3, n),
        "agent_vx": rng.uniform(1, 10, n), "agent_vy": rng.uniform(-1, 1, n), "agent_speed": rng.uniform(1, 10, n),
        "past_dx_1s": rng.normal(5, 1, n), "past_dy_1s": rng.normal(0, 1, n), "past_speed_mean": rng.uniform(1, 10, n),
        "agent_accel_est": rng.normal(0, 1, n), "yaw_rate_1s": rng.normal(0, 0.1, n),
        "lead_gap": 100.0, "lead_speed": 5.0, "lead_closing_speed": 0.0,
        **{c: rng.normal(0, 1, n) for c in ["rel_x", "rel_y", "rel_vx", "rel_vy", "rel_heading", "distance_to_ego",
                                              "closing_speed", "ttc", "azimuth_angle", "ego_speed"]},
        **{f"future_{a}_{h}s": rng.normal(0, 5, n) for a in ("dx", "dy") for h in (1, 3, 5)},
    })
    old = MLTrajectoryPredictor(model_type="decision_tree", max_depth=3).fit(df)
    assert not any(c in old.feature_cols for c in SIGNAL_COLS)  # an older table: the inputs it always had
    with_signals = df.assign(signal_dist=30.0, signal_stop=1, signal_caution=0, signal_go=0)
    new = MLTrajectoryPredictor(model_type="decision_tree", max_depth=3).fit(with_signals)
    assert all(c in new.feature_cols for c in SIGNAL_COLS)
    new.predict_displacements(df)  # a table without them still predicts (read as "no signal ahead")
