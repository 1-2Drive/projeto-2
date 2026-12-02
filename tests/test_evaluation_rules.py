"""
Tests for the rules of the closed-loop evaluation: which contacts are blamed on the planner,
what the prediction sources hand to it, and when an episode starts, replans and stops.

Most episodes here are driven by a scripted vehicle that holds a fixed speed, not by the
planner: the rules under test judge where the vehicle is, however it got there, and a fixed
speed lets each test say exactly where that is when something touches it.
"""

import numpy as np
import pytest

from src.planning.geometry import boxes_overlap
from src.planning.predictions import (
    ConstantVelocityPrediction,
    LearnedPrediction,
    OraclePrediction,
    StaticPrediction,
)
from src.planning.scene_log import Lane, SceneLog
from src.planning.scene_planning import (
    SimulationConfig,
    episode_start_steps,
    replay_logged_driver,
    run_episode,
)
from src.planning.speed_planner import MotionPlan, PlannerConfig, SpeedPlanner

CAR = np.array([4.8, 2.0])  # length and width, metres
TRUCK = np.array([12.0, 2.5])
DT = 0.1
VEHICLE, PEDESTRIAN, CYCLIST = 1, 2, 3  # object types of the dataset
EAST, NORTH = 0.0, np.pi / 2


# ----------------------------------------------------------------------------- builders
def straight(start, heading, speed, num_steps):
    """Track of an object that keeps one direction and one speed: positions, headings and velocities per step."""
    times = np.arange(num_steps) * DT
    direction = np.array([np.cos(heading), np.sin(heading)])
    positions = np.asarray(start, float) + speed * times[:, None] * direction
    return positions, np.full(num_steps, heading), np.tile(speed * direction, (num_steps, 1))


def eastbound(start_x, speeds):
    """Track of an object heading east along y = 0 whose speed at each step is given."""
    speeds = np.asarray(speeds, float)
    x = start_x + np.concatenate([[0.0], np.cumsum(speeds[:-1] * DT)])
    return np.stack([x, np.zeros(len(x))], -1), np.zeros(len(x)), np.stack([speeds, np.zeros(len(x))], -1)


def scene_of(*tracks, types=None, lanes=()):
    """A scene made of tracks; the first one is our vehicle. Everything is a car, observed at every step, unless said otherwise."""
    positions, headings, velocities = (np.stack(part) for part in zip(*tracks))
    count, num_steps = headings.shape
    return SceneLog(
        scenario_id="synthetic", dt=DT, track_ids=np.arange(count) + 1,
        object_types=np.full(count, VEHICLE) if types is None else np.asarray(types),
        positions=positions, headings=headings, velocities=velocities,
        sizes=np.tile(CAR, (count, 1)), valid=np.ones((count, num_steps), bool), ego_index=0, lanes=list(lanes),
    )


class ScriptedPlanner:
    """Stands in for the planner: holds one speed along the path, whatever is predicted."""

    def __init__(self, speed):
        self.config = PlannerConfig()
        self.speed = speed

    def plan(self, path, start_station, start_speed, ego_size, obstacles, dt, **_):
        steps = int(round(self.config.horizon / dt))
        stations = start_station + self.speed * dt * np.arange(steps + 1)
        return MotionPlan(
            dt=dt, stations=stations, speeds=np.full(steps + 1, float(self.speed)), offsets=np.zeros(steps + 1),
            accelerations=np.zeros(steps), cost=0.0, feasible=True, expanded=0, ignored_obstacles=0,
        )


def drive(scene, speed, start_step=10, **settings):
    """One episode of the scripted vehicle. What it is told about the others does not matter: it never looks."""
    return run_episode(scene, start_step, StaticPrediction(), ScriptedPlanner(speed), SimulationConfig(**settings))


# ----------------------------------------------------------------------------- scenes
def yield_scene():
    """
    The logged vehicle creeps east at 2 m/s on a road with a 10 m/s limit and lets a vehicle
    pass that drives north at 10 m/s across its path, 13 m ahead of where the episode starts.
    Three seconds into the scene, at the last plan before it gets there, that vehicle is still
    6.5 m to the side of the path.
    """
    road = Lane(1, np.array([[0.0, 0.0], [500.0, 0.0]]), 10.0)
    return scene_of(straight([0.0, 0.0], EAST, 2.0, 200), straight([15.0, -36.5], NORTH, 10.0, 200), lanes=[road])


def junction_scene(crossing_speed=8.0):
    """
    The logged vehicle drives east at 8 m/s. Another one drives north along x = 23: at step 39
    its front is 0.1 m short of the right-hand side of the logged path, and at step 40 it is
    past that side. By then the logged vehicle is 5.6 m beyond it.
    """
    front_at_step_39 = -CAR[1] / 2 - 0.1
    start_y = front_at_step_39 - CAR[0] / 2 - crossing_speed * 39 * DT
    return scene_of(straight([0.0, 0.0], EAST, 8.0, 80), straight([23.0, start_y], NORTH, crossing_speed, 80))


def follower_scene():
    """The logged vehicle drives east at 8 m/s; another one follows it at the same speed, 7.4 m behind its rear bumper."""
    return scene_of(straight([0.0, 0.0], EAST, 8.0, 80), straight([-12.2, 0.0], EAST, 8.0, 80))


def bend_scene(radius=7.0, speed=4.0, follower_gap=7.0, num_steps=120):
    """
    The logged vehicle drives 20 m east, round a right-hand bend and then south, at 4 m/s;
    another one follows it `follower_gap` metres behind (centre to centre, along the bend).
    """
    times = np.arange(num_steps) * DT

    def on_bend(distance):
        angle = np.clip(distance, 0.0, radius * np.pi / 2) / radius
        x = np.where(distance < 0, distance, radius * np.sin(angle))
        y = np.where(distance < 0, 0.0, -radius * (1 - np.cos(angle)))
        after = np.maximum(distance - radius * np.pi / 2, 0.0)
        return np.stack([x, y - after], -1), -angle

    tracks = []
    for lag in (0.0, follower_gap):
        positions, headings = on_bend(-20.0 + speed * times - lag)
        tracks.append((positions, headings, speed * np.stack([np.cos(headings), np.sin(headings)], -1)))
    return scene_of(*tracks)


def merge_scene():
    """
    The logged vehicle drives east at 5 m/s. A vehicle doing 12 m/s overtakes it in the next
    lane (3.5 m to the left) and moves into its lane between 4 s and 5 s, when it is 7 m to
    14 m ahead of it. From then on it drives in that lane, pulling away from the logged vehicle.
    """
    num_steps = 120
    times = np.arange(num_steps) * DT
    left = np.interp(times, [4.0, 5.0], [3.5, 0.0])
    sideways = np.gradient(left, DT)
    merging = (
        np.stack([-21.1 + 12.0 * times, left], -1),
        np.arctan2(sideways, 12.0),
        np.stack([np.full(num_steps, 12.0), sideways], -1),
    )
    return scene_of(straight([0.0, 0.0], EAST, 5.0, num_steps), merging)


# ----------------------------------------------------------------------------- who is blamed for a contact
def test_planning_without_prediction_drives_into_crossing_traffic():
    # Frozen where it is at each plan, the crossing vehicle is never in the way, so the planner speeds up towards it.
    result = run_episode(yield_scene(), 10, StaticPrediction(), SpeedPlanner(), SimulationConfig(duration=4.0))
    assert result.at_fault_collision
    assert not result.other_collision


def test_perfect_prediction_avoids_the_same_crossing_traffic():
    result = run_episode(yield_scene(), 10, OraclePrediction(), SpeedPlanner(), SimulationConfig(duration=4.0))
    assert not result.at_fault_collision
    assert result.simulated_time == pytest.approx(4.0)  # the whole episode was driven
    assert result.progress > result.logged_progress  # and not by standing still: further than the log, which crept along


def test_initial_overlap_only_exempts_that_contact():
    ego = straight([0.0, 0.0], EAST, 5.0, 100)
    positions = ego[0].copy()
    positions[:, 1] = 10.0
    positions[10:13, 1] = 0.0
    positions[18:23, 1] = 0.0
    scene = scene_of(ego, (positions, ego[1], ego[2]))
    result = drive(scene, 5.0, duration=2.0)
    replay = replay_logged_driver(scene, 10, SimulationConfig(duration=2.0))
    assert result.initial_overlaps == replay["initial_overlaps"] == 1
    assert result.at_fault_collision and replay["at_fault_collision"]
    assert result.simulated_time == pytest.approx(0.8)


@pytest.mark.parametrize(
    "speed, crossing_speed",
    [
        # Our centre is at x = 23 when the other arrives: it strikes the middle of our side.
        pytest.param(5.0, 8.0, id="in the middle of our side"),
        # Our centre is at x = 26: the other's centre is behind our rear bumper, 2.7 m to our right.
        pytest.param(6.0, 8.0, id="in our rear corner"),
        # The same at 20 m/s: when the contact is found its centre is behind our bumper and only 1.5 m to our right.
        pytest.param(6.0, 20.0, id="in our rear corner at speed"),
    ],
)
def test_contact_from_the_side_is_blamed_on_the_planner(speed, crossing_speed):
    # Slower than the logged vehicle, ours is still across the junction when the crossing vehicle arrives.
    result = drive(junction_scene(crossing_speed), speed, duration=5.0)
    assert result.at_fault_collision
    assert not result.other_collision


def test_long_vehicle_hits_us_where_a_car_would_have_missed():
    # At 7 m/s our rear bumper is 2.6 m past a crossing car when it arrives (step 40). A 12 m truck on the same
    # course has its front 3.6 m further on: it arrives at step 35, when our rear end is still in its way.
    scene = junction_scene()
    scene.sizes[1] = TRUCK
    result = drive(scene, 7.0, duration=5.0)
    assert result.at_fault_collision


def test_object_is_not_hit_at_a_step_where_it_is_not_observed():
    # The crossing vehicle is last observed at step 37, three steps before it would reach our side. The scene still
    # holds a position for it at every later step, but that is not an observation.
    scene = junction_scene()
    scene.valid[1, 38:] = False
    result = drive(scene, 5.0, duration=5.0)
    assert not result.at_fault_collision
    assert not result.other_collision


def test_episode_ends_at_the_first_collision_blamed_on_the_planner():
    result = drive(junction_scene(), 5.0, duration=5.0)
    assert result.simulated_time == pytest.approx(3.0)  # first contact at step 40, 30 steps after the start
    assert result.progress == pytest.approx(15.0)


def test_follower_running_into_our_slower_vehicle_is_not_blamed_on_the_planner():
    # At 4 m/s we fall behind the logged vehicle, and the follower, which replays the log, catches us at step 29.
    result = drive(follower_scene(), 4.0, duration=4.0)
    assert result.other_collision
    assert not result.at_fault_collision


def test_episode_goes_on_after_a_follower_has_run_into_us():
    result = drive(follower_scene(), 4.0, duration=4.0)
    assert result.other_collision  # at step 29, 1.9 s into the episode
    assert result.simulated_time == pytest.approx(4.0)


def test_follower_in_a_bend_is_recognised_by_its_direction_along_the_path():
    # We stop 6 m into the bend. The follower touches us about 0.7 rad further back round the bend:
    # it does not point the way we point, but it points along the path where it is.
    result = drive(bend_scene(), 0.0, start_step=65, duration=3.0)
    assert result.other_collision
    assert not result.at_fault_collision


def test_long_follower_in_a_bend_is_recognised_by_its_position_along_the_path():
    # The same with a 12 m truck following: it touches us with its centre 9 m back along the bend. Seen from
    # our vehicle that is 4.7 m to the side, more than a lane away; measured along the path it is right on it.
    scene = bend_scene(follower_gap=11.0)
    scene.sizes[1] = TRUCK
    result = drive(scene, 0.0, start_step=65, duration=3.0)
    assert result.other_collision
    assert not result.at_fault_collision


def test_hit_from_behind_is_blamed_on_the_planner_when_we_are_ahead_of_the_logged_vehicle():
    # At 10 m/s we are 15 m ahead of the logged vehicle when the other one starts moving into the
    # gap it had in front of the logged vehicle. It ends up right behind us and reaches our rear
    # bumper at step 57, in our lane and heading our way: we took the room it was moving into.
    result = drive(merge_scene(), 10.0, duration=5.0)
    assert result.at_fault_collision
    assert not result.other_collision


@pytest.mark.parametrize(
    "tolerance, blamed",
    [
        pytest.param(23.0, True, id="further ahead than the tolerance"),
        pytest.param(24.0, False, id="within the tolerance"),
    ],
)
def test_station_tolerance_decides_whether_a_hit_from_behind_is_excused(tolerance, blamed):
    # Same contact as above: at step 57 we are at station 52 and the logged vehicle at 28.5, so 23.5 m ahead.
    result = drive(merge_scene(), 10.0, duration=5.0, logged_station_tolerance=tolerance)
    assert result.at_fault_collision == blamed
    assert result.other_collision == (not blamed)


# ----------------------------------------------------------------------------- the logged driver under the same rules
def test_logged_driver_replay_reports_a_collision_with_crossing_traffic():
    # Both are at (40, 0) five seconds into the scene.
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, 91), straight([40.0, -40.0], NORTH, 8.0, 91))
    result = replay_logged_driver(scene, 10, SimulationConfig())
    assert result["at_fault_collision"]
    assert not result["other_collision"]
    assert result["initial_overlaps"] == 0  # the contact is found during the episode, not set aside at its start


def test_logged_driver_replay_does_not_blame_a_hit_from_behind():
    # A vehicle doing 12 m/s in the same lane catches the logged one (8 m/s) at step 39.
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, 91), straight([-20.2, 0.0], EAST, 12.0, 91))
    result = replay_logged_driver(scene, 10, SimulationConfig())
    assert result["other_collision"]
    assert not result["at_fault_collision"]


def test_logged_driver_replay_reports_a_collision_with_a_slower_vehicle_ahead():
    # Same lane and same direction as the test above, but the other vehicle is in front: the logged
    # vehicle (8 m/s) runs into a car doing 4 m/s at step 64. Nobody came from behind.
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, 91), straight([30.2, 0.0], EAST, 4.0, 91))
    result = replay_logged_driver(scene, 10, SimulationConfig())
    assert result["at_fault_collision"]
    assert not result["other_collision"]


def test_logged_driver_replay_ignores_an_object_while_it_is_not_observed():
    # The collision course of the first test, but the crossing vehicle is not observed from step 40 to
    # step 59, which covers the steps where the two boxes are on top of each other (46 to 54).
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, 91), straight([40.0, -40.0], NORTH, 8.0, 91))
    scene.valid[1, 40:60] = False
    result = replay_logged_driver(scene, 10, SimulationConfig())
    assert not result["at_fault_collision"]
    assert not result["other_collision"]


@pytest.mark.parametrize(
    "scene",
    [
        # The crossing vehicle of the test above, 6.7 m further back: it passes 0.6 m behind the rear bumper.
        pytest.param(scene_of(straight([0.0, 0.0], EAST, 8.0, 91), straight([40.0, -46.7], NORTH, 8.0, 91)), id="crossing traffic just behind"),
        # A vehicle parked beside the road, with 0.3 m between its side and ours.
        pytest.param(scene_of(straight([0.0, 0.0], EAST, 8.0, 91), straight([40.0, 2.3], EAST, 0.0, 91)), id="parked vehicle 0.3 m to the side"),
        # A follower 0.8 m from the rear bumper on the straight; in the bend the nearest corners come within 0.3 m.
        pytest.param(bend_scene(follower_gap=5.6), id="close follower round a bend"),
    ],
)
def test_logged_driver_replay_reports_nothing_for_a_near_miss(scene):
    result = replay_logged_driver(scene, 10, SimulationConfig())
    assert not result["at_fault_collision"]
    assert not result["other_collision"]


# ----------------------------------------------------------------------------- the end of the logged path
def short_log_scene():
    """The logged vehicle drives east at 5 m/s for 6 s, so its path ends at x = 29.5; a parked vehicle stands 6.5 m further on."""
    return scene_of(straight([0.0, 0.0], EAST, 5.0, 60), straight([36.0, 0.0], EAST, 0.0, 60))


def test_episode_stops_where_the_logged_path_ends():
    # From x = 5 at 10 m/s: 24 m after 2.4 s, and the next step would pass the end of the path.
    result = drive(short_log_scene(), 10.0, duration=4.0)
    assert result.left_logged_path
    assert result.simulated_time == pytest.approx(2.4)
    assert result.progress == pytest.approx(24.0)


def test_nothing_is_counted_beyond_the_end_of_the_logged_path():
    # Three steps past the end of the path the vehicle would be inside the parked one.
    result = drive(short_log_scene(), 10.0, duration=4.0)
    assert not result.at_fault_collision
    assert not result.other_collision


def test_episode_lasts_its_whole_duration_while_the_logged_path_lasts():
    result = drive(short_log_scene(), 5.0, duration=4.0)
    assert not result.left_logged_path
    assert result.simulated_time == pytest.approx(4.0)


# ----------------------------------------------------------------------------- replanning
class RecordingSource:
    """Predicts that nobody moves; remembers the steps at which it was asked and where it was told our vehicle is."""

    name = "recording"
    knows_future_signals = False

    def __init__(self):
        self.asked_at = []
        self.told_we_are_at = []

    def predict(self, scene, step, agents, num_steps, ego=None):
        self.asked_at.append(int(step))
        self.told_we_are_at.append(np.array(ego[0], float))
        return StaticPrediction().predict(scene, step, agents, num_steps)


def open_road_scene():
    """The logged vehicle drives east at 5 m/s for 12 s; the only other object is parked far from the road."""
    return scene_of(straight([0.0, 0.0], EAST, 5.0, 120), straight([200.0, 50.0], EAST, 0.0, 120))


def test_by_default_an_episode_lasts_eight_seconds_and_replans_every_second():
    source = RecordingSource()
    result = run_episode(open_road_scene(), 10, source, ScriptedPlanner(5.0))
    assert source.asked_at == [10, 20, 30, 40, 50, 60, 70, 80]
    assert result.simulated_time == pytest.approx(8.0)


@pytest.mark.parametrize(
    "replan_interval, asked_at",
    [
        pytest.param(2.0, [10, 30, 50, 70], id="every 2 s"),
        pytest.param(0.5, list(range(10, 90, 5)), id="every 0.5 s"),
    ],
)
def test_prediction_is_asked_for_once_per_replan_interval(replan_interval, asked_at):
    source = RecordingSource()
    run_episode(open_road_scene(), 10, source, ScriptedPlanner(5.0), SimulationConfig(replan_interval=replan_interval))
    assert source.asked_at == asked_at


def test_episode_stops_after_a_partial_replan_interval():
    source = RecordingSource()
    result = run_episode(open_road_scene(), 10, source, SpeedPlanner(), SimulationConfig(duration=1.5))
    assert source.asked_at == [10, 20]
    assert result.simulated_time == pytest.approx(1.5)


@pytest.mark.parametrize("interval", [0.01, 6.0])
def test_invalid_replan_interval_is_rejected(interval):
    with pytest.raises(ValueError, match="replan interval"):
        run_episode(open_road_scene(), 10, StaticPrediction(), SpeedPlanner(), SimulationConfig(replan_interval=interval))


def test_prediction_source_is_told_where_the_simulated_vehicle_is():
    # At 10 m/s the scripted vehicle is at x = 5, 15 and 25 when it plans; the logged one is at x = 5, 10 and 15.
    source = RecordingSource()
    run_episode(open_road_scene(), 10, source, ScriptedPlanner(10.0), SimulationConfig(duration=3.0))
    assert np.array(source.told_we_are_at) == pytest.approx(np.array([[5.0, 0.0], [15.0, 0.0], [25.0, 0.0]]))


# ----------------------------------------------------------------------------- where episodes start
def starts_of(scene):
    """Episode starts chosen as the evaluation does: candidates every second from 1 s on, default settings."""
    return episode_start_steps(scene, SimulationConfig(), range(10, scene.num_steps, 10))


def test_episodes_start_four_seconds_apart_while_eight_seconds_of_scene_remain():
    # 199 steps: an episode needs steps start..start + 80, so the last candidate is 110; 10, 50 and 90 are 4 s apart.
    assert starts_of(scene_of(straight([0.0, 0.0], EAST, 8.0, 199))) == [10, 50, 90]


def test_scene_of_91_steps_gives_exactly_one_episode():
    assert starts_of(scene_of(straight([0.0, 0.0], EAST, 8.0, 91))) == [10]


def test_scene_one_step_too_short_gives_no_episode():
    assert starts_of(scene_of(straight([0.0, 0.0], EAST, 8.0, 90))) == []


def test_episodes_are_four_seconds_apart_even_when_every_step_is_a_candidate():
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, 199))
    assert episode_start_steps(scene, SimulationConfig(), range(10, 199)) == [10, 50, 90]


@pytest.mark.parametrize(
    "crawl, starts",
    [
        pytest.param(0.9, [20, 60, 100], id="0.9 m/s is too slow"),
        pytest.param(1.0, [10, 50, 90], id="1.0 m/s is enough"),
    ],
)
def test_episodes_start_only_where_the_vehicle_does_at_least_1_m_s(crawl, starts):
    speeds = np.where(np.arange(199) < 12, crawl, 8.0)  # the candidate at step 10 finds the vehicle at this speed
    assert starts_of(scene_of(eastbound(0.0, speeds))) == starts


@pytest.mark.parametrize(
    "unobserved, starts",
    [
        pytest.param(57, [60, 100], id="in the middle"),  # inside the 8 s of every candidate from 10 to 50
        pytest.param(90, [100], id="at the last step of the first candidate"),  # step 10 + 80, and inside all up to 90
    ],
)
def test_episodes_do_not_cover_a_step_where_the_vehicle_is_unobserved(unobserved, starts):
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, 199))
    scene.valid[0, unobserved] = False
    assert starts_of(scene) == starts


# ----------------------------------------------------------------------------- the oracle source
def braking_lead_scene(num_steps=80):
    """Our vehicle at 8 m/s and a lead 30 m ahead that brakes from 10 m/s at 2 m/s2 until it stops (step 50), weaving a little."""
    times = np.arange(num_steps) * DT
    scene = scene_of(straight([0.0, 0.0], EAST, 8.0, num_steps), eastbound(30.0, np.maximum(10.0 - 2.0 * times, 0.0)))
    scene.headings[1] = 0.1 * np.sin(times)
    return scene


def test_oracle_returns_the_logged_future_of_a_braking_lead():
    scene = braking_lead_scene()
    oracle = OraclePrediction().predict(scene, 10, np.array([1]), 50)
    np.testing.assert_array_equal(oracle.positions[0], scene.positions[1, 10:61])
    np.testing.assert_array_equal(oracle.headings[0], scene.headings[1, 10:61])
    # Not what its speed at step 10 suggests: 5 s later the lead is 16.4 m further on, not 40 m.
    constant = ConstantVelocityPrediction().predict(scene, 10, np.array([1]), 50)
    assert constant.positions[0, 50, 0] - oracle.positions[0, 50, 0] == pytest.approx(23.6)


def test_oracle_leaves_out_the_steps_where_the_object_is_not_observed():
    scene = braking_lead_scene()
    scene.valid[1, [25, 26]] = False
    oracle = OraclePrediction().predict(scene, 10, np.array([1]), 50)
    assert np.flatnonzero(~oracle.active[0]).tolist() == [15, 16]  # steps 25 and 26, counted from step 10


def test_oracle_leaves_out_the_steps_past_the_end_of_the_log():
    scene = braking_lead_scene(num_steps=40)
    oracle = OraclePrediction().predict(scene, 10, np.array([1]), 50)
    assert np.flatnonzero(~oracle.active[0]).tolist() == list(range(30, 51))  # the log ends 30 steps after step 10


# ----------------------------------------------------------------------------- the learned source
class NorthboundModel:
    """Stands in for the trained model: whoever it is asked about moves north at 5 m/s from now on."""

    def predict_displacements(self, rows):
        return {f"{seconds}s": np.tile([0.0, 5.0 * seconds], (len(rows), 1)) for seconds in (1, 3, 5)}


NOW = 20  # the step at which the prediction is made; our vehicle is at (16, 0)
# The objects of the scene below, by index. The model is for moving vehicles within 55 m that were observed
# during the whole last second. Each object of the second group misses that by the one thing its name says.
MODELLED = {"vehicle 30 m away": 2, "vehicle doing 0.6 m/s": 5, "vehicle 54 m away": 7, "vehicle first observed 1.0 s ago": 9}
NOT_MODELLED = {
    "pedestrian": 1,
    "cyclist": 3,
    "vehicle doing 0.4 m/s": 4,
    "vehicle 56 m away": 6,
    "vehicle first observed 0.9 s ago": 8,
    "vehicle unobserved for one step 0.5 s ago": 10,
}
EVERYBODY = np.arange(1, 11)
NORTH_AT_5_M_S = np.outer(np.arange(51) * DT, [0.0, 5.0])  # what the stand-in model above adds to a position, step by step


def neighbourhood_scene():
    """Our vehicle heading east at 8 m/s and ten objects around the place where it is at step 20."""
    num_steps = 40

    def passing(ahead, left, speed=6.0, heading=EAST):
        """Track that is `ahead` and `left` of our vehicle at step 20."""
        direction = np.array([np.cos(heading), np.sin(heading)])
        return straight(np.array([16.0 + ahead, left]) - speed * NOW * DT * direction, heading, speed, num_steps)

    scene = scene_of(
        straight([0.0, 0.0], EAST, 8.0, num_steps),
        passing(10.0, 5.0, 1.5, NORTH),  # 1: a pedestrian walking across
        passing(30.0, 0.0),  # 2: a vehicle doing 6 m/s, observed all along
        passing(15.0, -4.0, 5.0),  # 3: a cyclist
        passing(20.0, 3.5, 0.4),  # 4
        passing(20.0, -3.5, 0.6),  # 5
        passing(56.0, 3.5),  # 6: in the next lane, 56.1 m away
        passing(54.0, 0.0),  # 7
        passing(40.0, 3.5),  # 8: first observed at step 11
        passing(40.0, -3.5),  # 9: first observed at step 10
        passing(45.0, 3.5),  # 10: not observed at step 15
        types=[VEHICLE, PEDESTRIAN, VEHICLE, CYCLIST] + [VEHICLE] * 7,
    )
    scene.valid[8, :11] = False
    scene.valid[9, :10] = False
    scene.valid[10, 15] = False
    return scene


def our_pose(scene, moved_ahead=0.0):
    """Pose of our vehicle at step 20 as the simulation passes it on, optionally further along the road than the log has it."""
    return scene.positions[0, NOW] + [moved_ahead, 0.0], scene.headings[0, NOW], scene.velocities[0, NOW]


@pytest.mark.parametrize("agent", MODELLED.values(), ids=MODELLED.keys())
def test_learned_source_uses_the_model_for_a(agent):
    scene = neighbourhood_scene()
    learned = LearnedPrediction(NorthboundModel()).predict(scene, NOW, EVERYBODY, 50, ego=our_pose(scene))
    np.testing.assert_allclose(learned.positions[agent - 1], scene.positions[agent, NOW] + NORTH_AT_5_M_S)


@pytest.mark.parametrize("agent", NOT_MODELLED.values(), ids=NOT_MODELLED.keys())
def test_learned_source_falls_back_to_constant_velocity_for_a(agent):
    scene = neighbourhood_scene()
    learned = LearnedPrediction(NorthboundModel()).predict(scene, NOW, EVERYBODY, 50, ego=our_pose(scene))
    constant = ConstantVelocityPrediction().predict(scene, NOW, EVERYBODY, 50)
    np.testing.assert_array_equal(learned.positions[agent - 1], constant.positions[agent - 1])
    np.testing.assert_array_equal(learned.headings[agent - 1], constant.headings[agent - 1])


def test_learned_source_gives_each_object_the_prediction_made_for_it():
    # Asked about a pedestrian and then a vehicle, the model only sees the vehicle: its answer belongs in the second row.
    scene = neighbourhood_scene()
    pedestrian, vehicle = NOT_MODELLED["pedestrian"], MODELLED["vehicle 30 m away"]
    agents = np.array([pedestrian, vehicle])
    learned = LearnedPrediction(NorthboundModel()).predict(scene, NOW, agents, 50, ego=our_pose(scene))
    constant = ConstantVelocityPrediction().predict(scene, NOW, agents, 50)
    np.testing.assert_array_equal(learned.positions[0], constant.positions[0])
    np.testing.assert_allclose(learned.positions[1], scene.positions[vehicle, NOW] + NORTH_AT_5_M_S)


def test_learned_source_measures_the_range_from_the_pose_it_is_given():
    # In an episode our vehicle is not where the log has it. From 30 m further along the road the
    # vehicle 56 m ahead of the logged position is 26 m away, and from 30 m further back the one
    # 30 m ahead is 60 m away.
    scene = neighbourhood_scene()
    source = LearnedPrediction(NorthboundModel())
    far, near = NOT_MODELLED["vehicle 56 m away"], MODELLED["vehicle 30 m away"]
    now_in_range = source.predict(scene, NOW, np.array([far]), 50, ego=our_pose(scene, moved_ahead=30.0))
    now_out_of_range = source.predict(scene, NOW, np.array([near]), 50, ego=our_pose(scene, moved_ahead=-30.0))
    assert now_in_range.positions[0, 10] == pytest.approx(scene.positions[far, NOW] + [0.0, 5.0])  # the model: 5 m north
    assert now_out_of_range.positions[0, 10] == pytest.approx(scene.positions[near, NOW] + [6.0, 0.0])  # 6 m/s east


# ----------------------------------------------------------------------------- overlap of boxes
STRAIGHT_CAR = ([0.0, 0.0], EAST, CAR)
# Distance from the origin, along the diagonal, at which the rear of a car rotated 45 degrees touches
# the corner (2.4, 1.0) of the car above: half its length plus how far that corner reaches along the diagonal.
TOUCHING = CAR[0] / 2 + (CAR[0] / 2 + CAR[1] / 2) / np.sqrt(2)
BOTH_ORDERS = pytest.mark.parametrize("swap", [False, True], ids=["straight car first", "other box first"])


def rotated_car(centre):
    return (centre, np.pi / 4, CAR)


def on_diagonal(distance):
    """Centre `distance` metres from the origin along the diagonal and 1 m to the right of it."""
    return (np.array([distance, distance]) + [1.0, -1.0]) / np.sqrt(2)


def overlap(first, second, swap):
    return bool(boxes_overlap(*second, *first) if swap else boxes_overlap(*first, *second))


@BOTH_ORDERS
def test_rotated_box_beside_a_corner_does_not_overlap(swap):
    # Seen along x and along y the two cars overlap; only a side direction of the rotated one tells them apart.
    assert not overlap(STRAIGHT_CAR, rotated_car([4.4, 2.6]), swap)


@BOTH_ORDERS
def test_rotated_box_half_a_metre_closer_to_the_corner_overlaps(swap):
    assert overlap(STRAIGHT_CAR, rotated_car([4.05, 2.25]), swap)


@BOTH_ORDERS
@pytest.mark.parametrize(
    "gap, expected",
    [pytest.param(-0.001, True, id="1 mm into the corner"), pytest.param(0.001, False, id="1 mm clear of the corner")],
)
def test_overlap_of_a_rotated_box_changes_exactly_where_it_touches_the_corner(gap, expected, swap):
    assert overlap(STRAIGHT_CAR, rotated_car(on_diagonal(TOUCHING + gap)), swap) == expected


@BOTH_ORDERS
def test_long_box_overlaps_where_a_car_sized_one_would_not(swap):
    # A 12 m truck in line with the car, 8 m between the centres: half the car (2.4 m) and half the truck (6 m) meet.
    assert overlap(STRAIGHT_CAR, ([8.0, 0.0], EAST, TRUCK), swap)


@BOTH_ORDERS
def test_small_box_is_clear_where_a_car_sized_one_would_overlap(swap):
    # Something 0.8 m long (a pedestrian) centred 3 m ahead of the car's centre: 0.2 m clear of its front bumper.
    assert not overlap(STRAIGHT_CAR, ([3.0, 0.0], EAST, np.array([0.8, 0.8])), swap)
