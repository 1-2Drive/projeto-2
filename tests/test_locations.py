"""
`location_groups` must stay as it was at commit 3e17d36, only faster.

`_reference_location_groups` is a verbatim copy of that version: the slow oracle. The group
numbers are compared too, not only the partition: the evaluation splits folds with
`GroupKFold`, which breaks ties by group number.
"""

import hashlib
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from src.planning.locations import location_groups
from src.planning.scene_log import Lane, SceneLog, load_scene_logs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEV_SCENES = PROJECT_ROOT / "data" / "processed" / "planning_scenes.pkl"
DEV_REFERENCE = PROJECT_ROOT / "data" / "processed" / "location_groups_reference.json"


def _reference_location_groups(scenes, min_shared_lanes=5, min_lane_points=12, shape_precision=2, shift_tolerance=0.05):
    """`location_groups` as it was at commit 3e17d36."""
    owners = defaultdict(lambda: defaultdict(list))
    for index, scene in enumerate(scenes):
        for lane_index, lane in enumerate(scene.lanes):
            for start in range(len(lane.polyline) - min_lane_points + 1):
                points = lane.polyline[start : start + min_lane_points]
                shape = np.rint((points - points[0]) * 10**shape_precision).astype(np.int64).tobytes()
                owners[shape][index].append((lane_index, points[0]))

    parent = list(range(len(scenes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    shifts = defaultdict(dict)
    for by_scene in owners.values():
        indices = list(by_scene)
        for i, a in enumerate(indices):
            for b in indices[i + 1 :]:
                if root(a) == root(b):
                    continue
                buckets = shifts[(a, b)]
                for lane_a, point_a in by_scene[a]:
                    for lane_b, point_b in by_scene[b]:
                        dx, dy = point_b - point_a
                        cell = (round(dx / shift_tolerance), round(dy / shift_tolerance))
                        left, right = buckets.setdefault(cell, (set(), set()))
                        left.add(lane_a)
                        right.add(lane_b)
                        if min(len(left), len(right)) >= min_shared_lanes:
                            parent[root(a)] = root(b)
                            del shifts[(a, b)]
                            break
                    if root(a) == root(b):
                        break
    return {scene.scenario_id: root(i) for i, scene in enumerate(scenes)}


def scene_with(name, polylines):
    """A scene that has only a map: one lane per polyline."""
    return SceneLog(
        scenario_id=name,
        dt=0.1,
        track_ids=np.zeros(0, dtype=int),
        object_types=np.zeros(0, dtype=int),
        positions=np.zeros((0, 1, 2)),
        headings=np.zeros((0, 1)),
        velocities=np.zeros((0, 1, 2)),
        sizes=np.zeros((0, 2)),
        valid=np.zeros((0, 1), dtype=bool),
        ego_index=0,
        lanes=[Lane(i, np.asarray(points, dtype=float), 10.0) for i, points in enumerate(polylines)],
    )


def partition(groups):
    by_group = defaultdict(set)
    for scene, group in groups.items():
        by_group[group].add(scene)
    return {frozenset(scenes) for scenes in by_group.values()}


def lane_of_kind(rng, kind, num_points):
    steps = np.arange(num_points)[:, None]
    if kind == "straight":  # every straight lane with this heading and spacing has the same shape
        return steps * np.array([0.5, 0.0])
    if kind == "diagonal":
        return steps * np.array([0.3, 0.4])
    if kind == "arc":
        radius = rng.uniform(8.0, 40.0)
        angle = steps[:, 0] * 0.5 / radius
        return radius * np.column_stack([np.sin(angle), 1.0 - np.cos(angle)])
    return np.cumsum(rng.normal(scale=0.5, size=(num_points, 2)), axis=0)  # curved, unlike any other


PARAMETER_SETS = [
    {},  # defaults
    {"min_shared_lanes": 2, "min_lane_points": 5, "shape_precision": 1, "shift_tolerance": 0.5},
    {"min_shared_lanes": 3, "min_lane_points": 8, "shape_precision": 2, "shift_tolerance": 0.05},
    {"min_shared_lanes": 1, "min_lane_points": 6, "shape_precision": 3, "shift_tolerance": 0.01},
    {"min_shared_lanes": 3, "min_lane_points": 6, "shape_precision": 2, "shift_tolerance": 1e-9},  # cells too many to pack in 64 bits
    {"min_shared_lanes": 0, "min_lane_points": 6, "shape_precision": 2, "shift_tolerance": 0.05},  # any matching window links
]
DEFAULTS = {"min_shared_lanes": 5, "min_lane_points": 12, "shape_precision": 2, "shift_tolerance": 0.05}


def random_scene_set(rng, params):
    """
    A few places and scenes that show some of their lanes, each scene with its own origin.

    Scenes take around `min_shared_lanes` lanes of a place (one less, exactly, one more), so some
    pairs link and others do not, and three scenes of one place can link only through the middle
    one. Lanes are cropped at either end, some shifted by about `shift_tolerance`, some repeated,
    some too short to have a window, and some scenes have no lanes at all.
    """
    needed = params["min_shared_lanes"]
    window = params["min_lane_points"]
    tolerance = params["shift_tolerance"]
    kinds = ["straight", "diagonal", "arc", "curved"]
    places = []
    for _ in range(rng.integers(1, 4)):
        lanes = [lane_of_kind(rng, rng.choice(kinds), int(rng.integers(window + 2, window + 18))) for _ in range(rng.integers(needed + 1, needed + 5))]
        places.append([lane + rng.uniform(-40.0, 40.0, size=2) for lane in lanes])

    scenes, origins = [], []
    for index in range(rng.integers(2, 7)):
        place = places[rng.integers(len(places))]
        if rng.random() < 0.05:
            scenes.append(scene_with(f"s{index}", []))
            continue
        how_many = int(np.clip(needed + rng.integers(-1, 3), 1, len(place)))
        chosen = rng.choice(len(place), size=how_many, replace=False)
        origin = origins[rng.integers(len(origins))] if origins and rng.random() < 0.2 else rng.uniform(-5000.0, 5000.0, size=2)
        origins.append(origin)
        polylines = []
        for lane_index in chosen:
            lane = place[lane_index] + origin
            if rng.random() < 0.15:
                lane = lane + rng.uniform(-1.5, 1.5, size=2) * tolerance
            lane = lane[rng.integers(0, 3) : len(lane) - rng.integers(0, 3)]
            polylines.append(lane)
            if rng.random() < 0.1:  # the same lane twice in one scene
                polylines.append(lane[rng.integers(0, 2) :])
        if rng.random() < 0.1:
            polylines.append(lane_of_kind(rng, "straight", window - 1) + origin)
        rng.shuffle(polylines)
        scenes.append(scene_with(f"s{index}", polylines))
    return scenes


def test_same_places_and_group_numbers_as_the_original_on_random_maps():
    rng = np.random.default_rng(7)
    linked_groups = singletons = chains = 0
    for case in range(80):
        params = {**DEFAULTS, **PARAMETER_SETS[case % len(PARAMETER_SETS)]}
        scenes = random_scene_set(rng, params)
        expected = _reference_location_groups(scenes, **params)
        got = location_groups(scenes, **params)
        assert partition(got) == partition(expected), f"case {case}, {params}"
        assert got == expected, f"case {case}, {params}: same places but different group numbers"

        by_id = {scene.scenario_id: scene for scene in scenes}
        for group in partition(expected):
            linked_groups += len(group) > 1
            singletons += len(group) == 1
            # A chain: two scenes of one place that would not link on their own.
            for a, b in itertools.combinations(sorted(group), 2):
                alone = _reference_location_groups([by_id[a], by_id[b]], **params)
                if alone[a] != alone[b]:
                    chains += 1
                    break
    # The random sets must exercise both outcomes and transitivity, or the comparison proves little.
    assert linked_groups >= 20 and singletons >= 20 and chains >= 3, (linked_groups, singletons, chains)


def test_group_numbers_follow_the_original_order_when_several_pairs_join_on_the_same_shape():
    """Few shapes, repeated a lot: many pairs join at the same shape, and their order sets the numbers."""
    rng = np.random.default_rng(11)
    templates = [np.cumsum(rng.normal(size=(4, 2)), axis=0) for _ in range(3)]
    for case in range(4000):
        scenes = [
            scene_with(f"s{k}", [templates[rng.integers(len(templates))] + rng.integers(0, 3, size=2) * 10.0 for _ in range(rng.integers(1, 5))])
            for k in range(rng.integers(4, 7))
        ]
        params = {"min_shared_lanes": int(rng.integers(1, 3)), "min_lane_points": 4, "shift_tolerance": 1.0}
        assert location_groups(scenes, **params) == _reference_location_groups(scenes, **params), f"case {case}"


def test_a_tolerance_too_small_for_the_coordinates_is_refused():
    """Cells beyond 64-bit integers would all collapse into one and join unrelated scenes."""
    lanes = [np.cumsum(np.ones((15, 2)), axis=0) * (i + 1) for i in range(6)]
    here = scene_with("a", lanes)
    there = scene_with("b", [lane + 1000.0 + i for i, lane in enumerate(lanes)])
    with pytest.raises(ValueError, match="shift_tolerance"):
        location_groups([here, there], shift_tolerance=1e-17)


@pytest.mark.parametrize("shared", [4, 5, 6])
def test_scenes_link_only_when_they_share_enough_lanes(shared):
    rng = np.random.default_rng(3)
    lanes = [np.cumsum(rng.normal(size=(20, 2)), axis=0) for _ in range(12)]
    here = scene_with("a", lanes[:6])
    there = scene_with("b", [lane + np.array([731.4, -52.9]) for lane in lanes[6 - shared : 12 - shared]])
    groups = location_groups([here, there])
    assert (groups["a"] == groups["b"]) == (shared >= 5)


def test_a_shift_larger_than_the_tolerance_is_another_place():
    rng = np.random.default_rng(4)
    lanes = [np.cumsum(rng.normal(size=(20, 2)), axis=0) for _ in range(6)]
    shift = np.array([100.0, 0.0])
    same = scene_with("same", [lane + shift for lane in lanes])
    # Each lane moved by its own amount, all more than the tolerance apart: no common translation.
    moved = scene_with("moved", [lane + shift + np.array([0.2 * i, 0.0]) for i, lane in enumerate(lanes)])
    groups = location_groups([scene_with("a", lanes), same, moved])
    assert groups["a"] == groups["same"] != groups["moved"]


def test_many_long_straight_lanes_are_grouped_quickly():
    """
    Straight lanes all share one shape, so every window of one scene matches every window of
    the others. Four lanes per scene are fewer than `min_shared_lanes`: no pair links, nothing
    stops early. The version of 3e17d36 took 16 s here; this one under 1 s.
    """
    rng = np.random.default_rng(2)
    straight = lane_of_kind(rng, "straight", 111)
    scenes = [scene_with(f"s{i}", [straight + rng.uniform(-500.0, 500.0, size=2) for _ in range(4)]) for i in range(6)]
    start = time.perf_counter()
    groups = location_groups(scenes)
    elapsed = time.perf_counter() - start
    assert len(set(groups.values())) == len(scenes)
    assert elapsed < 5.0, f"took {elapsed:.1f} s"


@pytest.mark.skipif(
    not (DEV_SCENES.exists() and DEV_REFERENCE.exists()),
    reason="needs data/processed/planning_scenes.pkl and data/processed/location_groups_reference.json (the output of the 3e17d36 version on those scenes)",
)
def test_dev_scenes_get_the_places_and_numbers_of_the_original_version():
    reference = json.loads(DEV_REFERENCE.read_text())
    scenes = load_scene_logs(DEV_SCENES)
    got = {hashlib.sha256(scene_id.encode()).hexdigest(): group for scene_id, group in location_groups(scenes).items()}
    assert partition(got) == partition(reference["groups"])
    assert got == reference["groups"]
    assert len(set(got.values())) == reference["num_groups"]
