"""
Scenes recorded at the same place, and the check that keeps training and test apart.

Different scenes can show the same junction at different moments. Their coordinates do not
tell: each recording may have its own origin. The map does: a lane has the same shape wherever
the origin is. Two scenes are taken to be at the same place when they share several lanes of
identical shape whose positions differ by the same shift. Places are the unit for splitting
data and for confidence intervals: scenes of one place go together.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

from src.planning.scene_log import SceneLog


def location_groups(
    scenes: Sequence[SceneLog],
    min_shared_lanes: int = 5,
    min_lane_points: int = 12,
    shape_precision: int = 2,
    shift_tolerance: float = 0.05,
) -> dict[str, int]:
    """
    Place of each scene: {scenario_id: group number}. Scenes of the same place get the same number.

    A lane is identified by its shape (its points relative to its first point, rounded to
    `shape_precision` decimals); short lanes are ignored because many of them look alike. Two
    scenes are linked when at least `min_shared_lanes` shared lanes agree, within
    `shift_tolerance` metres, on the shift between the two maps. Links are transitive.
    """
    lanes_of = []
    for scene in scenes:
        shapes = {}
        for lane in scene.lanes:
            if len(lane.polyline) >= min_lane_points:
                shapes[np.round(lane.polyline - lane.polyline[0], shape_precision).tobytes()] = lane.polyline[0]
        lanes_of.append(shapes)
    owners = defaultdict(list)
    for index, shapes in enumerate(lanes_of):
        for shape in shapes:
            owners[shape].append(index)
    shifts = defaultdict(list)
    for shape, indices in owners.items():
        for i, a in enumerate(indices):
            for b in indices[i + 1 :]:
                shifts[(a, b)].append(lanes_of[b][shape] - lanes_of[a][shape])

    parent = list(range(len(scenes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), values in shifts.items():
        values = np.asarray(values)
        agreeing = np.hypot(*(values - np.median(values, axis=0)).T) < shift_tolerance
        if agreeing.sum() >= min_shared_lanes:
            parent[root(a)] = root(b)
    return {scene.scenario_id: root(i) for i, scene in enumerate(scenes)}


def assert_disjoint(train: Iterable, test: Iterable, what: str = "cenas") -> None:
    """Stops with an error if anything is on both sides of a split. Every training script calls it."""
    shared = set(train) & set(test)
    if shared:
        example = sorted(map(str, shared))[:3]
        raise ValueError(f"Fuga de informação: {len(shared)} {what} estão no treino e no teste ao mesmo tempo (por exemplo {example}).")
