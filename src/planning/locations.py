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

    Match overlapping runs of `min_lane_points` consecutive points, even when a lane's ends
    are cropped. A translation needs support from distinct lanes in both scenes.
    """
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


def assert_disjoint(train: Iterable, test: Iterable, what: str = "cenas") -> None:
    """Stops with an error if anything is on both sides of a split. Every training script calls it."""
    shared = set(train) & set(test)
    if shared:
        example = sorted(map(str, shared))[:3]
        raise ValueError(f"Fuga de informação: {len(shared)} {what} estão no treino e no teste ao mesmo tempo (por exemplo {example}).")
