"""
Scenes recorded at the same place, and the check that keeps training and test apart.

Different scenes can show the same junction at different moments. Their coordinates do not
tell: each recording may have its own origin. The map does: a lane has the same shape wherever
the origin is. Two scenes are taken to be at the same place when they share several lanes of
identical shape whose positions differ by the same shift. Places are the unit for splitting
data and for confidence intervals: scenes of one place go together.
"""

from __future__ import annotations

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
    # Every run of points ("window") gets a shape number, in order of first appearance.
    shape_numbers: dict[bytes, int] = {}
    shape, owner, lane_of, starts = [], [], [], []
    for index, scene in enumerate(scenes):
        lanes = [(i, lane.polyline) for i, lane in enumerate(scene.lanes) if len(lane.polyline) >= min_lane_points]
        if not lanes:
            continue
        counts = np.array([len(polyline) - min_lane_points + 1 for _, polyline in lanes])
        offsets = np.cumsum([0] + [len(polyline) for _, polyline in lanes[:-1]])
        first = np.repeat(offsets - (np.cumsum(counts) - counts), counts) + np.arange(counts.sum())
        points = np.concatenate([polyline for _, polyline in lanes])[first[:, None] + np.arange(min_lane_points)]
        codes = np.ascontiguousarray(np.rint((points - points[:, :1]) * 10**shape_precision).astype(np.int64))
        data, size = codes.tobytes(), codes[0].nbytes
        shape += [shape_numbers.setdefault(data[i : i + size], len(shape_numbers)) for i in range(0, len(data), size)]
        owner.append(np.full(len(codes), index, dtype=np.int64))
        lane_of.append(np.repeat(np.array([i for i, _ in lanes], dtype=np.int64), counts))
        starts.append(points[:, 0])
    if not shape:
        return {scene.scenario_id: i for i, scene in enumerate(scenes)}
    shape, owner, lane_of = np.array(shape, dtype=np.int64), np.concatenate(owner), np.concatenate(lane_of)
    start_x, start_y = np.concatenate(starts).T

    # Windows sorted by shape and scene: those of later scenes with the same shape follow each window.
    order = np.lexsort((owner, shape))
    shape, owner, lane_of, start_x, start_y = shape[order], owner[order], lane_of[order], start_x[order], start_y[order]
    key = shape * len(scenes) + owner
    partners_from = np.searchsorted(key, key, side="right")
    partners_to = np.searchsorted(key, (shape + 1) * len(scenes), side="left")

    # Pairs of scenes are compared shape by shape, in order of first appearance, and a pair is
    # joined at the first shape by which one translation cell holds `min_shared_lanes` distinct
    # lanes of each scene. Every matching pair of windows is turned into a cell at once, in NumPy,
    # and each pair of scenes keeps that shape number; joining the pairs in that order is what a
    # loop over shapes and pairs would do, so it gives the same groups and group numbers. Pairs
    # joined at the same shape go in order of (first scene, second scene), as in that loop.
    never = len(shape_numbers)
    needed = max(min_shared_lanes, 1)  # lanes are counted before the check: below one, any match joins
    links = []
    for a in range(len(scenes)):
        rows_a = np.flatnonzero(owner == a)
        count = partners_to[rows_a] - partners_from[rows_a]
        rows_a, count = rows_a[count > 0], count[count > 0]
        if not len(rows_a):
            continue
        first = np.cumsum(count) - count
        rows_b = np.repeat(partners_from[rows_a] - first, count) + np.arange(count.sum())
        rows_a = np.repeat(rows_a, count)
        # Number the (later scene, cell) pairs, the later scene first.
        partner = owner[rows_b]
        shift_x = (start_x[rows_b] - start_x[rows_a]) / shift_tolerance
        shift_y = (start_y[rows_b] - start_y[rows_a]) / shift_tolerance
        if not (np.all(np.abs(shift_x) < 2.0**63) and np.all(np.abs(shift_y) < 2.0**63)):
            raise ValueError("shift_tolerance too small for these coordinates (or a point is not finite): the cells do not fit in 64-bit integers")
        cell_x, cell_y = np.rint(shift_x).astype(np.int64), np.rint(shift_y).astype(np.int64)
        order = _sort_order(partner, cell_x, cell_y)
        new_cell = _starts(partner[order], cell_x[order], cell_y[order])
        cell = np.empty(len(order), dtype=np.int64)
        cell[order] = np.cumsum(new_cell) - 1
        partner = partner[order][new_cell]
        when_a = _when_enough_lanes(cell, lane_of[rows_a], shape[rows_a], needed, never)
        when_b = _when_enough_lanes(cell, lane_of[rows_b], shape[rows_b], needed, never)
        partner_starts = np.flatnonzero(_starts(partner))
        when = np.minimum.reduceat(np.maximum(when_a, when_b), partner_starts)
        links += [(int(w), a, int(p)) for w, p in zip(when, partner[partner_starts]) if w < never]

    parent = list(range(len(scenes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, a, b in sorted(links):
        if root(a) != root(b):
            parent[root(a)] = root(b)
    return {scene.scenario_id: root(i) for i, scene in enumerate(scenes)}


def _starts(*columns: np.ndarray) -> np.ndarray:
    """True where a sorted row differs from the previous one."""
    new = np.zeros(len(columns[0]), dtype=bool)
    new[0] = True
    for column in columns:
        new[1:] |= column[1:] != column[:-1]
    return new


def _sort_order(*columns: np.ndarray) -> np.ndarray:
    """Order that sorts integer rows by the first column, then the next: one packed key when it fits in 64 bits."""
    key, combinations = np.zeros(len(columns[0]), dtype=np.int64), 1
    for column in columns:
        low = int(column.min())
        span = int(column.max()) - low + 1
        combinations *= span
        if combinations >= 2**63:
            return np.lexsort(columns[::-1])
        key = key * span + (column - low)
    return np.argsort(key)


def _when_enough_lanes(cell: np.ndarray, lane: np.ndarray, shape: np.ndarray, needed: int, never: int) -> np.ndarray:
    """For cells numbered 0, 1, ...: the shape number by which `needed` distinct lanes had reached each one, or `never`."""
    order = _sort_order(cell, lane, shape)
    first = _starts(cell[order], lane[order])  # each lane once, with the first shape that brought it
    cell, shape = cell[order][first], shape[order][first]
    order = _sort_order(cell, shape)
    cell, shape = cell[order], shape[order]
    cell_start = np.flatnonzero(_starts(cell))
    lanes_in_cell = np.diff(np.append(cell_start, len(cell)))
    when = np.full(len(cell_start), never)
    enough = lanes_in_cell >= needed
    when[enough] = shape[cell_start[enough] + needed - 1]
    return when


def assert_disjoint(train: Iterable, test: Iterable, what: str = "cenas") -> None:
    """Stops with an error if anything is on both sides of a split. Every training script calls it."""
    shared = set(train) & set(test)
    if shared:
        example = sorted(map(str, shared))[:3]
        raise ValueError(f"Fuga de informação: {len(shared)} {what} estão no treino e no teste ao mesmo tempo (por exemplo {example}).")
