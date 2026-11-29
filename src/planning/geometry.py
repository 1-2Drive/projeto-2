"""
Geometry used by the planner and by the collision checks: oriented boxes and a reference path.

Everything is vectorised with NumPy broadcasting, so the same functions serve a single
pair of boxes and a whole grid of (ego position, obstacle, time step) combinations.
"""

from __future__ import annotations

import numpy as np


def boxes_overlap(center_a, heading_a, size_a, center_b, heading_b, size_b) -> np.ndarray:
    """
    Do two oriented rectangles overlap? Separating axis theorem: two convex shapes are apart
    if and only if some axis exists on which their projections do not touch. For rectangles
    it is enough to test the four side directions.

    center_*: (..., 2); heading_*: (...); size_*: (..., 2) as (length, width).
    Inputs broadcast against each other; the result has the broadcast shape.
    """
    center_a, center_b = np.asarray(center_a, float), np.asarray(center_b, float)
    heading_a, heading_b = np.asarray(heading_a, float), np.asarray(heading_b, float)
    half_a, half_b = np.asarray(size_a, float) / 2.0, np.asarray(size_b, float) / 2.0

    delta = center_b - center_a
    cos_a, sin_a = np.cos(heading_a), np.sin(heading_a)
    cos_b, sin_b = np.cos(heading_b), np.sin(heading_b)
    # Unit vectors along the length and the width of each box.
    axes_a = (np.stack([cos_a, sin_a], -1), np.stack([-sin_a, cos_a], -1))
    axes_b = (np.stack([cos_b, sin_b], -1), np.stack([-sin_b, cos_b], -1))

    separated = np.zeros(np.broadcast(delta[..., 0], heading_a, heading_b).shape, dtype=bool)
    for axis in axes_a + axes_b:
        distance = np.abs(np.sum(delta * axis, -1))
        reach_a = half_a[..., 0] * np.abs(np.sum(axes_a[0] * axis, -1)) + half_a[..., 1] * np.abs(np.sum(axes_a[1] * axis, -1))
        reach_b = half_b[..., 0] * np.abs(np.sum(axes_b[0] * axis, -1)) + half_b[..., 1] * np.abs(np.sum(axes_b[1] * axis, -1))
        separated |= distance > reach_a + reach_b
    return ~separated


class ReferencePath:
    """
    A path the vehicle drives along, addressed by the distance travelled `s`.

    The planner only chooses the speed along this path (path-velocity decomposition), so it
    needs position, heading and curvature as functions of `s`. Past the last point the path
    continues straight, which lets a plan drive further than the recorded trajectory did.
    """

    def __init__(self, points: np.ndarray, min_spacing: float = 0.05):
        points = np.asarray(points, float)
        # Drop points that are (almost) on top of the previous one: a stopped vehicle repeats positions.
        keep = [0]
        for i in range(1, len(points)):
            if np.hypot(*(points[i] - points[keep[-1]])) >= min_spacing:
                keep.append(i)
        self.kept = np.asarray(keep)  # indices of the input points that became path vertices
        self.points = points[keep]
        segments = np.diff(self.points, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(segments[:, 0], segments[:, 1]))])
        self.length = float(self.s[-1])
        if len(self.points) > 1:
            self._segment_heading = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
        else:
            self._segment_heading = np.zeros(1)

    @classmethod
    def from_pose(cls, position, heading: float, length: float) -> ReferencePath:
        """A straight path, used when there is no recorded movement to follow."""
        direction = np.array([np.cos(heading), np.sin(heading)])
        return cls(np.array([position, np.asarray(position, float) + length * direction]))

    def heading(self, s) -> np.ndarray:
        """Heading at distance s, interpolated between segment directions so it turns smoothly."""
        s = np.asarray(s, float)
        if len(self.points) < 3:
            return np.full(s.shape, self._segment_heading[0])
        mid = (self.s[:-1] + self.s[1:]) / 2.0
        return np.interp(s, mid, self._segment_heading)

    def position(self, s, offset=None) -> np.ndarray:
        """Point at distance s along the path, moved `offset` metres to the left of it (Frenet coordinates)."""
        s = np.asarray(s, float)
        inside = np.clip(s, 0.0, self.length)
        xy = np.stack([np.interp(inside, self.s, self.points[:, 0]), np.interp(inside, self.s, self.points[:, 1])], -1)
        beyond = np.maximum(s - self.length, 0.0)
        end_heading = self._segment_heading[-1]
        xy = xy + beyond[..., None] * np.array([np.cos(end_heading), np.sin(end_heading)])
        if offset is None:
            return xy
        heading = self.heading(s)
        left = np.stack([-np.sin(heading), np.cos(heading)], -1)
        return xy + np.asarray(offset, float)[..., None] * left

    def frenet(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Station and signed distance to the left of the path, for many points at once (measured from the closest path vertex)."""
        points = np.asarray(points, float)
        nearest = np.argmin(np.hypot(points[:, None, 0] - self.points[None, :, 0], points[:, None, 1] - self.points[None, :, 1]), axis=1)
        heading = self.heading(self.s[nearest])
        delta = points - self.points[nearest]
        along = np.cos(heading) * delta[:, 0] + np.sin(heading) * delta[:, 1]
        return self.s[nearest] + along, -np.sin(heading) * delta[:, 0] + np.cos(heading) * delta[:, 1]

    def curvature(self, s, window: float) -> np.ndarray:
        """Change of heading per metre, measured over a window centred on s."""
        s = np.asarray(s, float)
        return np.abs(self.heading(s + window / 2.0) - self.heading(s - window / 2.0)) / window

    def project(self, point) -> tuple[float, float]:
        """
        Closest point of the path to `point`: its distance along the path and how far `point` is from it.
        The straight continuation after the last point counts as part of the path.
        """
        point = np.asarray(point, float)
        if len(self.points) < 2:
            return 0.0, float(np.hypot(*(point - self.points[0])))
        starts, vectors = self.points[:-1], np.diff(self.points, axis=0)
        lengths = np.diff(self.s)
        along = np.clip(np.sum((point - starts) * vectors, axis=1) / lengths**2, 0.0, 1.0)
        distances = np.hypot(*(starts + along[:, None] * vectors - point).T)
        i = int(np.argmin(distances))
        station, distance = float(self.s[i] + along[i] * lengths[i]), float(distances[i])
        end_direction = vectors[-1] / lengths[-1]
        beyond = float(np.dot(point - self.points[-1], end_direction))
        if beyond > 0:
            lateral = float(np.hypot(*(point - self.points[-1] - beyond * end_direction)))
            if lateral < distance:
                return self.length + beyond, lateral
        return station, distance
