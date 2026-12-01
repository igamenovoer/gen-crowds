"""Exact Euclidean distances for batches of line segments in three dimensions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _point_segment_distance_sq(point, start, direction):
    length_sq = _dot(direction, direction)
    projection = _dot(point - start, direction)
    parameter = np.divide(
        projection, length_sq, out=np.zeros_like(projection), where=length_sq > 0
    )
    delta = (point - start) - np.clip(parameter, 0, 1)[..., None] * direction
    return _dot(delta, delta)


def segment_segment_distance(
    p0: ArrayLike, p1: ArrayLike, q0: ArrayLike, q1: ArrayLike
) -> NDArray[np.float64]:
    """Return the shortest distance between finite segments, broadcasting leading dimensions."""
    points = [np.asarray(p, dtype=np.float64) for p in (p0, p1, q0, q1)]
    if any(p.ndim == 0 or p.shape[-1] != 3 for p in points):
        raise ValueError("Segment endpoints must have shape (..., 3)")
    p0, p1, q0, q1 = np.broadcast_arrays(*points)
    u, v = p1 - p0, q1 - q0
    # The minimum on the boundary of the parameter square is one of the four
    # endpoint projections. This also covers parallel and zero-length segments.
    boundary = np.minimum.reduce(
        [
            _point_segment_distance_sq(p0, q0, v),
            _point_segment_distance_sq(p1, q0, v),
            _point_segment_distance_sq(q0, p0, u),
            _point_segment_distance_sq(q1, p0, u),
        ]
    )
    normal = np.cross(u, v)
    denominator = _dot(normal, normal)
    between = q0 - p0
    s_num = _dot(np.cross(between, v), normal)
    t_num = _dot(np.cross(between, u), normal)
    interior = (
        (denominator > 0)
        & (s_num >= 0)
        & (s_num <= denominator)
        & (t_num >= 0)
        & (t_num <= denominator)
    )
    signed_height = _dot(between, normal)
    line_sq = np.divide(
        signed_height**2, denominator, out=np.array(boundary, copy=True), where=interior
    )
    return np.sqrt(np.minimum(line_sq, boundary))
