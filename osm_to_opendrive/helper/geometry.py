import logging
import math

import numpy as np

logger = logging.getLogger(__name__)


def get_angle(line1, line2):
    v1 = np.array(line1[1]) - np.array(line1[0])
    v2 = np.array(line2[1]) - np.array(line2[0])

    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2 / np.linalg.norm(v2)

    angle_rad = np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))

    return angle_rad


def segment_left_normal(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length == 0.0:
        return (0.0, 0.0)
    return (-dy / length, dx / length)


def project_point_to_segment_signed(
    point: tuple[float, float],
    p0: tuple[float, float],
    p1: tuple[float, float],
) -> tuple[float, float, float, float]:
    seg_x = p1[0] - p0[0]
    seg_y = p1[1] - p0[1]
    seg_len2 = seg_x * seg_x + seg_y * seg_y

    if seg_len2 <= 1e-12:
        dx = point[0] - p0[0]
        dy = point[1] - p0[1]
        return 0.0, p0[0], p0[1], math.hypot(dx, dy)

    rel_x = point[0] - p0[0]
    rel_y = point[1] - p0[1]

    t = (rel_x * seg_x + rel_y * seg_y) / seg_len2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0

    proj_x = p0[0] + t * seg_x
    proj_y = p0[1] + t * seg_y

    left_nx, left_ny = segment_left_normal(p0, p1)
    signed_lat = (point[0] - proj_x) * left_nx + (point[1] - proj_y) * left_ny

    return t, proj_x, proj_y, signed_lat
