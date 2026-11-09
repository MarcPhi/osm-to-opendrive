import math
from statistics import median

from osm_to_opendrive.helper.polyline import Polyline
from osm_to_opendrive.opendrive.opendrive import Elevation, ElevationProfile


def _height_at_s(cumulative_s: list[float], heights: list[float], query_s: float) -> float:
    if not heights:
        return 0.0
    if query_s <= cumulative_s[0]:
        return heights[0]
    for idx in range(len(heights)):
        if cumulative_s[idx] <= query_s <= cumulative_s[idx + 1] + 1e-9:
            return heights[idx]
    return heights[-1]


def build_trimmed_height_samples(
    center_polyline: Polyline,
    heights: list[float],
    height_fixed: list[bool] | None,
    start_trim: float,
    end_trim: float,
) -> list[tuple[float, float, bool]]:
    seg_lengths = [
        math.hypot(
            center_polyline[i + 1][0] - center_polyline[i][0],
            center_polyline[i + 1][1] - center_polyline[i][1],
        )
        for i in range(len(center_polyline) - 1)
    ]
    total_length = sum(seg_lengths)

    start_s = max(0.0, float(start_trim))
    end_s = min(total_length, total_length - max(0.0, float(end_trim)))
    if end_s <= start_s + 1e-6:
        z0 = float(heights[0]) if heights else 0.0
        is_fixed = bool(height_fixed[0]) if height_fixed else False
        return [(0.0, z0, is_fixed)]

    cumulative_s = [0.0]
    for length in seg_lengths:
        cumulative_s.append(cumulative_s[-1] + length)

    points: list[tuple[float, float, bool]] = []

    start_height = _height_at_s(cumulative_s, heights, start_s)
    end_height = _height_at_s(cumulative_s, heights, end_s)
    start_idx = (
        max(
            0,
            min(
                len(height_fixed) - 1,
                next(
                    (i for i in range(len(heights)) if cumulative_s[i] <= start_s <= cumulative_s[i + 1] + 1e-9),
                    0,
                ),
            ),
        )
        if height_fixed
        else 0
    )
    end_idx = (
        max(
            0,
            min(
                len(height_fixed) - 1,
                next(
                    (i for i in range(len(heights)) if cumulative_s[i] <= end_s <= cumulative_s[i + 1] + 1e-9),
                    len(heights) - 1,
                ),
            ),
        )
        if height_fixed
        else 0
    )
    points.append((0.0, start_height, height_fixed[start_idx] if height_fixed else False))

    for idx, seg_h in enumerate(heights):
        seg_s0 = cumulative_s[idx]
        seg_s1 = cumulative_s[idx + 1]
        overlap_s0 = max(seg_s0, start_s)
        overlap_s1 = min(seg_s1, end_s)
        if overlap_s1 <= overlap_s0 + 1e-9:
            continue
        z = float(seg_h)
        fixed = height_fixed[idx]
        points.append((overlap_s0 - start_s, z, fixed))
        points.append((overlap_s1 - start_s, z, fixed))

    points.append((end_s - start_s, end_height, height_fixed[end_idx] if height_fixed else False))

    points.sort(key=lambda p: p[0])
    deduped: list[tuple[float, float, bool]] = []
    for s, z, fixed in points:
        if not deduped:
            deduped.append((s, z, fixed))
            continue
        prev_s, prev_z, prev_fixed = deduped[-1]
        if abs(s - prev_s) <= 1e-6:
            if fixed and not prev_fixed:
                deduped[-1] = (prev_s, z, True)
            elif fixed == prev_fixed:
                deduped[-1] = (prev_s, z, fixed)
            continue
        if abs(z - prev_z) <= 1e-9 and fixed == prev_fixed and not fixed and not prev_fixed:
            continue
        deduped.append((s, z, fixed))

    if deduped[0][0] > 1e-6:
        deduped.insert(0, (0.0, deduped[0][1], deduped[0][2]))

    length = end_s - start_s
    if deduped[-1][0] < length - 1e-6:
        deduped.append((length, deduped[-1][1], deduped[-1][2]))

    return deduped


def smooth_and_limit_grade(
    samples: list[tuple[float, float, bool]],
    max_grade: float = 0.10,
    smooth_iterations: int = 2,
) -> list[tuple[float, float, bool]]:
    if not samples:
        return [(0.0, 0.0, False)]

    ordered = sorted(samples, key=lambda p: p[0])
    s_values: list[float] = []
    z_values: list[float] = []
    fixed_values: list[bool] = []
    for s, z, fixed in ordered:
        if not s_values or s > s_values[-1] + 1e-6:
            s_values.append(s)
            z_values.append(z)
            fixed_values.append(fixed)
        else:
            if fixed and not fixed_values[-1]:
                z_values[-1] = z
                fixed_values[-1] = True
            elif fixed == fixed_values[-1]:
                z_values[-1] = z

    if len(s_values) <= 1:
        return [(0.0, z_values[0], fixed_values[0] if fixed_values else False)]

    def enforce_local_constraints(zs: list[float], iterations: int = 24) -> None:
        for _ in range(iterations):
            changed = False
            for i in range(len(zs)):
                if fixed_values[i]:
                    continue
                low = -float("inf")
                high = float("inf")
                if i > 0:
                    ds = max(s_values[i] - s_values[i - 1], 1e-6)
                    dz_lim = max_grade * ds
                    low = max(low, zs[i - 1] - dz_lim)
                    high = min(high, zs[i - 1] + dz_lim)
                if i < len(zs) - 1:
                    ds = max(s_values[i + 1] - s_values[i], 1e-6)
                    dz_lim = max_grade * ds
                    low = max(low, zs[i + 1] - dz_lim)
                    high = min(high, zs[i + 1] + dz_lim)

                z_old = zs[i]
                if low <= high:
                    if zs[i] < low:
                        zs[i] = low
                    elif zs[i] > high:
                        zs[i] = high
                else:
                    zs[i] = 0.5 * (low + high)

                if abs(zs[i] - z_old) > 1e-7:
                    changed = True
            if not changed:
                break

    enforce_local_constraints(z_values)

    for _ in range(max(0, int(smooth_iterations))):
        smoothed = list(z_values)
        for i in range(1, len(z_values) - 1):
            if fixed_values[i]:
                continue
            smoothed[i] = 0.2 * z_values[i - 1] + 0.6 * z_values[i] + 0.2 * z_values[i + 1]
        z_values = smoothed
        enforce_local_constraints(z_values)

    return list(zip(s_values, z_values, fixed_values))


def samples_to_elevation_profile(
    samples: list[tuple[float, float, bool]],
    max_grade: float = 0.10,
) -> ElevationProfile:
    if not samples:
        return ElevationProfile(elevations=[Elevation(s=0.0, a=0.0, b=0.0, c=0.0, d=0.0)])

    points = sorted(samples, key=lambda p: p[0])
    if len(points) == 1:
        return ElevationProfile(elevations=[Elevation(s=0.0, a=points[0][1], b=0.0, c=0.0, d=0.0)])

    s_values = [p[0] for p in points]
    z_values = [p[1] for p in points]

    elevations: list[Elevation] = []
    for i in range(len(points) - 1):
        s0 = s_values[i]
        s1 = s_values[i + 1]
        z0 = z_values[i]
        z1 = z_values[i + 1]

        length = s1 - s0
        if length <= 1e-6:
            continue

        b = (z1 - z0) / length
        b = max(-max_grade, min(max_grade, b))
        elevations.append(Elevation(s=s0, a=z0, b=b, c=0.0, d=0.0))

    if not elevations:
        elevations.append(Elevation(s=0.0, a=z_values[0], b=0.0, c=0.0, d=0.0))

    merged: list[Elevation] = [elevations[0]]
    for idx in range(1, len(elevations)):
        prev = merged[-1]
        curr = elevations[idx]
        ds = curr.s - prev.s
        if ds <= 1e-6:
            merged[-1] = curr
            continue

        prev_at_curr = prev.a + prev.b * ds
        if abs(prev.b - curr.b) <= 1e-8 and abs(prev_at_curr - curr.a) <= 1e-5:
            continue
        merged.append(curr)

    return ElevationProfile(elevations=merged)


def flatten_junction_group_height(target_heights: list[float]) -> float:
    if not target_heights:
        return 0.0
    return float(median(target_heights))


def build_elevation_profile_from_heights(
    center_polyline: Polyline,
    heights: list[float],
    heights_fixed: list[bool] | None,
    start_trim: float,
    end_trim: float,
    max_grade: float = 0.10,
) -> ElevationProfile:
    samples = build_trimmed_height_samples(center_polyline, heights, heights_fixed, start_trim, end_trim)
    smoothed = smooth_and_limit_grade(samples, max_grade=max_grade, smooth_iterations=1)
    return samples_to_elevation_profile(smoothed, max_grade=max_grade)


def constant_elevation_profile(z: float) -> ElevationProfile:
    return ElevationProfile(elevations=[Elevation(s=0.0, a=z, b=0.0, c=0.0, d=0.0)])


def evaluate_profile(profile: ElevationProfile, s: float) -> float:
    if not profile.elevations:
        return 0.0
    elev = profile.elevations[0]
    for candidate in profile.elevations:
        if candidate.s <= s + 1e-9:
            elev = candidate
        else:
            break
    ds = max(0.0, s - elev.s)
    return elev.a + elev.b * ds + elev.c * ds * ds + elev.d * ds * ds * ds


def constrain_profile_endpoints(
    profile: ElevationProfile,
    length: float,
    max_grade: float,
    start_z: float | None = None,
    end_z: float | None = None,
) -> ElevationProfile:
    if length <= 1e-6:
        z = 0.0
        if start_z is not None:
            z = start_z
        elif end_z is not None:
            z = end_z
        return constant_elevation_profile(z)

    key_positions = {0.0, length}
    fixed_positions: set[float] = set()
    elevations = profile.elevations
    for i, elev in enumerate(elevations):
        s0 = max(0.0, min(length, elev.s))
        s1 = length if i + 1 >= len(elevations) else max(0.0, min(length, elevations[i + 1].s))
        if s1 <= s0 + 1e-6:
            continue
        if abs(elev.b) <= 1e-9 and abs(elev.c) <= 1e-12 and abs(elev.d) <= 1e-12:
            key_positions.add(s0)
            key_positions.add(s1)
            fixed_positions.add(s0)
            fixed_positions.add(s1)

    sample_positions = sorted(key_positions)
    samples = [(s, evaluate_profile(profile, s), s in fixed_positions) for s in sample_positions]

    if start_z is not None:
        samples[0] = (0.0, start_z, True)
    if end_z is not None:
        samples[-1] = (length, end_z, True)

    constrained = smooth_and_limit_grade(samples, max_grade=max_grade, smooth_iterations=1)
    return samples_to_elevation_profile(constrained, max_grade=max_grade)


def max_grade_over_samples(samples: list[tuple[float, float]]) -> float:
    if len(samples) < 2:
        return 0.0
    max_abs = 0.0
    for i in range(1, len(samples)):
        ds = samples[i][0] - samples[i - 1][0]
        if ds <= 1e-9:
            continue
        g = abs((samples[i][1] - samples[i - 1][1]) / ds)
        max_abs = max(max_abs, g)
    return max_abs
