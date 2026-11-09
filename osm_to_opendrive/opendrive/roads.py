import copy
import logging
import math
from collections import Counter

import numpy as np

from osm_to_opendrive.helper.polyline import Polyline
from osm_to_opendrive.opendrive.elevation_profile import (
    build_elevation_profile_from_heights,
)
from osm_to_opendrive.opendrive.opendrive import (
    Bridge,
    CornerLocal,
    Geometry,
    Lane,
    LaneLink,
    LaneOffset,
    LaneRoadMark,
    LaneRoadMarkLine,
    LaneRoadMarkType,
    LaneSection,
    LaneSide,
    LaneWidth,
    Line,
    OpenDrive,
    ParamPoly3,
    PRange,
    Road,
    RoadObject,
    RoadObjectOutline,
    Tunnel,
    TunnelType,
)

logger = logging.getLogger(__name__)

MAX_GRADE = 0.10
TURN_ARROW_SIGNAL_TYPE = "297"
TURN_ARROW_END_OFFSET = 4.0
TURN_ARROW_SPACING = 18.0
DEAD_END_UTURN_CAP_RADIUS = 1.0
TANGENT_FACTOR = 0.27
JUNCTION_ID_OFFSET = 100000
DEFAULT_ROAD_SURFACE = "asphalt"

SMOOTH_LANE_DISTANCE = 4.0


def _normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _get_heading_difference(h1: float, h2: float) -> float:
    return _normalize_angle(h2 - h1)


def _transform_to_local(
    x_global: float,
    y_global: float,
    origin_x: float,
    origin_y: float,
    origin_hdg: float,
) -> tuple[float, float]:
    dx = x_global - origin_x
    dy = y_global - origin_y
    c = math.cos(origin_hdg)
    s = math.sin(origin_hdg)
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return u, v


def _integrate_arc_length(
    b_u: float,
    c_u: float,
    d_u: float,
    b_v: float,
    c_v: float,
    d_v: float,
    p_max: float = 1.0,
    steps: int = 50,
) -> float:
    if steps <= 0:
        return 0.0

    def speed(p: float) -> float:
        du = b_u + (2.0 * c_u * p) + (3.0 * d_u * p**2)
        dv = b_v + (2.0 * c_v * p) + (3.0 * d_v * p**2)
        return math.hypot(du, dv)

    total = 0.0
    h = p_max / steps
    for i in range(steps):
        p0 = i * h
        p1 = p0 + 0.5 * h
        p2 = p0 + h
        total += (h / 6.0) * (speed(p0) + 4.0 * speed(p1) + speed(p2))

    return total


def _normalize_surface_value(surface: str | None) -> str:
    value = (surface or "").strip()
    return value if value else DEFAULT_ROAD_SURFACE


def _majority_surface(values: list[str], priority: str = DEFAULT_ROAD_SURFACE) -> str:
    normalized = [_normalize_surface_value(value) for value in values]
    if not normalized:
        return DEFAULT_ROAD_SURFACE
    most_common = Counter(normalized).most_common()
    if priority in [item[0] for item in most_common]:
        return priority
    return most_common[0][0]


def _driving_lane_marks(
    lane_index: int,
    lanes_this_direction: int,
    lanes_opposite_direction: int,
) -> list[LaneRoadMark]:
    if lane_index != lanes_this_direction:
        return [
            LaneRoadMark(
                s_offset=0.0,
                type="broken",
                width=0.12,
                lane_change="both",
            )
        ]
    return []


def _clone_road_mark(road_mark: LaneRoadMark, s_offset: float | None = None) -> LaneRoadMark:
    return LaneRoadMark(
        s_offset=road_mark.s_offset if s_offset is None else s_offset,
        type=road_mark.type,
        weight=road_mark.weight,
        color=road_mark.color,
        width=road_mark.width,
        lane_change=road_mark.lane_change,
        custom_types=copy.deepcopy(road_mark.custom_types),
    )


def _road_mark_active_at(road_marks: list[LaneRoadMark], s_offset: float) -> LaneRoadMark:
    if not road_marks:
        return LaneRoadMark(s_offset=0.0, type="none")

    active = road_marks[0]
    for road_mark in sorted(road_marks, key=lambda rm: rm.s_offset):
        if road_mark.s_offset <= s_offset + 1e-6:
            active = road_mark
        else:
            break
    return active


def _dedup_sorted_road_marks(road_marks: list[LaneRoadMark]) -> list[LaneRoadMark]:
    if not road_marks:
        return []

    sorted_marks = sorted(road_marks, key=lambda rm: rm.s_offset)
    result: list[LaneRoadMark] = []
    for road_mark in sorted_marks:
        if result and abs(road_mark.s_offset - result[-1].s_offset) <= 1e-6:
            result[-1] = road_mark
        else:
            result.append(road_mark)
    return result


def trim_polyline(
    polyline: Polyline,
    start_trim: float,
    end_trim: float,
) -> Polyline | None:
    total_length = polyline.length()
    start_s = start_trim
    end_s = min(total_length, total_length - end_trim)

    if end_s <= start_s:
        logger.warning("end_s <= start_s, returning full polyline")
        return polyline

    def point_at_s(target_s: float) -> tuple[float, float]:
        p, _ = polyline.interpolate(target_s)
        return p

    trimmed: list[tuple[float, float]] = [point_at_s(start_s)]
    traversed = 0.0
    for i in range(1, len(polyline)):
        p0, p1 = polyline[i - 1], polyline[i]
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        next_traversed = traversed + seg_len
        if start_s < next_traversed < end_s:
            trimmed.append(p1)
        traversed = next_traversed

    trimmed.append(point_at_s(end_s))
    if len(trimmed) >= 2 and np.array_equal(trimmed[0], trimmed[1]):
        trimmed.pop(0)
    if len(trimmed) >= 2 and np.array_equal(trimmed[-1], trimmed[-2]):
        trimmed.pop()

    if len(trimmed) < 2:
        return None
    return Polyline(trimmed)


def smooth_polyline(polyline: list[tuple[float, float]], iterations: int = 1) -> list[tuple[float, float]]:
    """
    Smooths a polyline using Chaikin's algorithm.
    """
    if len(polyline) < 3:
        return polyline

    current_poly = polyline
    for _ in range(iterations):
        smoothed = [current_poly[0]]
        for i in range(len(current_poly) - 1):
            p0 = current_poly[i]
            p1 = current_poly[i + 1]
            q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
            r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
            smoothed.append(q)
            smoothed.append(r)
        smoothed.append(current_poly[-1])
        current_poly = smoothed
    return current_poly


def polyline_to_geometry(
    polyline: list[tuple[float, float]],
) -> tuple[list[Geometry], float]:
    geometries = []
    total_length = 0.0
    for i in range(1, len(polyline)):
        x0, y0 = polyline[i - 1]
        x1, y1 = polyline[i]
        dx = x1 - x0
        dy = y1 - y0
        length = math.sqrt(dx * dx + dy * dy)
        s_start = total_length
        total_length += length
        heading = math.atan2(dy, dx)
        geometries.append(Geometry(s=s_start, x=x0, y=y0, hdg=heading, length=length, type=Line()))
    return geometries, total_length


def get_lane_mapping(curr_types, next_types):
    mapping = [-1] * len(curr_types)
    reverse_mapping = [-1] * len(next_types)
    for t in set(curr_types + next_types):
        curr_indices = [idx for idx, tp in enumerate(curr_types) if tp == t]
        next_indices = [idx for idx, tp in enumerate(next_types) if tp == t]
        c_i = len(curr_indices) - 1
        n_i = len(next_indices) - 1
        while c_i >= 0 and n_i >= 0:
            mapping[curr_indices[c_i]] = next_indices[n_i]
            reverse_mapping[next_indices[n_i]] = curr_indices[c_i]
            c_i -= 1
            n_i -= 1
    return mapping, reverse_mapping


def create_lane_sections_data(forward_data: dict, backward_data: dict | None) -> list[dict]:
    forward_types = forward_data["lane_types"]
    backwards_types = None
    if backward_data:
        backwards_types = list(reversed(backward_data["lane_types"]))

    lane_sections_data = []

    segment_lengths = forward_data["center_polyline"].get_segment_lengths()
    current_s = 0.0
    previous_lane_info = None
    previous_target_width = 0.0
    for i in range(len(segment_lengths)):
        next_s = current_s + segment_lengths[i]

        fw_t = forward_types[i] if i < len(forward_types) else ()
        bw_t = backwards_types[i] if backwards_types and i < len(backwards_types) else ()
        current_lane_info = (fw_t, bw_t)

        fw_widths = forward_data["lane_widths"][i]
        bw_widths = []
        if backward_data:
            bw_widths = list(reversed(backward_data["lane_widths"]))[i]

        target_width = sum(fw_widths) + sum(bw_widths)

        if current_lane_info != previous_lane_info:
            if lane_sections_data:
                lane_sections_data[-1]["target_end_width"] = previous_target_width
            lane_sections_data.append(
                {
                    "s": current_s,
                    "start_segment": i,
                    "n_fw": len(current_lane_info[0]),
                    "n_bw": len(current_lane_info[1]),
                    "fw_types": current_lane_info[0],
                    "bw_types": current_lane_info[1],
                    "offset": forward_data["left_outer_offsets"][i],
                    "target_start_width": target_width,
                    "target_end_width": target_width,
                }
            )
            previous_lane_info = current_lane_info
        else:
            lane_sections_data[-1]["target_end_width"] = target_width

        previous_target_width = target_width
        current_s = next_s

    return lane_sections_data


def _prepare_geometry(center_polyline, start_trim, end_trim, road_id, edge):
    trimmed_polyline = trim_polyline(center_polyline, start_trim, end_trim)
    if trimmed_polyline is None:
        trimmed_polyline = center_polyline
        start_trim = 0.0
        end_trim = 0.0
        logger.warning(
            f"trimming resulted in empty polyline for road {road_id}, using untrimmed polyline ({edge[0]}->{edge[1]})"
        )

    optimized_polyline = trimmed_polyline.smooth(iterations=2).simplify()
    geometries, length = polyline_to_geometry(optimized_polyline)
    return geometries, length, start_trim, end_trim


def _filter_lane_sections_data(lane_sections_data, total_untrimmed_length, start_trim, end_trim, length):
    end_s_untrimmed = total_untrimmed_length - end_trim
    filtered_lane_sections_data = []
    for i, section in enumerate(lane_sections_data):
        s_untrimmed = section["s"]
        next_s_untrimmed = lane_sections_data[i + 1]["s"] if i + 1 < len(lane_sections_data) else total_untrimmed_length

        if next_s_untrimmed <= start_trim + 1e-5:
            continue
        if s_untrimmed >= end_s_untrimmed - 1e-5:
            continue

        adjusted_s = max(0.0, s_untrimmed - start_trim)
        if adjusted_s >= length - 1e-3 and filtered_lane_sections_data:
            continue

        new_section = section.copy()
        new_section["s"] = adjusted_s

        if filtered_lane_sections_data and abs(filtered_lane_sections_data[-1]["s"] - adjusted_s) < 1e-5:
            filtered_lane_sections_data[-1] = new_section
        else:
            filtered_lane_sections_data.append(new_section)

    final_data = []
    for i in range(len(filtered_lane_sections_data)):
        curr = filtered_lane_sections_data[i]
        final_data.append(curr)
        if i + 1 < len(filtered_lane_sections_data):
            nxt = filtered_lane_sections_data[i + 1]
            curr_n_fw, curr_n_bw = curr["n_fw"], curr["n_bw"]
            nxt_n_fw, nxt_n_bw = nxt["n_fw"], nxt["n_bw"]

            if (curr_n_fw < nxt_n_fw and curr_n_bw > nxt_n_bw) or (curr_n_fw > nxt_n_fw and curr_n_bw < nxt_n_bw):
                insert_s = nxt["s"]
                nxt["s"] = min(length, nxt["s"] + SMOOTH_LANE_DISTANCE)

                inserted = {
                    "s": insert_s,
                    "start_segment": curr["start_segment"],
                    "fw_start_segment": nxt["start_segment"] if nxt_n_fw > curr_n_fw else curr["start_segment"],
                    "bw_start_segment": nxt["start_segment"] if nxt_n_bw > curr_n_bw else curr["start_segment"],
                    "n_fw": max(curr_n_fw, nxt_n_fw),
                    "n_bw": max(curr_n_bw, nxt_n_bw),
                    "fw_types": nxt["fw_types"] if nxt_n_fw > curr_n_fw else curr["fw_types"],
                    "bw_types": nxt["bw_types"] if nxt_n_bw > curr_n_bw else curr["bw_types"],
                    "offset": curr["offset"],
                    "target_start_width": curr["target_end_width"],
                    "target_end_width": nxt["target_start_width"],
                }
                final_data.append(inserted)

    return final_data


def _create_initial_lane_sections(lane_sections_data, lane_widths, cumulative_lengths, segment_lengths, start_trim):
    lane_sections = []
    for i, section_data in enumerate(lane_sections_data):
        s = section_data["s"]
        n_fw = section_data["n_fw"]
        n_bw = section_data["n_bw"]
        fw_start_segment = section_data.get("fw_start_segment", section_data["start_segment"])
        bw_start_segment = section_data.get("bw_start_segment", section_data["start_segment"])

        fw_segment_count = (
            lane_sections_data[i + 1].get("fw_start_segment", lane_sections_data[i + 1].get("start_segment", 0))
            - fw_start_segment
            if i + 1 < len(lane_sections_data)
            else len(segment_lengths) - fw_start_segment
        )
        fw_segment_count = max(1, fw_segment_count)

        bw_segment_count = (
            lane_sections_data[i + 1].get("bw_start_segment", lane_sections_data[i + 1].get("start_segment", 0))
            - bw_start_segment
            if i + 1 < len(lane_sections_data)
            else len(segment_lengths) - bw_start_segment
        )
        bw_segment_count = max(1, bw_segment_count)

        left_lanes = create_lane_widths(
            lane_widths[1],
            section_data["bw_types"],
            cumulative_lengths,
            s,
            n_bw,
            bw_start_segment,
            bw_segment_count,
            forward=False,
            start_trim=start_trim,
        )

        right_lanes = create_lane_widths(
            lane_widths[0],
            section_data["fw_types"],
            cumulative_lengths,
            s,
            n_fw,
            fw_start_segment,
            fw_segment_count,
            forward=True,
            start_trim=start_trim,
        )

        center_road_marks = []
        if n_fw > 0 and n_bw > 0:
            center_road_marks = [
                LaneRoadMark(
                    s_offset=0.0,
                    type="solid",
                    width=0.12,
                )
            ]

        lane_sections.append(
            LaneSection(
                s=s,
                left=left_lanes,
                center=[Lane(id=0, type="none", level="false", widths=[], road_marks=center_road_marks)],
                right=right_lanes,
            )
        )
    return lane_sections


def _apply_smooth_lane_starts(prev_types, curr_types, curr_lanes, curr_n, s, next_s_abs):
    _, rev_map = get_lane_mapping(prev_types, curr_types)

    for j in range(curr_n):
        if j >= len(curr_lanes):
            continue
        lane = curr_lanes[j]
        is_new = rev_map[j] == -1
        if is_new and lane.widths:
            target_width = lane.widths[0].a
            smooth_dist = min(SMOOTH_LANE_DISTANCE, next_s_abs - s)
            if len(lane.widths) > 1 and lane.widths[1].s_offset < smooth_dist:
                smooth_dist = lane.widths[1].s_offset
            if smooth_dist > 0.01:
                lane.widths[0].a = 0.0
                lane.widths[0].b = target_width / smooth_dist
                lane.widths.append(LaneWidth(s_offset=smooth_dist, a=target_width, b=0.0, c=0.0, d=0.0))
                lane.widths.sort(key=lambda w: w.s_offset)


def _apply_smooth_width_transitions(
    curr_types,
    next_types,
    curr_n,
    curr_lanes,
    next_lanes,
    lane_widths_data,
    current_segment,
    next_segment,
    curr_n_driving,
    next_n_driving,
    s,
    next_s,
    next_next_s_abs,
):
    if curr_n <= 0 or not lane_widths_data:
        return

    map_indices, _ = get_lane_mapping(curr_types, next_types)

    for j in range(curr_n):
        if j >= len(curr_lanes):
            continue

        next_j = map_indices[j]
        is_smooth_connect = next_j != -1

        if is_smooth_connect:
            next_width = lane_widths_data[next_segment][next_j] if next_j < len(lane_widths_data[next_segment]) else 3.5
        else:
            next_width = 0.0

        current_width = lane_widths_data[current_segment][j] if j < len(lane_widths_data[current_segment]) else 3.5

        if is_smooth_connect and next_n_driving > curr_n_driving:
            if next_lanes is not None and next_j < len(next_lanes):
                next_lane = next_lanes[next_j]
                if next_lane.widths:
                    smooth_dist = min(SMOOTH_LANE_DISTANCE, next_next_s_abs - next_s)
                    if len(next_lane.widths) > 1 and next_lane.widths[1].s_offset < smooth_dist:
                        smooth_dist = next_lane.widths[1].s_offset
                    if smooth_dist > 0.01:
                        next_lane.widths[0].a = current_width
                        next_lane.widths[0].b = (next_width - current_width) / smooth_dist
                        next_lane.widths.append(LaneWidth(s_offset=smooth_dist, a=next_width, b=0.0, c=0.0, d=0.0))
                        next_lane.widths.sort(key=lambda w: w.s_offset)
        else:
            s_offset = max(0.0, next_s - s - SMOOTH_LANE_DISTANCE)
            smooth_dist = next_s - s - s_offset
            if smooth_dist > 0.01:
                b_val = (next_width - current_width) / smooth_dist
                if abs(b_val) > 0.001:
                    if curr_lanes[j].widths and abs(curr_lanes[j].widths[-1].s_offset - s_offset) < 1e-4:
                        curr_lanes[j].widths[-1].a = current_width
                        curr_lanes[j].widths[-1].b = b_val
                    else:
                        curr_lanes[j].widths.append(
                            LaneWidth(s_offset=s_offset, a=current_width, b=b_val, c=0.0, d=0.0)
                        )
                    curr_lanes[j].widths.append(
                        LaneWidth(s_offset=s_offset + smooth_dist, a=next_width, b=0.0, c=0.0, d=0.0)
                    )
                    curr_lanes[j].widths.sort(key=lambda w: w.s_offset)
            else:
                curr_lanes[j].widths.append(
                    LaneWidth(
                        s_offset=s_offset,
                        a=current_width,
                        b=0.0,
                    )
                )


def _apply_lane_transitions(
    lane_sections: list[LaneSection],
    lane_sections_data: list[dict],
    segment_lengths: list[float],
    lane_widths: list[list[float]],
    length: float,
    lane_offsets: list[LaneOffset] | None = None,
):
    shift_transitions = []
    for i, section_data in enumerate(lane_sections_data):
        s = section_data["s"]
        n_fw = section_data["n_fw"]
        n_bw = section_data["n_bw"]
        curr_fw_seg = section_data.get("fw_start_segment", section_data.get("start_segment", 0))
        curr_bw_seg = section_data.get("bw_start_segment", section_data.get("start_segment", 0))

        lane_section = lane_sections[i]

        if i > 0:  # smooth start for new lanes
            prev_section = lane_sections_data[i - 1]
            next_s_abs = lane_sections_data[i + 1]["s"] if i + 1 < len(lane_sections_data) else length

            _apply_smooth_lane_starts(
                prev_section["fw_types"], section_data["fw_types"], lane_section.right, n_fw, s, next_s_abs
            )
            _apply_smooth_lane_starts(
                prev_section["bw_types"], section_data["bw_types"], lane_section.left, n_bw, s, next_s_abs
            )

        if i + 1 < len(lane_sections_data):  # smooth width transitions over the next section
            next_section = lane_sections_data[i + 1]
            next_fw_seg = next_section.get("fw_start_segment", next_section.get("start_segment", 0))
            next_bw_seg = next_section.get("bw_start_segment", next_section.get("start_segment", 0))
            next_s = next_section["s"]

            curr_n_driving = sum(1 for t in section_data["fw_types"] if t == "driving") + sum(
                1 for t in section_data["bw_types"] if t == "driving"
            )
            next_n_driving = sum(1 for t in next_section["fw_types"] if t == "driving") + sum(
                1 for t in next_section["bw_types"] if t == "driving"
            )

            next_next_s_abs = lane_sections_data[i + 2]["s"] if i + 2 < len(lane_sections_data) else length

            if lane_offsets is not None:

                def get_inner_distance(types, segment_idx, j, is_fw):
                    dist = 0.0
                    for k in range(j):
                        widths_data = lane_widths[0] if is_fw else lane_widths[1]
                        dist += widths_data[segment_idx][k] if k < len(widths_data[segment_idx]) else 3.5
                    return dist

                fw_shift = 0.0
                fw_map, _ = get_lane_mapping(section_data["fw_types"], next_section["fw_types"])
                for j in range(n_fw):
                    next_j = fw_map[j]
                    if next_j != -1:
                        dist_curr = get_inner_distance(section_data["fw_types"], curr_fw_seg, j, True)
                        dist_next = get_inner_distance(next_section["fw_types"], next_fw_seg, next_j, True)
                        fw_shift = dist_next - dist_curr
                        break

                bw_shift = 0.0
                bw_map, _ = get_lane_mapping(section_data["bw_types"], next_section["bw_types"])
                for j in range(n_bw):
                    next_j = bw_map[j]
                    if next_j != -1:
                        dist_curr = get_inner_distance(section_data["bw_types"], curr_bw_seg, j, False)
                        dist_next = get_inner_distance(next_section["bw_types"], next_bw_seg, next_j, False)
                        bw_shift = dist_next - dist_curr
                        break

                fw_added = max(0.0, fw_shift)
                bw_added = max(0.0, bw_shift)
                net_shift = bw_added - fw_added
                if abs(net_shift) > 0.01 and curr_n_driving == next_n_driving:
                    s1_start = max(s, next_s - SMOOTH_LANE_DISTANCE)
                    s1_end = next_s
                    if s1_end > s1_start + 0.01:
                        shift_transitions.append(
                            {"s_start": s1_start, "s_end": s1_end, "a_start": 0.0, "a_end": net_shift}
                        )

                    s2_start = next_s
                    s2_end = min(next_next_s_abs, next_s + SMOOTH_LANE_DISTANCE)
                    if s2_end > s2_start + 0.01:
                        shift_transitions.append(
                            {"s_start": s2_start, "s_end": s2_end, "a_start": net_shift, "a_end": 0.0}
                        )

            # Forward lanes
            _apply_smooth_width_transitions(
                section_data["fw_types"],
                next_section["fw_types"],
                n_fw,
                lane_section.right,
                lane_sections[i + 1].right if i + 1 < len(lane_sections) else None,
                lane_widths[0],
                curr_fw_seg,
                next_fw_seg,
                curr_n_driving,
                next_n_driving,
                s,
                next_s,
                next_next_s_abs,
            )

            # Backward lanes
            _apply_smooth_width_transitions(
                section_data["bw_types"],
                next_section["bw_types"],
                n_bw,
                lane_section.left,
                lane_sections[i + 1].left if i + 1 < len(lane_sections) else None,
                lane_widths[1],
                curr_bw_seg,
                next_bw_seg,
                curr_n_driving,
                next_n_driving,
                s,
                next_s,
                next_next_s_abs,
            )

    if lane_offsets is not None and shift_transitions:

        def _evaluate_base(target_s, right_limit=True):
            if not lane_offsets:
                return 0.0
            active = lane_offsets[0]
            for lo in lane_offsets:
                if lo.s < target_s - 1e-6:
                    active = lo
                elif abs(lo.s - target_s) <= 1e-6:
                    if right_limit:
                        active = lo
                else:
                    break
            ds = target_s - active.s
            return active.a + active.b * ds

        def eval_shift(target_s, right_limit=True):
            total = 0.0
            for st in shift_transitions:
                if st["s_start"] + 1e-6 < target_s < st["s_end"] - 1e-6:
                    fraction = (target_s - st["s_start"]) / (st["s_end"] - st["s_start"])
                    total += st["a_start"] + fraction * (st["a_end"] - st["a_start"])
                elif abs(target_s - st["s_start"]) <= 1e-6:
                    if right_limit:
                        total += st["a_start"]
                    else:
                        total += 0.0
                elif abs(target_s - st["s_end"]) <= 1e-6:
                    if right_limit:
                        total += 0.0
                    else:
                        total += st["a_end"]
            return total

        breakpoints = set()
        for lo in lane_offsets:
            breakpoints.add(lo.s)
        for st in shift_transitions:
            breakpoints.add(st["s_start"])
            breakpoints.add(st["s_end"])

        sorted_bp = sorted(breakpoints)

        new_lane_offsets = []
        for i in range(len(sorted_bp)):
            bp = sorted_bp[i]
            next_bp = sorted_bp[i + 1] if i + 1 < len(sorted_bp) else length

            base_a = _evaluate_base(bp, right_limit=True)
            shift_a = eval_shift(bp, right_limit=True)
            a_val = base_a + shift_a

            base_next = _evaluate_base(next_bp, right_limit=False)
            shift_next = eval_shift(next_bp, right_limit=False)
            a_next = base_next + shift_next

            if next_bp > bp + 1e-4:
                b_val = (a_next - a_val) / (next_bp - bp)
            else:
                b_val = 0.0

            new_lane_offsets.append(LaneOffset(s=bp, a=a_val, b=b_val))

        lane_offsets[:] = new_lane_offsets


def _fill_lane_indentations(
    lane_sections: list[LaneSection],
    lane_sections_data: list[dict],
    length: float,
    lane_offsets: list[LaneOffset] | None = None,
):
    def get_offset_at(s_val):
        if not lane_offsets:
            return 0.0
        active = lane_offsets[0]
        for lo in lane_offsets:
            if lo.s <= s_val + 1e-5:
                active = lo
            else:
                break
        ds = s_val - active.s
        return active.a + active.b * ds + active.c * ds**2 + active.d * ds**3

    boundary_targets = [None]
    for i in range(1, len(lane_sections)):
        prev_section = lane_sections[i - 1]
        curr_section = lane_sections[i]

        prev_s_length = curr_section.s - prev_section.s
        curr_s_length = (lane_sections[i + 1].s if i + 1 < len(lane_sections) else length) - curr_section.s

        prev_smooth = min(SMOOTH_LANE_DISTANCE, prev_s_length)
        curr_smooth = min(SMOOTH_LANE_DISTANCE, curr_s_length)

        if prev_smooth > 0 and curr_smooth > 0:
            w_prev_left = get_offset_at(curr_section.s - prev_smooth) + prev_section.total_width_at(
                prev_s_length - prev_smooth, LaneSide.LEFT
            )
            w_curr_left = get_offset_at(curr_section.s + curr_smooth) + curr_section.total_width_at(
                curr_smooth, LaneSide.LEFT
            )
            w_bound_left = get_offset_at(curr_section.s) + prev_section.total_width_at(prev_s_length, LaneSide.LEFT)

            w_prev_right = get_offset_at(curr_section.s - prev_smooth) - prev_section.total_width_at(
                prev_s_length - prev_smooth, LaneSide.RIGHT
            )
            w_curr_right = get_offset_at(curr_section.s + curr_smooth) - curr_section.total_width_at(
                curr_smooth, LaneSide.RIGHT
            )
            w_bound_right = get_offset_at(curr_section.s) - prev_section.total_width_at(prev_s_length, LaneSide.RIGHT)

            if (w_bound_left < w_prev_left - 1e-3) and (w_bound_left < w_curr_left - 1e-3):
                target_left = w_prev_left + (w_curr_left - w_prev_left) * prev_smooth / (prev_smooth + curr_smooth)
            else:
                target_left = None

            if (w_bound_right > w_prev_right + 1e-3) and (w_bound_right > w_curr_right + 1e-3):
                target_right = w_prev_right + (w_curr_right - w_prev_right) * prev_smooth / (prev_smooth + curr_smooth)
            else:
                target_right = None

            boundary_targets.append({"left": target_left, "right": target_right})
        else:
            boundary_targets.append(None)

    new_lane_sections = []
    for i in range(len(lane_sections)):
        curr_section = copy.deepcopy(lane_sections[i])

        next_s_abs = lane_sections[i + 1].s if i + 1 < len(lane_sections) else length
        s_length = next_s_abs - curr_section.s

        if s_length <= 0.0:
            new_lane_sections.append(curr_section)
            continue

        def shift_lanes(lanes, shift_s):
            for lane in lanes:
                new_widths = []
                a = lane.width_at(shift_s)
                new_widths.append(LaneWidth(s_offset=0.0, a=a, b=0.0, c=0.0, d=0.0))
                for w in lane.widths:
                    if w.s_offset > shift_s + 1e-3:
                        w_copy = copy.deepcopy(w)
                        w_copy.s_offset -= shift_s
                        new_widths.append(w_copy)
                    elif w.s_offset > shift_s - 1e-3:
                        new_widths[0].b = w.b
                        new_widths[0].c = w.c
                        new_widths[0].d = w.d
                lane.widths = new_widths

        def truncate_lanes(lanes, max_s):
            for lane in lanes:
                lane.widths = [w for w in lane.widths if w.s_offset < max_s + 1e-3]

        # 1. Check for transition at the START of curr_section
        smooth_dist_start = min(SMOOTH_LANE_DISTANCE, s_length)

        width_changed_start = (
            i > 0
            and abs(lane_sections_data[i - 1]["target_end_width"] - lane_sections_data[i]["target_start_width"]) > 1e-4
        )

        abs_left_start = get_offset_at(curr_section.s) + curr_section.total_width_at(0.0, LaneSide.LEFT)
        if i > 0 and boundary_targets[i] is not None and boundary_targets[i]["left"] is not None:
            abs_left_target_start = boundary_targets[i]["left"]
        elif width_changed_start:
            abs_left_target_start = abs_left_start
        else:
            abs_left_target_start = get_offset_at(curr_section.s + smooth_dist_start) + curr_section.total_width_at(
                smooth_dist_start, LaneSide.LEFT
            )

        abs_right_start = get_offset_at(curr_section.s) - curr_section.total_width_at(0.0, LaneSide.RIGHT)
        if i > 0 and boundary_targets[i] is not None and boundary_targets[i]["right"] is not None:
            abs_right_target_start = boundary_targets[i]["right"]
        elif width_changed_start:
            abs_right_target_start = abs_right_start
        else:
            abs_right_target_start = get_offset_at(curr_section.s + smooth_dist_start) - curr_section.total_width_at(
                smooth_dist_start, LaneSide.RIGHT
            )

        needs_split_start = (abs_left_target_start > abs_left_start + 1e-3) or (
            abs_right_target_start < abs_right_start - 1e-3
        )

        if needs_split_start and s_length > smooth_dist_start + 1e-3:
            part1 = curr_section
            part2 = copy.deepcopy(curr_section)
            part2.s = curr_section.s + smooth_dist_start

            shift_lanes(part2.left, smooth_dist_start)
            shift_lanes(part2.right, smooth_dist_start)
            truncate_lanes(part1.left, smooth_dist_start)
            truncate_lanes(part1.right, smooth_dist_start)

            if abs_left_target_start > abs_left_start + 1e-3:
                diff = abs_left_target_start - abs_left_start
                new_id = max([l.id for l in part1.left]) + 1 if part1.left else 1
                part1.left.append(
                    Lane(
                        id=new_id,
                        type="restricted",
                        widths=[LaneWidth(s_offset=0.0, a=diff, b=-diff / smooth_dist_start)],
                    )
                )
            if abs_right_target_start < abs_right_start - 1e-3:
                diff = abs_right_start - abs_right_target_start
                new_id = min([l.id for l in part1.right]) - 1 if part1.right else -1
                part1.right.append(
                    Lane(
                        id=new_id,
                        type="restricted",
                        widths=[LaneWidth(s_offset=0.0, a=diff, b=-diff / smooth_dist_start)],
                    )
                )

            curr_section = part2
            new_lane_sections.append(part1)
            s_length -= smooth_dist_start
        else:
            if needs_split_start:
                if abs_left_target_start > abs_left_start + 1e-3:
                    diff = abs_left_target_start - abs_left_start
                    new_id = max([l.id for l in curr_section.left]) + 1 if curr_section.left else 1
                    curr_section.left.append(
                        Lane(
                            id=new_id,
                            type="restricted",
                            widths=[LaneWidth(s_offset=0.0, a=diff, b=-diff / smooth_dist_start)],
                        )
                    )
                if abs_right_target_start < abs_right_start - 1e-3:
                    diff = abs_right_start - abs_right_target_start
                    new_id = min([l.id for l in curr_section.right]) - 1 if curr_section.right else -1
                    curr_section.right.append(
                        Lane(
                            id=new_id,
                            type="restricted",
                            widths=[LaneWidth(s_offset=0.0, a=diff, b=-diff / smooth_dist_start)],
                        )
                    )

        # 2. Check for transition at the END of curr_section
        smooth_dist_end = min(SMOOTH_LANE_DISTANCE, s_length)
        s_trans_start = s_length - smooth_dist_end

        width_changed_end = (
            i + 1 < len(lane_sections)
            and abs(lane_sections_data[i]["target_end_width"] - lane_sections_data[i + 1]["target_start_width"]) > 1e-4
        )

        abs_left_end = get_offset_at(curr_section.s + s_length) + curr_section.total_width_at(s_length, LaneSide.LEFT)
        if (
            i + 1 < len(lane_sections)
            and boundary_targets[i + 1] is not None
            and boundary_targets[i + 1]["left"] is not None
        ):
            abs_left_target_end = boundary_targets[i + 1]["left"]
        elif width_changed_end:
            abs_left_target_end = abs_left_end
        else:
            abs_left_target_end = get_offset_at(curr_section.s + s_trans_start) + curr_section.total_width_at(
                s_trans_start, LaneSide.LEFT
            )

        abs_right_end = get_offset_at(curr_section.s + s_length) - curr_section.total_width_at(s_length, LaneSide.RIGHT)
        if (
            i + 1 < len(lane_sections)
            and boundary_targets[i + 1] is not None
            and boundary_targets[i + 1]["right"] is not None
        ):
            abs_right_target_end = boundary_targets[i + 1]["right"]
        elif width_changed_end:
            abs_right_target_end = abs_right_end
        else:
            abs_right_target_end = get_offset_at(curr_section.s + s_trans_start) - curr_section.total_width_at(
                s_trans_start, LaneSide.RIGHT
            )

        needs_split_end = (abs_left_target_end > abs_left_end + 1e-3) or (abs_right_target_end < abs_right_end - 1e-3)

        if needs_split_end and s_trans_start > 1e-3:
            part1 = curr_section
            part2 = copy.deepcopy(curr_section)
            part2.s = curr_section.s + s_trans_start

            shift_lanes(part2.left, s_trans_start)
            shift_lanes(part2.right, s_trans_start)
            truncate_lanes(part1.left, s_trans_start)
            truncate_lanes(part1.right, s_trans_start)

            if abs_left_target_end > abs_left_end + 1e-3:
                diff = abs_left_target_end - abs_left_end
                new_id = max([l.id for l in part2.left]) + 1 if part2.left else 1
                part2.left.append(
                    Lane(
                        id=new_id, type="restricted", widths=[LaneWidth(s_offset=0.0, a=0.0, b=diff / smooth_dist_end)]
                    )
                )
            if abs_right_target_end < abs_right_end - 1e-3:
                diff = abs_right_end - abs_right_target_end
                new_id = min([l.id for l in part2.right]) - 1 if part2.right else -1
                part2.right.append(
                    Lane(
                        id=new_id, type="restricted", widths=[LaneWidth(s_offset=0.0, a=0.0, b=diff / smooth_dist_end)]
                    )
                )

            new_lane_sections.append(part1)
            new_lane_sections.append(part2)
        else:
            if needs_split_end:
                if abs_left_target_end > abs_left_end + 1e-3:
                    diff = abs_left_target_end - abs_left_end
                    new_id = max([l.id for l in curr_section.left]) + 1 if curr_section.left else 1
                    curr_section.left.append(
                        Lane(
                            id=new_id,
                            type="restricted",
                            widths=[
                                LaneWidth(s_offset=0.0, a=0.0, b=0.0),
                                LaneWidth(s_offset=s_trans_start, a=0.0, b=diff / smooth_dist_end),
                            ],
                        )
                    )
                if abs_right_target_end < abs_right_end - 1e-3:
                    diff = abs_right_end - abs_right_target_end
                    new_id = min([l.id for l in curr_section.right]) - 1 if curr_section.right else -1
                    curr_section.right.append(
                        Lane(
                            id=new_id,
                            type="restricted",
                            widths=[
                                LaneWidth(s_offset=0.0, a=0.0, b=0.0),
                                LaneWidth(s_offset=s_trans_start, a=0.0, b=diff / smooth_dist_end),
                            ],
                        )
                    )
            new_lane_sections.append(curr_section)

    return new_lane_sections


def create_road_from_edge(xodr: OpenDrive, edge, opp_edge, road_id: int) -> Road | None:
    u, v, k, fw_data = edge
    bw_data = opp_edge[3] if opp_edge else None

    lane_widths = (fw_data["lane_widths"], list(reversed(bw_data["lane_widths"])) if bw_data else None)

    center_polyline = fw_data["center_polyline"]
    start_trim = float(fw_data.get("start_trim", 0.0))
    end_trim = float(fw_data.get("end_trim", 0.0))

    geometries, length, start_trim, end_trim = _prepare_geometry(center_polyline, start_trim, end_trim, road_id, edge)

    elevation_profile = build_elevation_profile_from_heights(
        center_polyline=center_polyline,
        heights=fw_data.get("heights", []),
        heights_fixed=fw_data.get("heights_fixed", []),
        start_trim=start_trim,
        end_trim=end_trim,
        max_grade=MAX_GRADE,
    )

    lane_sections_data = create_lane_sections_data(fw_data, bw_data)

    segment_lengths = fw_data["center_polyline"].get_segment_lengths()
    cumulative_lengths = fw_data["center_polyline"].get_cumulative_lengths()
    total_untrimmed_length = sum(segment_lengths)

    lane_sections_data = _filter_lane_sections_data(
        lane_sections_data, total_untrimmed_length, start_trim, end_trim, length
    )

    lane_sections: list[LaneSection] = _create_initial_lane_sections(
        lane_sections_data, lane_widths, cumulative_lengths, segment_lengths, start_trim
    )

    if len(lane_sections_data) == 0:
        logger.warning(f"Road {road_id} has no lane sections after filtering, skipping (edge {u}-{v}).")
        return None

    lane_offsets = create_lane_offsets(length, lane_sections_data)

    _apply_lane_transitions(lane_sections, lane_sections_data, segment_lengths, lane_widths, length, lane_offsets)

    if road_id == 77:
        pass
    lane_sections = _fill_lane_indentations(lane_sections, lane_sections_data, length, lane_offsets)

    for section in lane_sections:
        for i in range(len(section.left) - 1):
            lane = section.left[i]
            next_lane = section.left[i + 1]
            if (lane.type == "restricted" and next_lane.type != "restricted") or (
                lane.type != "restricted" and next_lane.type == "restricted"
            ):
                lane.road_marks = [LaneRoadMark(s_offset=0.0, type="solid", width=0.12, lane_change="none")]

        for i in range(len(section.right) - 1):
            lane = section.right[i]
            next_lane = section.right[i + 1]
            if (lane.type == "restricted" and next_lane.type != "restricted") or (
                lane.type != "restricted" and next_lane.type == "restricted"
            ):
                lane.road_marks = [LaneRoadMark(s_offset=0.0, type="solid", width=0.12, lane_change="none")]

        left_type = section.left[0].type if section.left else None
        right_type = section.right[0].type if section.right else None
        if (
            len(section.center) > 0
            and left_type == "restricted"
            and right_type != "restricted"
            or right_type == "restricted"
            and left_type != "restricted"
        ):
            section.center[0].road_marks = [LaneRoadMark(s_offset=0.0, type="solid", width=0.12, lane_change="none")]

    _link_lanes(lane_sections, lane_sections_data)

    road = Road(
        id=str(road_id),
        length=length,
        junction_id="-1",
        surface=_normalize_surface_value(fw_data.get("surface")),
        geometries=geometries,
        elevation_profile=elevation_profile,
        lane_offsets=lane_offsets,
        lane_sections=lane_sections,
    )

    xodr.roads[road.id] = road
    return road


def create_lane_offsets(length, lane_sections_data) -> list[LaneOffset]:
    lane_offsets = []
    transitions = []
    for i in range(len(lane_sections_data) - 1):
        section_data = lane_sections_data[i]
        next_section = lane_sections_data[i + 1]

        offset_to_next = next_section["offset"] - section_data["offset"]
        if abs(offset_to_next) > 1e-4:
            curr_n_driving = sum(1 for t in section_data["fw_types"] if t == "driving") + sum(
                1 for t in section_data["bw_types"] if t == "driving"
            )
            next_n_driving = sum(1 for t in next_section["fw_types"] if t == "driving") + sum(
                1 for t in next_section["bw_types"] if t == "driving"
            )

            if next_n_driving > curr_n_driving:
                s_start = next_section["s"]
                s_end = next_section["s"] + SMOOTH_LANE_DISTANCE
            else:
                s_start = next_section["s"] - SMOOTH_LANE_DISTANCE
                s_end = next_section["s"]

            transitions.append(
                {
                    "s_start": max(section_data["s"], s_start),
                    "s_end": min(lane_sections_data[i + 2]["s"] if i + 2 < len(lane_sections_data) else length, s_end),
                    "start_val": section_data["offset"],
                    "end_val": next_section["offset"],
                }
            )

    for k in range(len(transitions) - 1):
        if transitions[k]["s_end"] > transitions[k + 1]["s_start"]:
            mid = (transitions[k]["s_end"] + transitions[k + 1]["s_start"]) / 2.0
            transitions[k]["s_end"] = mid
            transitions[k + 1]["s_start"] = mid

    lane_offsets.append(LaneOffset(s=0.0, a=lane_sections_data[0]["offset"]))
    for tr in transitions:
        if tr["s_end"] > tr["s_start"] + 1e-4:
            b_val = (tr["end_val"] - tr["start_val"]) / (tr["s_end"] - tr["s_start"])
            lane_offsets.append(LaneOffset(s=tr["s_start"], a=tr["start_val"], b=b_val))
            lane_offsets.append(LaneOffset(s=tr["s_end"], a=tr["end_val"]))
        else:
            lane_offsets.append(LaneOffset(s=tr["s_start"], a=tr["end_val"]))

    lane_offsets.sort(key=lambda lo: lo.s)
    dedup_offsets = []
    for lo in lane_offsets:
        if dedup_offsets and abs(dedup_offsets[-1].s - lo.s) < 1e-4:
            dedup_offsets[-1] = lo
        else:
            dedup_offsets.append(lo)
    lane_offsets = dedup_offsets
    return lane_offsets


def create_lane_widths(
    all_lanes_widths,
    lane_types,
    cumulative_lengths,
    s,
    lane_count,
    section_start_segment,
    section_segment_count,
    forward,
    start_trim,
):
    left_lanes = []
    for i in range(lane_count):
        if forward:
            lane_id = -(i + 1)
        else:
            lane_id = i + 1

        lane_widths = []
        previous_width = None
        for j in range(section_start_segment, section_start_segment + section_segment_count):
            if j >= len(all_lanes_widths) or j >= len(cumulative_lengths):
                continue
            width = all_lanes_widths[j][i] if i < len(all_lanes_widths[j]) else 3.5
            if width != previous_width:
                trimmed_s = cumulative_lengths[j] - start_trim
                s_offset = max(0.0, trimmed_s - s)
                lane_widths.append(LaneWidth(s_offset=s_offset, a=width, b=0.0, c=0.0, d=0.0))
                previous_width = width

        dedup_widths = []
        for lw in lane_widths:
            if dedup_widths and abs(dedup_widths[-1].s_offset - lw.s_offset) < 1e-6:
                dedup_widths[-1] = lw
            else:
                dedup_widths.append(lw)

        if not dedup_widths:
            dedup_widths.append(LaneWidth(s_offset=0.0, a=0.0, b=0.0, c=0.0, d=0.0))
        elif dedup_widths[0].s_offset > 1e-6:
            dedup_widths.insert(0, LaneWidth(s_offset=0.0, a=dedup_widths[0].a, b=0.0, c=0.0, d=0.0))

        lane_type = lane_types[i] if i < len(lane_types) else "driving"
        next_type = lane_types[i + 1] if (i + 1 < lane_count and i + 1 < len(lane_types)) else None

        road_marks = []
        if next_type is not None:
            if (
                (lane_type == "restricted" and next_type != "restricted")
                or (lane_type != "restricted" and next_type == "restricted")
                or (lane_type in ("driving", "biking") and next_type == "parking")
                or (lane_type == "parking" and next_type in ("driving", "biking"))
            ):
                road_marks = [LaneRoadMark(s_offset=0.0, type="solid", width=0.12, lane_change="none")]
            elif (lane_type == "driving" and next_type == "biking") or (
                lane_type == "biking" and next_type == "driving"
            ):
                road_marks = [
                    LaneRoadMark(
                        s_offset=0.0,
                        type="broken",
                        width=0.12,
                        lane_change="none",
                        custom_types=[
                            LaneRoadMarkType(
                                name="short",
                                width=0.12,
                                lines=[LaneRoadMarkLine(length=1.0, space=1.0, rule="caution", width=0.12)],
                            )
                        ],
                    )
                ]
            elif lane_type == "driving" and next_type == "driving":
                road_marks = [LaneRoadMark(s_offset=0.0, type="broken", width=0.12, lane_change="both")]

        left_lanes.append(
            Lane(
                id=lane_id,
                type=lane_type,
                level="false",
                widths=dedup_widths,
                road_marks=road_marks,
            )
        )

    return left_lanes


def create_road_from_edge2(xodr: OpenDrive, edge, opp_edge, road_id: int) -> Road | None:
    u, v, k, fw_data = edge
    bw_data = opp_edge[3] if opp_edge else None

    center_polyline = fw_data["center_polyline"]

    start_trim = float(fw_data.get("start_trim", 0.0))
    end_trim = float(fw_data.get("end_trim", 0.0))

    trimmed_polyline = trim_polyline(center_polyline, start_trim, end_trim)
    if trimmed_polyline is None:
        trimmed_polyline = center_polyline
        logger.warning(
            f"trimming resulted in empty polyline for road {road_id}, using untrimmed polyline ({edge[0]}->{edge[1]})"
        )

    optimized_polyline = trimmed_polyline.smooth(iterations=2).simplify()
    geometries, length = polyline_to_geometry(optimized_polyline)

    layer_profile = build_elevation_profile_from_heights(
        center_polyline=center_polyline,
        heights=fw_data.get("heights", []),
        heights_fixed=fw_data.get("heights_fixed", []),
        start_trim=start_trim,
        end_trim=end_trim,
        max_grade=MAX_GRADE,
    )

    fw_counts = [types.count("driving") for types in fw_data.get("lane_types", [["driving"]])]
    segment_count = len(fw_counts)

    def _normalize_series(values, default_value):
        if values is None:
            return [default_value] * segment_count
        result = list(values)
        if not result:
            return [default_value] * segment_count
        if len(result) < segment_count:
            result.extend([result[-1]] * (segment_count - len(result)))
        return result[:segment_count]

    if bw_data:
        bw_counts = _normalize_series([types.count("driving") for types in bw_data.get("lane_types", [])][::-1], 0)
    else:
        bw_counts = [0] * segment_count

    def _extract_driving_widths(widths_list, types_list):
        if not widths_list:
            return None
        res = []
        for i in range(len(widths_list)):
            w_list = widths_list[i]
            t_list = types_list[i] if types_list and i < len(types_list) else []
            if isinstance(w_list, list):
                d_widths = [w for w, t in zip(w_list, t_list) if t == "driving"]
                if d_widths:
                    res.append(sum(d_widths) / len(d_widths))
                elif w_list:
                    res.append(sum(w_list) / len(w_list))
                else:
                    res.append(3.5)
            else:
                res.append(float(w_list))
        return res

    def _extract_filler_widths(widths_list, types_list):
        if not widths_list:
            return None
        res = []
        for i in range(len(widths_list)):
            w_list = widths_list[i]
            t_list = types_list[i] if types_list and i < len(types_list) else []
            if isinstance(w_list, list):
                total_w = sum(w_list)
                d_widths = [w for w, t in zip(w_list, t_list) if t == "driving"]
                d_w = sum(d_widths) if d_widths else (sum(w_list) if not t_list else 0.0)
                res.append(max(0.0, total_w - d_w))
            else:
                res.append(0.0)
        return res

    fw_extracted_widths = _extract_driving_widths(fw_data.get("lane_widths"), fw_data.get("lane_types"))
    lane_widths = _normalize_series(fw_extracted_widths, 3.5)
    fw_filler_widths = _normalize_series(
        _extract_filler_widths(fw_data.get("lane_widths"), fw_data.get("lane_types")), 0.0
    )

    if bw_data:
        bw_extracted_widths = _extract_driving_widths(bw_data.get("lane_widths"), bw_data.get("lane_types"))
        bw_lane_widths = _normalize_series(bw_extracted_widths[::-1] if bw_extracted_widths else None, 3.5)
        bw_filler_widths = _normalize_series(
            _extract_filler_widths(bw_data.get("lane_widths"), bw_data.get("lane_types"))[::-1], 0.0
        )
    else:
        bw_lane_widths = [3.5] * segment_count
        bw_filler_widths = [0.0] * segment_count

    orig_seg_lengths = []
    for i in range(len(center_polyline) - 1):
        p0, p1 = center_polyline[i], center_polyline[i + 1]
        orig_seg_lengths.append(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))

    fw_left_outer_offsets = _normalize_series(fw_data.get("left_outer_offsets"), 0.0)

    trimmed_segments = []
    current_s_orig = 0.0
    for i in range(len(fw_counts)):
        seg_len = orig_seg_lengths[i]
        next_s_orig = current_s_orig + seg_len
        s_start_trimmed = max(0.0, current_s_orig - start_trim)
        s_end_trimmed = min(length, next_s_orig - start_trim)
        if s_start_trimmed < s_end_trimmed:
            trimmed_segments.append(
                {
                    "s_start": s_start_trimmed,
                    "s_end": s_end_trimmed,
                    "n_fw": fw_counts[i],
                    "n_bw": bw_counts[i],
                    "fw_filler_width": fw_filler_widths[i],
                    "bw_filler_width": bw_filler_widths[i],
                    "width": lane_widths[i],
                    "bw_width": bw_lane_widths[i],
                    "left_outer_offset": fw_left_outer_offsets[i],
                }
            )
        current_s_orig = next_s_orig

    if not trimmed_segments:
        return None

    def base_segment_for_s(s_value: float) -> dict | None:
        for seg in trimmed_segments:
            if seg["s_start"] - 1e-6 <= s_value <= seg["s_end"] + 1e-6:
                return seg
        return None

    breakpoints = {0.0, length}
    for seg in trimmed_segments:
        breakpoints.add(seg["s_start"])
        breakpoints.add(seg["s_end"])

    sorted_bp = sorted(breakpoints)
    base_sections = []
    for idx in range(len(sorted_bp) - 1):
        s0 = sorted_bp[idx]
        s1 = sorted_bp[idx + 1]
        if s1 - s0 <= 1e-4:
            continue
        s_mid = 0.5 * (s0 + s1)
        base_seg = base_segment_for_s(s_mid)
        if base_seg is None:
            continue

        base_sections.append(
            {
                "s": s0,
                "len": s1 - s0,
                "n_fw": base_seg["n_fw"],
                "n_bw": base_seg["n_bw"],
                "fw_filler_width": base_seg["fw_filler_width"],
                "bw_filler_width": base_seg["bw_filler_width"],
                "left_outer_offset": base_seg["left_outer_offset"],
                "widths": [(0.0, base_seg["width"])],
            }
        )

    if not base_sections:
        return None

    lane_sections_data = []
    current_section = None
    for seg in base_sections:
        if (
            current_section is None
            or current_section["n_fw"] != seg["n_fw"]
            or current_section["n_bw"] != seg["n_bw"]
            or abs(current_section["fw_filler_width"] - seg["fw_filler_width"]) > 1e-4
            or abs(current_section["bw_filler_width"] - seg["bw_filler_width"]) > 1e-4
            or abs(current_section["widths"][-1][1] - seg["widths"][-1][1]) > 1e-6
        ):
            if current_section:
                current_section["len"] = seg["s"] - current_section["s"]
                lane_sections_data.append(current_section)
            current_section = {
                "s": seg["s"],
                "n_fw": seg["n_fw"],
                "n_bw": seg["n_bw"],
                "fw_filler_width": seg["fw_filler_width"],
                "bw_filler_width": seg["bw_filler_width"],
                "left_outer_offset": seg["left_outer_offset"],
                "widths": [(0.0, seg["widths"][-1][1])],
            }
        else:
            if abs(current_section["widths"][-1][1] - seg["widths"][-1][1]) > 1e-6:
                s_offset = seg["s"] - current_section["s"]
                current_section["widths"].append((s_offset, seg["widths"][-1][1]))

    if current_section:
        current_section["len"] = length - current_section["s"]
        lane_sections_data.append(current_section)

    lane_sections = []
    for i in range(len(lane_sections_data)):
        lsd = lane_sections_data[i]
        next_lsd = lane_sections_data[i + 1] if i + 1 < len(lane_sections_data) else None
        prev_lsd = lane_sections_data[i - 1] if i > 0 else None

        s_start = lsd["s"]
        lsd_len = lsd["len"]
        n_fw = lsd["n_fw"]
        n_bw = lsd["n_bw"]

        base_widths = lsd["widths"]

        def get_widths(j, n_curr, section_len, b_widths, side):
            lid_widths = []
            for so, bw in b_widths:
                lid_widths.append(LaneWidth(s_offset=so, a=bw, b=0, c=0, d=0))
            return lid_widths

        def get_compensating_filler_widths(
            section_len: float,
            curr_filler: float,
            driving_lanes: list[Lane],
            b_widths: list[tuple[float, float]],
        ) -> list[LaneWidth]:
            if curr_filler <= 1e-4:
                return []
            return [LaneWidth(s_offset=0.0, a=curr_filler, b=0.0, c=0.0, d=0.0)]

        r_lanes = []
        for j in range(1, n_fw + 1):
            widths = get_widths(j, n_fw, lsd_len, base_widths, "right")
            lane = Lane(
                id=-j,
                type="driving",
                level="false",
                widths=widths,
                road_marks=_driving_lane_marks(j, n_fw, n_bw),
            )
            if prev_lsd:
                dn = n_fw - prev_lsd["n_fw"]
                if dn <= 0 or j > dn:
                    lane.link = LaneLink(predecessor_id=-(j - dn))
            if next_lsd:
                dn = n_fw - next_lsd["n_fw"]
                if dn <= 0 or j > dn:
                    if lane.link is None:
                        lane.link = LaneLink()
                    lane.link.successor_id = -(j - dn)
            r_lanes.append(lane)

        curr_fw_filler = float(lsd.get("fw_filler_width", 0.0))
        if curr_fw_filler > 1e-4:
            filler_widths = get_compensating_filler_widths(lsd_len, curr_fw_filler, r_lanes, base_widths)
            if filler_widths:
                filler_lane = Lane(
                    id=-(n_fw + 1),
                    type="border",
                    level="false",
                    widths=filler_widths,
                )
                if prev_lsd and prev_lsd.get("fw_filler_width", 0.0) > 1e-4:
                    filler_lane.link = LaneLink(predecessor_id=-(prev_lsd["n_fw"] + 1))
                if next_lsd and next_lsd.get("fw_filler_width", 0.0) > 1e-4:
                    if filler_lane.link is None:
                        filler_lane.link = LaneLink()
                    filler_lane.link.successor_id = -(next_lsd["n_fw"] + 1)
                r_lanes.append(filler_lane)

        l_lanes = []
        for j in range(1, n_bw + 1):
            widths = get_widths(j, n_bw, lsd_len, base_widths, "left")
            lane = Lane(
                id=j,
                type="driving",
                level="false",
                widths=widths,
                road_marks=_driving_lane_marks(j, n_bw, n_fw),
            )
            if prev_lsd:
                dn = n_bw - prev_lsd["n_bw"]
                if dn <= 0 or j > dn:
                    lane.link = LaneLink(predecessor_id=j - dn)
            if next_lsd:
                dn = n_bw - next_lsd["n_bw"]
                if dn <= 0 or j > dn:
                    if lane.link is None:
                        lane.link = LaneLink()
                    lane.link.successor_id = j - dn
            l_lanes.append(lane)

        curr_bw_filler = float(lsd.get("bw_filler_width", 0.0))
        if curr_bw_filler > 1e-4:
            filler_widths = get_compensating_filler_widths(lsd_len, curr_bw_filler, l_lanes, base_widths)
            if filler_widths:
                filler_lane = Lane(
                    id=n_bw + 1,
                    type="border",
                    level="false",
                    widths=filler_widths,
                )
                if prev_lsd and prev_lsd.get("bw_filler_width", 0.0) > 1e-4:
                    filler_lane.link = LaneLink(predecessor_id=prev_lsd["n_bw"] + 1)
                if next_lsd and next_lsd.get("bw_filler_width", 0.0) > 1e-4:
                    if filler_lane.link is None:
                        filler_lane.link = LaneLink()
                    filler_lane.link.successor_id = next_lsd["n_bw"] + 1
                l_lanes.append(filler_lane)

        center_road_marks = []
        if n_fw > 0 and n_bw > 0:
            center_road_marks = [
                LaneRoadMark(
                    s_offset=0.0,
                    type="solid",
                    width=0.12,
                )
            ]
        center_lane = Lane(id=0, type="none", level="false", widths=[], road_marks=center_road_marks)
        lane_sections.append(LaneSection(s=s_start, left=l_lanes, center=[center_lane], right=r_lanes))

    lane_offsets = []
    n_segs = len(trimmed_segments)
    for i in range(n_segs):
        seg = trimmed_segments[i]
        s_start = seg["s_start"]
        curr_a = float(seg["left_outer_offset"])

        # Merge consecutive identical offsets
        if lane_offsets and abs(lane_offsets[-1].a - curr_a) < 1e-4:
            continue

        lane_offsets.append(LaneOffset(s=s_start, a=curr_a, b=0.0))

    if not lane_offsets:
        lane_offsets.append(LaneOffset(s=0.0, a=0.0))

    road = Road(
        id=str(road_id),
        length=length,
        junction_id="-1",
        surface=_normalize_surface_value(fw_data.get("surface")),
        geometries=geometries,
        elevation_profile=layer_profile,
        lane_offsets=lane_offsets,
        lane_sections=lane_sections,
    )

    xodr.roads[road.id] = road

    for b_data in fw_data.get("bridges", []):
        road.objects.append(
            Bridge(
                s=b_data["s"],
                length=b_data["len"],
                id=f"{road_id}_b{len([o for o in road.objects if isinstance(o, Bridge)])}",
                type=b_data["type"] if b_data["type"] != "yes" else "concrete",
            )
        )

    for t_data in fw_data.get("tunnels", []):
        try:
            t_type = TunnelType(t_data["type"])
        except ValueError:
            t_type = TunnelType.STANDARD
        road.objects.append(
            Tunnel(
                s=t_data["s"],
                length=t_data["len"],
                id=f"{road_id}_t{len([o for o in road.objects if isinstance(o, Tunnel)])}",
                type=t_type,
            )
        )

    return road


def _has_nearby_parking_object(
    road: Road,
    s_pos: float,
    t_pos: float,
    eps_s: float = 1.5,
    eps_t: float = 1.5,
) -> bool:
    for road_object in road.objects:
        if road_object.type != "parking":
            continue
        if abs(road_object.s - s_pos) <= eps_s and abs(road_object.t - t_pos) <= eps_t:
            return True
    return False


def _build_street_parking_object(
    object_id: str,
    road: Road,
    s_pos: float,
    t_pos: float,
    outline_xy: list[tuple[float, float]],
) -> RoadObject:
    rx, ry, hdg = road.position_hdg_at(s_pos)
    cos_h = math.cos(hdg)
    sin_h = math.sin(hdg)

    local_uv: list[tuple[float, float]] = []
    for x, y in outline_xy:
        dx = x - rx
        dy = y - ry
        u = dx * cos_h + dy * sin_h
        v = -dx * sin_h + dy * cos_h
        local_uv.append((u, v))

    if local_uv:
        min_u = min(p[0] for p in local_uv)
        max_u = max(p[0] for p in local_uv)
        min_v = min(p[1] for p in local_uv)
        max_v = max(p[1] for p in local_uv)
        length = min(40.0, max(4.0, max_u - min_u))
        width = min(10.0, max(2.0, max_v - min_v))
        center_u = 0.5 * (min_u + max_u)
        center_v = 0.5 * (min_v + max_v)
    else:
        length = 6.0
        width = 2.5
        center_u = 0.0
        center_v = 0.0

    half_length = 0.5 * length
    half_width = 0.5 * width
    outline = RoadObjectOutline(
        corners=[
            CornerLocal(u=center_u + half_length, v=center_v + half_width, z=0.0),
            CornerLocal(u=center_u + half_length, v=center_v - half_width, z=0.0),
            CornerLocal(u=center_u - half_length, v=center_v - half_width, z=0.0),
            CornerLocal(u=center_u - half_length, v=center_v + half_width, z=0.0),
            CornerLocal(u=center_u + half_length, v=center_v + half_width, z=0.0),
        ]
    )

    return RoadObject(
        id=object_id,
        name="StreetSideParking",
        s=s_pos,
        t=t_pos,
        z_offset=0.0,
        hdg=0.0,
        roll=0.0,
        pitch=0.0,
        orientation="+",
        type="parking",
        width=width,
        length=length,
        outline=outline,
    )


def add_street_parking_objects_to_road(
    road: Road,
    edge_data: dict,
    is_forward: bool,
) -> None:
    _ = is_forward
    parking_objects = edge_data.get("parking_objects", [])
    if not parking_objects:
        return

    for parking_spec in parking_objects:
        anchor_xy = parking_spec.get("anchor_xy")
        if anchor_xy is None:
            continue

        s_pos, t_pos = road.project_point_to_st(anchor_xy)
        s_pos = min(max(0.0, s_pos), road.length)
        if _has_nearby_parking_object(road, s_pos, t_pos):
            continue

        source_id = str(parking_spec.get("source_id", "feature"))
        object_id = f"osm_parking_obj_{source_id}_{len(road.objects) + 1}".replace(":", "_")
        road.objects.append(
            _build_street_parking_object(
                object_id,
                road,
                s_pos,
                t_pos,
                parking_spec.get("outline_xy", []),
            )
        )


def create_smooth_geometry(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> Geometry:
    x0, y0 = p2
    x1, y1 = p3
    h0 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    h1 = math.atan2(p4[1] - p3[1], p4[0] - p3[0])

    u_target, v_target = _transform_to_local(x1, y1, x0, y0, h0)
    h_diff = _get_heading_difference(h0, h1)
    dist = math.hypot(u_target, v_target)

    # Keep very short connectors as simple lines, but allow near-lateral links
    # (e.g., dead-end U-turn caps) to remain parametric curves.
    if dist < 1e-4:
        return Geometry(s=0.0, x=x0, y=y0, hdg=h0, length=max(dist, 1e-4), type=Line())

    scale = 1.0 + (TANGENT_FACTOR * abs(h_diff))
    tangent = dist * scale

    b_u = tangent
    c_u = 3.0 * u_target - 2.0 * tangent - (tangent * math.cos(h_diff))
    d_u = -2.0 * u_target + tangent + (tangent * math.cos(h_diff))
    b_v = 0.0
    c_v = 3.0 * v_target - (tangent * math.sin(h_diff))
    d_v = -2.0 * v_target + (tangent * math.sin(h_diff))

    length = _integrate_arc_length(b_u, c_u, d_u, b_v, c_v, d_v)
    return Geometry(
        s=0.0,
        x=x0,
        y=y0,
        hdg=h0,
        length=length,
        type=ParamPoly3(
            au=0.0,
            bu=b_u,
            cu=c_u,
            du=d_u,
            av=0.0,
            bv=b_v,
            cv=c_v,
            dv=d_v,
            p_range=PRange.NORMALIZED,
        ),
    )


def _road_elevation_at_s(road: Road, s_value: float) -> float:
    if road.elevation_profile is None or not road.elevation_profile.elevations:
        return 0.0

    s_value = min(max(0.0, s_value), road.length)
    active = road.elevation_profile.elevations[0]
    for elevation in road.elevation_profile.elevations:
        if elevation.s <= s_value + 1e-6:
            active = elevation
        else:
            break

    ds = max(0.0, s_value - active.s)
    return active.a + active.b * ds + active.c * ds**2 + active.d * ds**3


def _road_center_t_at_s(road: Road, s: float) -> float:
    lane_section = road.lane_section_at(s)
    if lane_section is None:
        return 0.0
    s_offset = max(0.0, s - lane_section.s)
    left_width = lane_section.total_width_at(s_offset, LaneSide.LEFT, len(lane_section.left))
    right_width = lane_section.total_width_at(s_offset, LaneSide.RIGHT, len(lane_section.right))
    return road.lane_offset_at(s) + (left_width - right_width) / 2.0


def _driving_lane_indices(side_lanes: list[Lane]) -> list[tuple[int, Lane]]:
    return [(idx, lane) for idx, lane in enumerate(side_lanes) if lane.type == "driving" and lane.widths]


def _lane_outer_t(lane_section: LaneSection, s_offset: float, lane_idx: int, side: LaneSide) -> float:
    lane_list = lane_section.side_lanes(side)
    width = lane_list[lane_idx].width_at(s_offset)
    inner_offset = lane_section.total_width_at(s_offset, side, lane_idx)
    if side == LaneSide.RIGHT:
        return -(inner_offset + width)
    if side == LaneSide.LEFT:
        return inner_offset + width
    return 0.0


def _link_lanes(lane_sections: list[LaneSection], lane_sections_data: list[dict]):
    if len(lane_sections) <= 1:
        return

    def get_data_section(s, ls_data):
        active = ls_data[0]
        for d in ls_data:
            if d["s"] - 1e-4 <= s:
                active = d
            else:
                break
        return active

    for i in range(len(lane_sections) - 1):
        sec_curr = lane_sections[i]
        sec_next = lane_sections[i + 1]

        data_curr = get_data_section(sec_curr.s, lane_sections_data)
        data_next = get_data_section(sec_next.s, lane_sections_data)

        # Link center lane
        if sec_curr.center and sec_next.center:
            c_curr = sec_curr.center[0]
            c_next = sec_next.center[0]
            if c_curr.link is None:
                c_curr.link = LaneLink()
            c_curr.link.successor_id = c_next.id
            if c_next.link is None:
                c_next.link = LaneLink()
            c_next.link.predecessor_id = c_curr.id

        if data_curr == data_next:
            # Link left lanes by identical ID
            for l_curr in sec_curr.left:
                l_next = next((l for l in sec_next.left if l.id == l_curr.id), None)
                if l_next:
                    if l_curr.link is None:
                        l_curr.link = LaneLink()
                    l_curr.link.successor_id = l_next.id
                    if l_next.link is None:
                        l_next.link = LaneLink()
                    l_next.link.predecessor_id = l_curr.id
            # Link right lanes by identical ID
            for r_curr in sec_curr.right:
                r_next = next((r for r in sec_next.right if r.id == r_curr.id), None)
                if r_next:
                    if r_curr.link is None:
                        r_curr.link = LaneLink()
                    r_curr.link.successor_id = r_next.id
                    if r_next.link is None:
                        r_next.link = LaneLink()
                    r_next.link.predecessor_id = r_curr.id
        else:
            fw_map, _ = get_lane_mapping(data_curr["fw_types"], data_next["fw_types"])
            bw_map, _ = get_lane_mapping(data_curr["bw_types"], data_next["bw_types"])

            # Link right (forward) lanes
            for j in range(data_curr["n_fw"]):
                lane_id = -(j + 1)
                next_j = fw_map[j]
                if next_j != -1:
                    next_lane_id = -(next_j + 1)
                    l_curr = next((l for l in sec_curr.right if l.id == lane_id), None)
                    l_next = next((l for l in sec_next.right if l.id == next_lane_id), None)
                    if l_curr and l_next:
                        if l_curr.link is None:
                            l_curr.link = LaneLink()
                        l_curr.link.successor_id = l_next.id
                        if l_next.link is None:
                            l_next.link = LaneLink()
                        l_next.link.predecessor_id = l_curr.id

            # Link left (backward) lanes
            for j in range(data_curr["n_bw"]):
                lane_id = j + 1
                next_j = bw_map[j]
                if next_j != -1:
                    next_lane_id = next_j + 1
                    l_curr = next((l for l in sec_curr.left if l.id == lane_id), None)
                    l_next = next((l for l in sec_next.left if l.id == next_lane_id), None)
                    if l_curr and l_next:
                        if l_curr.link is None:
                            l_curr.link = LaneLink()
                        l_curr.link.successor_id = l_next.id
                        if l_next.link is None:
                            l_next.link = LaneLink()
                        l_next.link.predecessor_id = l_curr.id
