import math

from osm_to_opendrive.graph.traffic_signals import SignalKind
from osm_to_opendrive.opendrive.opendrive import (
    Controller,
    ControllerControl,
    Lane,
    LaneRoadMark,
    LaneSide,
    OpenDrive,
    Road,
    RoadSignal,
    SignalValidity,
)
from osm_to_opendrive.opendrive.roads import _clone_road_mark, _dedup_sorted_road_marks, _road_mark_active_at

MAX_GRADE = 0.10
TURN_ARROW_SIGNAL_TYPE = "297"
TURN_ARROW_END_OFFSET = 4.0
TURN_ARROW_SPACING = 18.0
DEAD_END_UTURN_CAP_RADIUS = 1.0
TANGENT_FACTOR = 0.27
JUNCTION_ID_OFFSET = 100000
DEFAULT_ROAD_SURFACE = "asphalt"


def _trim_lane_road_marks_for_stopline(
    lane: Lane,
    section_len: float,
    local_stop_s: float,
    is_forward: bool,
) -> None:
    if section_len <= 1e-6:
        return

    marks = _dedup_sorted_road_marks(lane.road_marks)
    if not marks:
        return

    local_stop_s = min(max(0.0, local_stop_s), section_len)

    if is_forward:
        if local_stop_s <= 1e-6:
            lane.road_marks = [LaneRoadMark(s_offset=0.0, type="none")]
            return
        if local_stop_s >= section_len - 1e-6:
            return

        kept = [_clone_road_mark(mark) for mark in marks if mark.s_offset < local_stop_s - 1e-6]
        kept.append(LaneRoadMark(s_offset=local_stop_s, type="none"))
        lane.road_marks = _dedup_sorted_road_marks(kept)
        return

    # Reverse travel direction on this road side: hide markings between road start and stop line.
    if local_stop_s >= section_len - 1e-6:
        lane.road_marks = [LaneRoadMark(s_offset=0.0, type="none")]
        return
    if local_stop_s <= 1e-6:
        return

    active_at_stop = _clone_road_mark(_road_mark_active_at(marks, local_stop_s), s_offset=local_stop_s)
    kept = [LaneRoadMark(s_offset=0.0, type="none"), active_at_stop]
    for mark in marks:
        if mark.s_offset > local_stop_s + 1e-6:
            kept.append(_clone_road_mark(mark))
    lane.road_marks = _dedup_sorted_road_marks(kept)


def _road_has_two_way_driving_lanes(road: Road) -> bool:
    for lane_section in road.lane_sections:
        has_right_driving = any(lane.type == "driving" for lane in lane_section.right)
        has_left_driving = any(lane.type == "driving" for lane in lane_section.left)
        if has_right_driving and has_left_driving:
            return True
    return False


def _truncate_road_marks_at_signal_stopline(
    road: Road,
    stop_s: float,
    side: LaneSide,
    is_forward: bool,
    trim_both_sides: bool = False,
) -> None:
    if not road.lane_sections:
        return

    stop_s = min(max(0.0, stop_s), road.length)
    remaining_length = road.length - stop_s if is_forward else stop_s
    if remaining_length >= 5.0:
        return

    sides_to_trim = [LaneSide.RIGHT, LaneSide.LEFT] if trim_both_sides else [side]

    for idx, lane_section in enumerate(road.lane_sections):
        section_start = lane_section.s
        section_end = road.length if idx + 1 >= len(road.lane_sections) else road.lane_sections[idx + 1].s
        section_len = max(0.0, section_end - section_start)
        if section_len <= 1e-6:
            continue

        if is_forward:
            if stop_s >= section_end - 1e-6:
                continue
            local_stop_s = max(0.0, stop_s - section_start)
        else:
            if stop_s <= section_start + 1e-6:
                continue
            local_stop_s = min(section_len, stop_s - section_start)

        for side_to_trim in sides_to_trim:
            for lane in lane_section.side_lanes(side_to_trim):
                _trim_lane_road_marks_for_stopline(lane, section_len, local_stop_s, is_forward)

        for center_lane in lane_section.center:
            _trim_lane_road_marks_for_stopline(center_lane, section_len, local_stop_s, is_forward)


def add_traffic_light_signals_to_road(
    xodr: OpenDrive,
    road: Road,
    edge_data: dict,
    is_forward: bool,
    signal_id_start: int,
    controller_index_start: int,
) -> tuple[int, int, list[str]]:
    edge_signals = [s for s in edge_data.get("signals", []) if getattr(s, "kind", None) == SignalKind.TRAFFIC_LIGHT]
    if not edge_signals:
        return signal_id_start, controller_index_start, []

    # Map direction to OpenDRIVE lane side and orientation relative to road s-axis.
    side = LaneSide.RIGHT if is_forward else LaneSide.LEFT
    orientation = "+" if is_forward else "-"
    lane_id_sign = -1 if is_forward else 1
    h_offset = 0 if is_forward else math.pi

    next_signal_id = signal_id_start
    next_controller_index = controller_index_start
    created_controller_ids: list[str] = []
    signal_s_positions: list[float] = []

    for edge_signal in edge_signals:
        s_pos, _ = road.project_point_to_st(edge_signal.position)
        s_pos = max(0, min(max(2.0, s_pos), road.length - 2.0))
        signal_s_positions.append(s_pos)

        lane_section = road.lane_section_at(s_pos)
        if lane_section is None:
            continue

        section_s_offset = max(0.0, s_pos - lane_section.s)
        lanes = lane_section.side_lanes(side)
        if not lanes:
            continue

        created_signal_ids: list[str] = []

        for lane_idx, lane in enumerate(lanes):
            if lane.type != "driving":
                continue
            od_lane_id = lane_id_sign * (lane_idx + 1)
            t_lane_center = lane_section.lane_center_t(section_s_offset, lane_idx, side) + road.lane_offset_at(s_pos)
            road.signals.append(
                RoadSignal(
                    s=s_pos,
                    t=t_lane_center,
                    id=f"{next_signal_id}",
                    type="1000011",
                    subtype="30",
                    orientation=orientation,
                    dynamic="yes",
                    z_offset=5.0,
                    country="OpenDRIVE",
                    height=0.78,
                    width=0.26,
                    validities=[SignalValidity(from_lane=od_lane_id, to_lane=od_lane_id)],
                    h_offset=h_offset,
                )
            )
            created_signal_ids.append(f"{next_signal_id}")
            next_signal_id += 1

        if created_signal_ids:
            controller_id = f"controller_road_{road.id}_{next_controller_index}"
            controller_name = f"TrafficLights_Road_{road.id}_{next_controller_index}"
            xodr.controllers[controller_id] = Controller(
                id=controller_id,
                name=controller_name,
                controls=[ControllerControl(signal_id=sid, type="1000011") for sid in created_signal_ids],
            )
            created_controller_ids.append(controller_id)
            next_controller_index += 1

    if signal_s_positions:
        stop_s = max(signal_s_positions) if is_forward else min(signal_s_positions)
        _truncate_road_marks_at_signal_stopline(
            road,
            stop_s,
            side,
            is_forward,
            trim_both_sides=_road_has_two_way_driving_lanes(road),
        )

    return next_signal_id, next_controller_index, created_controller_ids


def _normalize_turn_arrow_subtype(turn_directions) -> str | None:
    if not turn_directions:
        return None

    labels: set[str] = set()
    for direction in turn_directions:
        raw = getattr(direction, "value", direction)
        direction_name = str(raw).strip().lower()
        if not direction_name or direction_name == "none":
            continue
        if "left" in direction_name:
            labels.add("left")
            continue
        if "right" in direction_name:
            labels.add("right")
            continue
        if direction_name in {"through", "straight"}:
            labels.add("straight")
            continue
        if direction_name in {"reverse", "uturn", "u_turn", "u-turn"}:
            labels.add("reverse")

    if not labels:
        return None

    ordered = [label for label in ("left", "straight", "right", "reverse") if label in labels]
    return ";".join(ordered)


def _turn_lane_tags_at_junction_end(edge_data: dict) -> list | None:
    turn_series = list(edge_data.get("turns") or [])
    if not turn_series:
        return None

    for entry in reversed(turn_series):
        if entry:
            return entry
    return None


def _directional_stopline_s(road: Road, is_forward: bool) -> float | None:
    orientation = "+" if is_forward else "-"
    candidates = [signal.s for signal in road.signals if signal.type == "1000011" and signal.orientation == orientation]
    if not candidates:
        return None
    return max(candidates) if is_forward else min(candidates)


def _turn_arrow_positions(
    lane_start_s: float,
    lane_end_s: float,
    is_forward: bool,
    stopline_s: float | None,
) -> list[float]:
    if lane_end_s - lane_start_s <= 1e-6:
        return []

    boundary_s = lane_end_s if is_forward else lane_start_s
    if stopline_s is not None:
        boundary_s = min(boundary_s, stopline_s) if is_forward else max(boundary_s, stopline_s)

    first_s = boundary_s - TURN_ARROW_END_OFFSET if is_forward else boundary_s + TURN_ARROW_END_OFFSET
    limit_start = lane_start_s + 5.0 if is_forward else lane_start_s + 1e-6
    limit_end = lane_end_s - 1e-6 if is_forward else lane_end_s - 5.0

    if first_s < limit_start or first_s > limit_end:
        return []

    positions: list[float] = []
    current_s = first_s
    while limit_start <= current_s <= limit_end:
        positions.append(current_s)
        current_s = current_s - TURN_ARROW_SPACING if is_forward else current_s + TURN_ARROW_SPACING

    positions.sort()
    return positions


def add_turn_arrow_signals_to_road(
    road: Road,
    edge_data: dict,
    is_forward: bool,
    signal_id_start: int,
) -> int:
    lane_turn_tags = _turn_lane_tags_at_junction_end(edge_data)
    if not lane_turn_tags:
        return signal_id_start

    if not road.lane_sections:
        return signal_id_start

    side = LaneSide.RIGHT if is_forward else LaneSide.LEFT
    orientation = "+" if is_forward else "-"

    lane_section_idx = len(road.lane_sections) - 1 if is_forward else 0
    lane_section = road.lane_sections[lane_section_idx]

    section_bounds: list[tuple[float, float]] = []
    for idx, ls in enumerate(road.lane_sections):
        s0 = ls.s
        s1 = road.lane_sections[idx + 1].s if idx + 1 < len(road.lane_sections) else road.length
        section_bounds.append((s0, s1))

    def _find_lane_index_by_id(side_lanes: list[Lane], lane_id: int) -> int | None:
        for idx, candidate in enumerate(side_lanes):
            if candidate.id == lane_id and candidate.type == "driving":
                return idx
        return None

    def _contiguous_lane_span(lane_id: int) -> tuple[float, float] | None:
        if is_forward:
            idx = lane_section_idx
            while idx > 0:
                prev_side_lanes = road.lane_sections[idx - 1].side_lanes(side)
                if _find_lane_index_by_id(prev_side_lanes, lane_id) is None:
                    break
                idx -= 1
            span_start, _ = section_bounds[idx]
            _, span_end = section_bounds[lane_section_idx]
            return span_start, span_end

        idx = lane_section_idx
        while idx + 1 < len(road.lane_sections):
            next_side_lanes = road.lane_sections[idx + 1].side_lanes(side)
            if _find_lane_index_by_id(next_side_lanes, lane_id) is None:
                break
            idx += 1
        span_start, _ = section_bounds[lane_section_idx]
        _, span_end = section_bounds[idx]
        return span_start, span_end

    def get_turn_subtype_at_s(s: float, l_idx: int) -> str | None:
        turn_series = edge_data.get("turns")
        if not turn_series:
            return None
        segment_lengths = edge_data["center_polyline"].get_segment_lengths()
        start_trim = float(edge_data.get("start_trim", 0.0))

        untrimmed_s = s + start_trim if is_forward else (road.length - s) + start_trim

        current_s = 0.0
        segment_idx = len(segment_lengths) - 1
        for i, length in enumerate(segment_lengths):
            if current_s <= untrimmed_s <= current_s + length + 1e-3:
                segment_idx = i
                break
            current_s += length

        if segment_idx >= len(turn_series):
            return None
        turn_tags = turn_series[segment_idx]
        if not turn_tags:
            return None
        if l_idx >= len(turn_tags):
            return None
        return _normalize_turn_arrow_subtype(turn_tags[l_idx])

    stopline_s = _directional_stopline_s(road, is_forward)
    next_signal_id = signal_id_start
    side_lanes = lane_section.side_lanes(side)

    for lane_idx, lane in enumerate(side_lanes):
        if lane.type != "driving":
            continue

        if lane_idx >= len(lane_turn_tags):
            continue
        if _normalize_turn_arrow_subtype(lane_turn_tags[lane_idx]) is None:
            continue

        span = _contiguous_lane_span(lane.id)
        if span is None:
            continue
        lane_start_s, lane_end_s = span

        for s_pos in _turn_arrow_positions(lane_start_s, lane_end_s, is_forward, stopline_s):
            target_lane_section = road.lane_section_at(s_pos)
            if target_lane_section is None:
                continue

            target_side_lanes = target_lane_section.side_lanes(side)
            target_lane_idx = _find_lane_index_by_id(target_side_lanes, lane.id)
            if target_lane_idx is None:
                continue

            subtype = get_turn_subtype_at_s(s_pos, target_lane_idx)
            if not subtype:
                continue

            section_s_offset = max(0.0, s_pos - target_lane_section.s)
            t_pos = target_lane_section.lane_center_t(section_s_offset, target_lane_idx, side) + road.lane_offset_at(
                s_pos
            )

            if _get_nearby_road_signal(
                road,
                TURN_ARROW_SIGNAL_TYPE,
                subtype,
                s_pos,
                t_pos,
                eps_s=0.4,
                eps_t=0.7,
            ):
                continue

            road.signals.append(
                RoadSignal(
                    s=s_pos,
                    t=t_pos,
                    id=f"{next_signal_id}",
                    type=TURN_ARROW_SIGNAL_TYPE,
                    subtype=subtype,
                    orientation=orientation,
                    dynamic="no",
                    z_offset=0.0,
                    country="DE",
                    height=0.0,
                    width=0.5,
                    length=5.0,
                    validities=[SignalValidity(from_lane=lane.id, to_lane=lane.id)],
                )
            )
            next_signal_id += 1

    return next_signal_id


def _signal_type_subtype_from_signal(signal) -> tuple[str, str]:
    kind = getattr(signal, "kind", None)
    if kind == SignalKind.STOP_SIGN:
        return "206", "0"
    if kind == SignalKind.GIVE_WAY_SIGN:
        return "205", "0"
    if kind == SignalKind.SPEED_SIGN:
        # Extract value from type (e.g., DE:274-50)
        subtype = "0"
        if "-" in signal.type:
            subtype = signal.type.split("-", 1)[1]
        return "274", subtype

    first = signal.type.split(";")[0].split(",")[0].strip()
    if ":" in first:
        first = first.split(":", 1)[1]

    if not first:
        return "1000002", "0"

    if "-" in first:
        sign_type_code, sign_subtype_code = first.split("-", 1)
        sign_type_code = sign_type_code.strip() or "1000002"
        sign_subtype_code = sign_subtype_code.strip() or "0"
        return sign_type_code, sign_subtype_code

    return first, "0"


def add_traffic_signs_to_road(
    road: Road,
    edge_data: dict,
    is_forward: bool,
    signal_id_start: int,
) -> int:
    edge_signs = [
        s
        for s in edge_data.get("signals", [])
        if getattr(s, "kind", None)
        in {SignalKind.STOP_SIGN, SignalKind.GIVE_WAY_SIGN, SignalKind.SPEED_SIGN, SignalKind.TRAFFIC_SIGN}
    ]
    if not edge_signs:
        return signal_id_start

    side = LaneSide.RIGHT if is_forward else LaneSide.LEFT
    lane_id_sign = -1 if is_forward else 1
    next_signal_id = signal_id_start

    for edge_sign in edge_signs:
        s_pos, t_pos = road.project_point_to_st(edge_sign.position)
        s_pos = min(max(0.0, s_pos), road.length - 0.1)

        lane_section = road.lane_section_at(s_pos)
        if lane_section is None:
            continue

        section_s_offset = max(0.0, s_pos - lane_section.s)
        lanes = lane_section.side_lanes(side)
        if not lanes:
            continue

        if getattr(edge_sign, "mapped_on_way", False):
            road_half_width = lane_section.total_width_at(section_s_offset, side, len(lanes))
            roadside_offset = road_half_width + 1.2
            t_lane_center = -roadside_offset if side == LaneSide.RIGHT else roadside_offset
            t_lane_center += road.lane_offset_at(s_pos)
        else:
            t_lane_center = t_pos

        lane_ids = [lane_id_sign * (i + 1) for i in range(len(lanes))]
        from_lane = min(lane_ids)
        to_lane = max(lane_ids)
        sign_type, sign_subtype = _signal_type_subtype_from_signal(edge_sign)

        road.signals.append(
            RoadSignal(
                s=s_pos,
                t=t_lane_center,
                id=f"{next_signal_id}",
                type=sign_type,
                subtype=sign_subtype,
                value=sign_subtype,
                orientation="+" if is_forward else "-",
                dynamic="no",
                z_offset=2.2,
                country="DE",
                height=0.6,
                width=0.6,
                validities=[SignalValidity(from_lane=from_lane, to_lane=to_lane)],
            )
        )
        next_signal_id += 1

    return next_signal_id


def _get_nearby_road_signal(
    road: Road,
    signal_type: str,
    signal_subtype: str,
    s_pos: float,
    t_pos: float,
    eps_s: float = 0.6,
    eps_t: float = 1.2,
) -> RoadSignal | None:
    for signal in road.signals:
        if signal.type != signal_type or signal.subtype != signal_subtype:
            continue
        if abs(signal.s - s_pos) <= eps_s and abs(signal.t - t_pos) <= eps_t:
            return signal
    return None
