import math

from osm_to_opendrive.graph.traffic_signals import SignalKind
from osm_to_opendrive.opendrive.opendrive import (
    CornerLocal,
    LaneSide,
    Road,
    RoadObject,
    RoadObjectOutline,
    RoadSignal,
    SignalValidity,
)
from osm_to_opendrive.opendrive.roads import _road_center_t_at_s
from osm_to_opendrive.opendrive.signals import _get_nearby_road_signal

MAX_GRADE = 0.10
TURN_ARROW_SIGNAL_TYPE = "297"
TURN_ARROW_END_OFFSET = 4.0
TURN_ARROW_SPACING = 18.0
DEAD_END_UTURN_CAP_RADIUS = 1.0
TANGENT_FACTOR = 0.27
JUNCTION_ID_OFFSET = 100000
DEFAULT_ROAD_SURFACE = "asphalt"


def add_pedestrian_crossing_signals_to_road(
    road: Road,
    edge_data: dict,
    is_forward: bool,
    signal_id_start: int,
) -> int:
    pedestrian_signals = [
        s
        for s in edge_data.get("signals", [])
        if getattr(s, "kind", None) in {SignalKind.ZEBRA_CROSSING, SignalKind.DASHED_CROSSING}
    ]
    if not pedestrian_signals:
        return signal_id_start

    side = LaneSide.RIGHT if is_forward else LaneSide.LEFT
    lane_id_sign = -1 if is_forward else 1
    orientation = "+" if is_forward else "-"
    next_signal_id = signal_id_start

    for signal in pedestrian_signals:
        s_pos, _ = road.project_point_to_st(signal.position)
        s_pos = min(max(0.0, s_pos), road.length)
        t_pos = _road_center_t_at_s(road, s_pos)

        lane_section = road.lane_section_at(s_pos)
        if lane_section is None:
            continue

        lanes = lane_section.side_lanes(side)
        if not lanes:
            continue

        lane_ids = [lane_id_sign * (i + 1) for i in range(len(lanes))]
        from_lane = min(lane_ids)
        to_lane = max(lane_ids)

        sig_type = getattr(signal, "type", "293")
        sig_subtype = "-1" if sig_type == "293" else "0"

        existing = _get_nearby_road_signal(road, sig_type, sig_subtype, s_pos, t_pos)
        if existing:
            new_validity = SignalValidity(from_lane=from_lane, to_lane=to_lane)
            if new_validity not in existing.validities:
                existing.validities.append(new_validity)
            continue

        road.signals.append(
            RoadSignal(
                s=s_pos,
                t=t_pos,
                id=f"{next_signal_id}",
                type=sig_type,
                subtype=sig_subtype,
                orientation=orientation,
                dynamic="no",
                z_offset=0.0,
                country="DE",
                width=3.0,
                length=3.0,
                validities=[SignalValidity(from_lane=from_lane, to_lane=to_lane)],
            )
        )
        next_signal_id += 1

    return next_signal_id


def _estimate_crosswalk_length(road: Road, s_pos: float) -> float:
    lane_section = road.lane_section_at(s_pos)
    if lane_section is None:
        return 8.0

    section_s_offset = max(0.0, s_pos - lane_section.s)
    road_span = lane_section.total_width_at(
        section_s_offset, LaneSide.RIGHT, len(lane_section.right)
    ) + lane_section.total_width_at(section_s_offset, LaneSide.LEFT, len(lane_section.left))
    if road_span < 2.0:
        return 8.0
    return min(30.0, max(6.0, road_span + 1.0))


def _build_crosswalk_object(object_id: str, road: Road, s_pos: float, t_pos: float) -> RoadObject:
    length = _estimate_crosswalk_length(road, s_pos)
    width = 3.0
    half_length = 0.5 * length
    half_width = 0.5 * width

    outline = RoadObjectOutline(
        corners=[
            CornerLocal(u=half_length, v=half_width, z=0.0),
            CornerLocal(u=half_length, v=-half_width, z=0.0),
            CornerLocal(u=-half_length, v=-half_width, z=0.0),
            CornerLocal(u=-half_length, v=half_width, z=0.0),
        ]
    )

    return RoadObject(
        id=object_id,
        name="ContinentalCrosswalk",
        s=s_pos,
        t=t_pos,
        z_offset=0.0,
        hdg=math.pi / 2.0,
        roll=0.0,
        pitch=0.0,
        orientation="+",
        type="crosswalk",
        width=width,
        length=length,
        outline=outline,
    )


def _has_nearby_crosswalk_object(
    road: Road,
    s_pos: float,
    t_pos: float,
    eps_s: float = 1.0,
    eps_t: float = 1.0,
) -> bool:
    for road_object in road.objects:
        if road_object.type != "crosswalk":
            continue
        if abs(road_object.s - s_pos) <= eps_s and abs(road_object.t - t_pos) <= eps_t:
            return True
    return False


def add_pedestrian_crossing_objects_to_road(
    road: Road,
    edge_data: dict,
    is_forward: bool,
) -> None:
    _ = is_forward
    pedestrian_signals = [
        s
        for s in edge_data.get("signals", [])
        if getattr(s, "kind", None) in {SignalKind.ZEBRA_CROSSING, SignalKind.DASHED_CROSSING}
    ]
    if not pedestrian_signals:
        return

    for signal in pedestrian_signals:
        s_pos, _ = road.project_point_to_st(signal.position)
        s_pos = min(max(0.0, s_pos), road.length)
        t_pos = _road_center_t_at_s(road, s_pos)

        if _has_nearby_crosswalk_object(road, s_pos, t_pos):
            continue

        object_id = f"pedestrian_{signal.type}_{road.id}_{len(road.objects) + 1}"
        road.objects.append(_build_crosswalk_object(object_id, road, s_pos, t_pos))
