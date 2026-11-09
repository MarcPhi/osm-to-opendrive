import math

from osm_to_opendrive.graph.graph import RoadGraph
from osm_to_opendrive.opendrive.elevation_profile import (
    constant_elevation_profile,
)
from osm_to_opendrive.opendrive.opendrive import (
    Junction,
    JunctionConnection,
    JunctionLaneLink,
    Lane,
    LaneLink,
    LaneOffset,
    LaneSection,
    LaneSide,
    LaneWidth,
    OpenDrive,
    Road,
    RoadLink,
)
from osm_to_opendrive.opendrive.roads import (
    _driving_lane_indices,
    _road_elevation_at_s,
    create_smooth_geometry,
)

MAX_GRADE = 0.10
TURN_ARROW_SIGNAL_TYPE = "297"
TURN_ARROW_END_OFFSET = 4.0
TURN_ARROW_SPACING = 18.0
DEAD_END_UTURN_CAP_RADIUS = 1.0
TANGENT_FACTOR = 0.27
JUNCTION_ID_OFFSET = 100000
DEFAULT_ROAD_SURFACE = "asphalt"


def relax_junction_planes_for_grade(
    junction_plane_z: dict[str, float],
    road_endpoint_junctions: dict[str, dict[str, str]],
    road_endpoint_tagged: dict[str, dict[str, bool]],
    road_endpoint_fixed_z: dict[str, dict[str, float]],
    road_tagged_anchors: dict[str, list[tuple[float, float]]],
    roads_by_id: dict[str, Road],
    max_grade: float,
    iterations: int = 60,
) -> list[str]:
    warnings: list[str] = []
    if not junction_plane_z:
        return warnings

    for _ in range(iterations):
        changed = False
        for road_id, endpoint_map in road_endpoint_junctions.items():
            if "start" not in endpoint_map or "end" not in endpoint_map:
                continue

            road = roads_by_id.get(road_id)
            if road is None or road.length <= 1e-6:
                continue

            s_jid = endpoint_map["start"]
            e_jid = endpoint_map["end"]
            if s_jid not in junction_plane_z or e_jid not in junction_plane_z:
                continue

            tagged = road_endpoint_tagged.get(road_id, {})
            fixed = road_endpoint_fixed_z.get(road_id, {})

            s_fixed = bool(tagged.get("start", False))
            e_fixed = bool(tagged.get("end", False))
            s_z = fixed.get("start", junction_plane_z[s_jid]) if s_fixed else junction_plane_z[s_jid]
            e_z = fixed.get("end", junction_plane_z[e_jid]) if e_fixed else junction_plane_z[e_jid]

            limit = max_grade * road.length
            dz = s_z - e_z

            anchors = road_tagged_anchors.get(road_id, [])
            if anchors:
                if not s_fixed:
                    z_old = junction_plane_z[s_jid]
                    low = -float("inf")
                    high = float("inf")
                    for anchor_s, anchor_z in anchors:
                        d = max(anchor_s, 1e-6)
                        dz_lim = max_grade * d
                        low = max(low, anchor_z - dz_lim)
                        high = min(high, anchor_z + dz_lim)
                    if low <= high:
                        z_new = min(max(z_old, low), high)
                        if abs(z_new - z_old) > 1e-7:
                            junction_plane_z[s_jid] = z_new
                            changed = True
                    else:
                        warnings.append(
                            f"Warning: internal tagged anchors on road {road_id} are infeasible from start junction {s_jid}."
                        )

                if not e_fixed:
                    z_old = junction_plane_z[e_jid]
                    low = -float("inf")
                    high = float("inf")
                    for anchor_s, anchor_z in anchors:
                        d = max(road.length - anchor_s, 1e-6)
                        dz_lim = max_grade * d
                        low = max(low, anchor_z - dz_lim)
                        high = min(high, anchor_z + dz_lim)
                    if low <= high:
                        z_new = min(max(z_old, low), high)
                        if abs(z_new - z_old) > 1e-7:
                            junction_plane_z[e_jid] = z_new
                            changed = True
                    else:
                        warnings.append(
                            f"Warning: internal tagged anchors on road {road_id} are infeasible from end junction {e_jid}."
                        )

                s_z = fixed.get("start", junction_plane_z[s_jid]) if s_fixed else junction_plane_z[s_jid]
                e_z = fixed.get("end", junction_plane_z[e_jid]) if e_fixed else junction_plane_z[e_jid]
                dz = s_z - e_z

            if abs(dz) <= limit + 1e-8:
                continue

            if s_fixed and e_fixed:
                warnings.append(
                    f"Warning: fixed endpoints on road {road_id} are infeasible for {max_grade * 100:.1f}% grade (dz={abs(dz):.2f}m, L={road.length:.2f}m)."
                )
                continue

            if s_fixed and not e_fixed:
                low = s_z - limit
                high = s_z + limit
                z_old = junction_plane_z[e_jid]
                z_new = min(max(z_old, low), high)
                if abs(z_new - z_old) > 1e-7:
                    junction_plane_z[e_jid] = z_new
                    changed = True
                continue

            if e_fixed and not s_fixed:
                low = e_z - limit
                high = e_z + limit
                z_old = junction_plane_z[s_jid]
                z_new = min(max(z_old, low), high)
                if abs(z_new - z_old) > 1e-7:
                    junction_plane_z[s_jid] = z_new
                    changed = True
                continue

            # Both endpoints are free -> move both junction planes toward feasibility.
            excess = abs(dz) - limit
            shift = 0.5 * excess
            if dz > 0:
                junction_plane_z[s_jid] -= shift
                junction_plane_z[e_jid] += shift
            else:
                junction_plane_z[s_jid] += shift
                junction_plane_z[e_jid] -= shift
            changed = True

        if not changed:
            break

    return warnings


def _add_dead_end_uturn_caps(
    xodr: OpenDrive,
    next_road_id: int,
    next_junction_id: int,
) -> tuple[int, int]:
    base_roads = list(xodr.roads.values())

    for road in base_roads:
        if road.junction_id != "-1" or not road.lane_sections:
            continue

        for endpoint in ("start", "end"):
            if endpoint == "start":
                if road.predecessor is not None:
                    continue
                lane_section = road.lane_sections[0]
                s_endpoint = 0.0
                s_offset = 0.0
                in_side = LaneSide.LEFT
                out_side = LaneSide.RIGHT
                _, _, heading = road.position_hdg_at(0.0)
                heading_in = heading + math.pi
                heading_out = heading
            else:
                if road.successor is not None:
                    continue
                lane_section = road.lane_sections[-1]
                s_endpoint = road.length
                s_offset = max(0.0, road.length - lane_section.s)
                in_side = LaneSide.RIGHT
                out_side = LaneSide.LEFT
                _, _, heading = road.position_hdg_at(road.length)
                heading_in = heading
                heading_out = heading + math.pi

            in_side_lanes = lane_section.side_lanes(in_side)
            out_side_lanes = lane_section.side_lanes(out_side)
            in_driving_lanes = _driving_lane_indices(in_side_lanes)
            out_driving_lanes = _driving_lane_indices(out_side_lanes)
            if not in_driving_lanes or not out_driving_lanes:
                continue

            junction_id = str(next_junction_id)
            next_junction_id += 1
            junction = Junction(id=junction_id, type="default")
            xodr.junctions[junction_id] = junction

            if endpoint == "start":
                road.predecessor = RoadLink(element_type="junction", element_id=junction_id)
            else:
                road.successor = RoadLink(element_type="junction", element_id=junction_id)

            for in_rank, (in_lane_idx, in_lane) in enumerate(in_driving_lanes):
                if len(in_driving_lanes) == 1:
                    out_rank = len(out_driving_lanes) // 2
                else:
                    out_rank = round(in_rank * (len(out_driving_lanes) - 1) / (len(in_driving_lanes) - 1))
                out_lane_idx, out_lane = out_driving_lanes[min(max(out_rank, 0), len(out_driving_lanes) - 1)]

                in_offset = lane_section.lane_center_t(s_offset, in_lane_idx, in_side)
                out_offset = lane_section.lane_center_t(s_offset, out_lane_idx, out_side)

                x_start, y_start = road.point_at_offset(s_endpoint, in_offset)
                x_end, y_end = road.point_at_offset(s_endpoint, out_offset)

                lead_dist = DEAD_END_UTURN_CAP_RADIUS + 0.35 * abs(out_offset - in_offset)
                p_in_prev = (
                    x_start - lead_dist * math.cos(heading_in),
                    y_start - lead_dist * math.sin(heading_in),
                )
                p_out_next = (
                    x_end + lead_dist * math.cos(heading_out),
                    y_end + lead_dist * math.sin(heading_out),
                )

                conn_geom = create_smooth_geometry(p_in_prev, (x_start, y_start), (x_end, y_end), p_out_next)
                if conn_geom.length <= 1e-4:
                    continue

                conn_road_id = str(next_road_id)
                next_road_id += 1

                in_width = max(0.1, in_lane.width_at(s_offset))
                out_width = max(0.1, out_lane.width_at(s_offset))
                width_b = (out_width - in_width) / max(conn_geom.length, 1e-3)

                conn_lane_id = -1
                conn_lane = Lane(
                    id=conn_lane_id,
                    type="driving",
                    widths=[LaneWidth(s_offset=0.0, a=in_width, b=width_b, c=0.0, d=0.0)],
                    link=LaneLink(predecessor_id=in_lane.id, successor_id=out_lane.id),
                )

                left_lanes = []
                right_lanes = [conn_lane]

                conn_road = Road(
                    id=conn_road_id,
                    length=conn_geom.length,
                    junction_id=str(junction.id),
                    predecessor=RoadLink(element_type="road", element_id=road.id, contact_point=endpoint),
                    successor=RoadLink(element_type="road", element_id=road.id, contact_point=endpoint),
                    geometries=[conn_geom],
                    elevation_profile=constant_elevation_profile(_road_elevation_at_s(road, s_endpoint)),
                    lane_offsets=[
                        LaneOffset(
                            s=0.0, a=in_width / 2, b=(out_width / 2 - in_width / 2) / max(conn_geom.length, 1e-3)
                        )
                    ],
                    lane_sections=[
                        LaneSection(
                            s=0.0,
                            center=[Lane(id=0, type="none", road_marks=[])],
                            left=left_lanes,
                            right=right_lanes,
                        )
                    ],
                )
                xodr.roads[conn_road_id] = conn_road

                junction.connections.append(
                    JunctionConnection(
                        id=str(len(junction.connections)),
                        incoming_road=road.id,
                        connecting_road=conn_road_id,
                        contact_point="start",
                        lane_links=[JunctionLaneLink(from_id=in_lane.id, to_id=conn_lane_id)],
                    )
                )

    return next_road_id, next_junction_id


def _process_direct_junction(
    xodr: OpenDrive,
    junction: Junction,
    junction_index: int,
    graph: RoadGraph,
    edge_to_road: dict,
):
    """Processes a direct junction (merge/split) without creating connection roads, using linkedRoad instead."""
    lane_connections = graph.get_junction_group_lane_connections(junction_index)

    # Group by incoming road to create connections
    connection_map = {}

    for in_e, out_e, in_lane_id, out_lane_id in lane_connections:
        in_e_key = (in_e[0], in_e[1], in_e[2])
        out_e_key = (out_e[0], out_e[1], out_e[2])
        in_road, in_is_forward = edge_to_road[in_e_key]
        out_road, out_is_forward = edge_to_road[out_e_key]

        out_cp = "start" if out_is_forward else "end"

        # Link the roads directly
        if in_is_forward:
            in_road.successor = RoadLink(element_type="junction", element_id=junction.id)
        else:
            in_road.predecessor = RoadLink(element_type="junction", element_id=junction.id)

        if out_is_forward:
            out_road.predecessor = RoadLink(element_type="junction", element_id=junction.id)
        else:
            out_road.successor = RoadLink(element_type="junction", element_id=junction.id)

        in_od_id = -(in_lane_id + 1) if in_is_forward else (in_lane_id + 1)
        real_out_od_id = -(out_lane_id + 1) if out_is_forward else (out_lane_id + 1)

        # Directly link lanes
        in_lane = in_road.find_lane(-1 if in_is_forward else 0, in_od_id)
        if in_lane:
            if in_lane.link is None:
                in_lane.link = LaneLink()
            if in_is_forward:
                in_lane.link.successor_id = real_out_od_id
            else:
                in_lane.link.predecessor_id = real_out_od_id

        out_lane = out_road.find_lane(0 if out_is_forward else -1, real_out_od_id)
        if out_lane:
            if out_lane.link is None:
                out_lane.link = LaneLink()
            if out_is_forward:
                out_lane.link.predecessor_id = in_od_id
            else:
                out_lane.link.successor_id = in_od_id

        # Group into <connection> elements by (incomingRoad, linkedRoad)
        conn_key = (in_road.id, out_road.id)
        if conn_key not in connection_map:
            connection_map[conn_key] = JunctionConnection(
                id=str(len(connection_map)),
                incoming_road=in_road.id,
                linked_road=out_road.id,
                contact_point=out_cp,
                lane_links=[],
            )

        connection_map[conn_key].lane_links.append(JunctionLaneLink(from_id=in_od_id, to_id=real_out_od_id))

    for conn in connection_map.values():
        junction.connections.append(conn)
