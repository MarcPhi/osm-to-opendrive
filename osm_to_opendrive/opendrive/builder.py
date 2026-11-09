import logging
import math
from datetime import datetime

from osm_to_opendrive.graph.graph import RoadGraph
from osm_to_opendrive.opendrive.crossings import (
    add_pedestrian_crossing_objects_to_road,
    add_pedestrian_crossing_signals_to_road,
)
from osm_to_opendrive.opendrive.elevation_profile import (
    build_trimmed_height_samples,
    constant_elevation_profile,
    constrain_profile_endpoints,
    flatten_junction_group_height,
)
from osm_to_opendrive.opendrive.junctions import _add_dead_end_uturn_caps, relax_junction_planes_for_grade
from osm_to_opendrive.opendrive.opendrive import (
    Geometry,
    Header,
    Junction,
    JunctionBoundary,
    JunctionBoundarySegment,
    JunctionConnection,
    JunctionControllerRef,
    JunctionLaneLink,
    Lane,
    LaneLink,
    LaneRoadMark,
    LaneSection,
    LaneSide,
    LaneWidth,
    Line,
    Offset,
    OpenDrive,
    Road,
    RoadLink,
)
from osm_to_opendrive.opendrive.roads import (
    _majority_surface,
    _normalize_surface_value,
    create_road_from_edge,
    create_smooth_geometry,
)
from osm_to_opendrive.opendrive.signals import (
    add_traffic_light_signals_to_road,
    add_traffic_signs_to_road,
    add_turn_arrow_signals_to_road,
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


def graph_to_opendrive(graph: RoadGraph) -> OpenDrive:
    xodr = OpenDrive()

    if not graph.node_coords:
        return xodr

    projector = graph.projector

    xodr.header = Header(
        name="Converted OSM",
        date=datetime.now().strftime("%a %b %d %H:%M:%S %Y"),
        north=0.0,
        south=0.0,
        east=0.0,
        west=0.0,
        geo_reference=projector.proj_str,
        offset=Offset(x=projector.x_offset, y=projector.y_offset),
    )

    edge_to_road: dict[tuple[int, int, int], tuple[Road, bool]] = {}
    next_road_id = 0
    next_signal_id = 1
    next_controller_index = 1
    visited_edges = set()

    node_to_junction_id: dict[int, str] = {}
    for junction_index, group in enumerate(graph.junction_groups):
        jid = str(JUNCTION_ID_OFFSET + junction_index)
        for node_id in group.node_ids:
            node_to_junction_id[node_id] = jid

    junction_controller_ids: dict[str, list[str]] = {}
    junction_endpoint_heights: dict[str, list[float]] = {}
    road_endpoint_junctions: dict[str, dict[str, str]] = {}
    road_endpoint_tagged: dict[str, dict[str, bool]] = {}
    road_endpoint_fixed_z: dict[str, dict[str, float]] = {}
    road_tagged_anchors: dict[str, list[tuple[float, float]]] = {}

    # Internal edges (both endpoints inside the same junction group) are only
    # topological artifacts and should not become OpenDRIVE roads.
    internal_edge_keys: set[tuple[int, int, int]] = set()
    for group_id in range(len(graph.junction_groups)):
        _, _, internal_edges = graph.get_group_edges(graph.junction_groups[group_id].node_ids)
        for u, v, k, _ in internal_edges:
            internal_edge_keys.add((u, v, k))

    all_edges = sorted(graph.edges(keys=True, data=True), key=lambda e: (e[0], e[1], e[2]))

    for edge in all_edges:
        u, v, k, data = edge
        if (u, v, k) in internal_edge_keys:
            continue
        if (u, v, k) in visited_edges:
            continue
        opp = graph.get_opposite_edge(edge)
        visited_edges.add((u, v, k))
        if opp:
            visited_edges.add((opp[0], opp[1], opp[2]))
        road = create_road_from_edge(xodr, edge, opp, next_road_id)
        if road is not None:
            edge_to_road[(u, v, k)] = (road, True)
            if opp:
                edge_to_road[(opp[0], opp[1], opp[2])] = (road, False)

            heights = data.get("heights", [])
            heights_fixed = data.get("heights_fixed", [])
            start_z = float(heights[0]) if heights else 0.0
            end_z = float(heights[-1]) if heights else 0.0
            endpoint_map: dict[str, str] = {}
            tagged_map: dict[str, bool] = {
                "start": bool(heights_fixed[0]) if heights_fixed else False,
                "end": bool(heights_fixed[-1]) if heights_fixed else False,
            }
            start_junction_id = node_to_junction_id.get(u)
            end_junction_id = node_to_junction_id.get(v)
            if start_junction_id is not None:
                endpoint_map["start"] = start_junction_id
                junction_endpoint_heights.setdefault(start_junction_id, []).append(start_z)
            if end_junction_id is not None:
                endpoint_map["end"] = end_junction_id
                junction_endpoint_heights.setdefault(end_junction_id, []).append(end_z)
            if endpoint_map:
                road_endpoint_junctions[road.id] = endpoint_map
                road_endpoint_tagged[road.id] = tagged_map
                road_endpoint_fixed_z[road.id] = {"start": start_z, "end": end_z}

            samples = build_trimmed_height_samples(
                center_polyline=data["center_polyline"],
                heights=data.get("heights", []),
                height_fixed=data.get("heights_fixed", []),
                start_trim=float(data.get("start_trim", 0.0)),
                end_trim=float(data.get("end_trim", 0.0)),
            )
            anchors = [(s, z) for s, z, is_fixed in samples if is_fixed]
            if anchors:
                road_tagged_anchors[road.id] = anchors

            next_signal_id, next_controller_index, fw_controller_ids = add_traffic_light_signals_to_road(
                xodr, road, data, True, next_signal_id, next_controller_index
            )
            next_signal_id = add_traffic_signs_to_road(road, data, True, next_signal_id)
            next_signal_id = add_pedestrian_crossing_signals_to_road(road, data, True, next_signal_id)
            add_pedestrian_crossing_objects_to_road(road, data, True)
            fw_junction_id = node_to_junction_id.get(v)
            if fw_junction_id is not None:
                next_signal_id = add_turn_arrow_signals_to_road(road, data, True, next_signal_id)
            if fw_junction_id and fw_controller_ids:
                junction_controller_ids.setdefault(fw_junction_id, []).extend(fw_controller_ids)
            if opp:
                next_signal_id, next_controller_index, bw_controller_ids = add_traffic_light_signals_to_road(
                    xodr, road, opp[3], False, next_signal_id, next_controller_index
                )
                next_signal_id = add_traffic_signs_to_road(road, opp[3], False, next_signal_id)
                next_signal_id = add_pedestrian_crossing_signals_to_road(road, opp[3], False, next_signal_id)
                add_pedestrian_crossing_objects_to_road(road, opp[3], False)
                bw_junction_id = node_to_junction_id.get(opp[1])
                if bw_junction_id is not None:
                    next_signal_id = add_turn_arrow_signals_to_road(road, opp[3], False, next_signal_id)
                if bw_junction_id and bw_controller_ids:
                    junction_controller_ids.setdefault(bw_junction_id, []).extend(bw_controller_ids)
            next_road_id += 1

    junction_plane_z: dict[str, float] = {
        jid: flatten_junction_group_height(heights) for jid, heights in junction_endpoint_heights.items()
    }

    relax_warnings = relax_junction_planes_for_grade(
        junction_plane_z=junction_plane_z,
        road_endpoint_junctions=road_endpoint_junctions,
        road_endpoint_tagged=road_endpoint_tagged,
        road_endpoint_fixed_z=road_endpoint_fixed_z,
        road_tagged_anchors=road_tagged_anchors,
        roads_by_id=xodr.roads,
        max_grade=MAX_GRADE,
    )
    for message in relax_warnings:
        logger.warning(message)

    for road_id, endpoint_map in road_endpoint_junctions.items():
        road = xodr.roads.get(road_id)
        if road is None:
            continue
        endpoint_tagged = road_endpoint_tagged.get(road_id, {})
        start_z = None
        end_z = None
        if "start" in endpoint_map and not endpoint_tagged.get("start", False):
            start_z = junction_plane_z.get(endpoint_map["start"], 0.0)
        if "end" in endpoint_map and not endpoint_tagged.get("end", False):
            end_z = junction_plane_z.get(endpoint_map["end"], 0.0)
        if road.elevation_profile is None:
            base_z = start_z if start_z is not None else (end_z if end_z is not None else 0.0)
            road.elevation_profile = constant_elevation_profile(base_z)

        if start_z is not None and end_z is not None and road.length > 1e-6:
            dz = abs(end_z - start_z)
            if dz > MAX_GRADE * road.length + 1e-6:
                logger.warning(
                    f"road {road.id} cannot satisfy both junction plane heights within {MAX_GRADE * 100:.1f}% grade (dz={dz:.2f}m, L={road.length:.2f}m)."
                )

        road.elevation_profile = constrain_profile_endpoints(
            profile=road.elevation_profile,
            length=road.length,
            max_grade=MAX_GRADE,
            start_z=start_z,
            end_z=end_z,
        )

    next_junction_id = JUNCTION_ID_OFFSET + len(graph.junction_groups)
    for junction_index in range(len(graph.junction_groups)):
        junction_id = str(JUNCTION_ID_OFFSET + junction_index)
        junction_nodes = graph.junction_groups[junction_index].node_ids
        is_split_junction = graph.is_split_junction(junction_nodes)
        is_merge_junction = graph.is_merge_junction(junction_nodes)
        is_lane_transition_junction = graph.is_lane_transition_junction(junction_nodes)
        in_edges, out_edges, _ = graph.get_group_edges(junction_nodes)
        junction_surface_candidates: list[str] = []
        for edge in in_edges + out_edges:
            edge_key = (edge[0], edge[1], edge[2])
            if edge_key not in edge_to_road:
                continue
            junction_surface_candidates.append(_normalize_surface_value(edge_to_road[edge_key][0].surface))
        junction_surface = _majority_surface(junction_surface_candidates)
        junction_plane = junction_plane_z.get(junction_id, 0.0)
        # junction = Junction(id=junction_id, type="direct" if is_merge_junction else "default")
        junction = Junction(id=junction_id, type="default")
        controller_ids = junction_controller_ids.get(junction_id, [])
        unique_controller_ids = list(dict.fromkeys(controller_ids))
        junction.controllers = [
            JunctionControllerRef(id=controller_id, type="0", sequence=i)
            for i, controller_id in enumerate(unique_controller_ids)
        ]
        xodr.junctions[junction_id] = junction

        if not is_lane_transition_junction and not is_split_junction and not is_merge_junction:
            poly_xy, segments = graph.get_junction_shape(junction_index, return_segments=True)
            if len(poly_xy) >= 3:
                pts = list(poly_xy)
                if pts[0] != pts[-1]:
                    pts.append(pts[0])

                area = sum(pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1] for i in range(len(pts) - 1))
                is_cw = area < 0

                if is_cw:
                    segments.reverse()

                junction.boundary = JunctionBoundary(segments=[])

                for seg in segments:
                    if seg["type"] == "joint":
                        edge_key = seg["edge"]
                        is_incoming = seg["is_incoming"]
                        road_data = edge_to_road.get(edge_key)
                        if road_data:
                            od_road, is_forward = road_data
                            contact = "end" if (is_incoming == is_forward) else "start"
                            junction.boundary.segments.append(
                                JunctionBoundarySegment(type="joint", road_id=od_road.id, contact_point=contact)
                            )
                    elif seg["type"] == "lane":
                        gap_pts = seg["points"]
                        if is_cw:
                            gap_pts = list(reversed(gap_pts))

                        geometries = []
                        total_length = 0.0
                        for i in range(len(gap_pts) - 1):
                            x1, y1 = gap_pts[i]
                            x2, y2 = gap_pts[i + 1]
                            dx = x2 - x1
                            dy = y2 - y1
                            length = math.hypot(dx, dy)
                            if length < 1e-3:
                                continue
                            hdg = math.atan2(dy, dx)
                            geometries.append(Geometry(s=total_length, x=x1, y=y1, hdg=hdg, length=length, type=Line()))
                            total_length += length

                        if total_length > 0:
                            road_id = str(next_road_id)
                            next_road_id += 1

                            center_lane = Lane(id=0, type="none", level="false", widths=[], road_marks=[])
                            lane_section = LaneSection(s=0.0, left=[], center=[center_lane], right=[])

                            boundary_road = Road(
                                id=road_id,
                                length=total_length,
                                junction_id="-1",
                                surface="none",
                                geometries=geometries,
                                elevation_profile=constant_elevation_profile(junction_plane),
                                lane_sections=[lane_section],
                                predecessor=None,
                                successor=None,
                            )
                            xodr.roads[road_id] = boundary_road
                            junction.boundary.segments.append(
                                JunctionBoundarySegment(
                                    type="lane", road_id=road_id, boundary_lane="0", s_start="begin", s_end="end"
                                )
                            )

        lane_connections = graph.get_junction_group_lane_connections(junction_index)

        for in_e, out_e, in_lane_id, out_lane_id in lane_connections:
            in_e_key = (in_e[0], in_e[1], in_e[2])
            out_e_key = (out_e[0], out_e[1], out_e[2])
            if in_e_key not in edge_to_road or out_e_key not in edge_to_road:
                continue
            in_road, in_is_forward = edge_to_road[in_e_key]
            out_road, out_is_forward = edge_to_road[out_e_key]

            side_in = LaneSide.RIGHT if in_is_forward else LaneSide.LEFT
            in_ls = in_road.lane_sections[-1] if in_is_forward else in_road.lane_sections[0]
            s_off_in = in_road.length - in_ls.s if in_is_forward else 0.0
            in_lanes = in_ls.right if in_is_forward else in_ls.left

            in_width = 3.5
            in_offset = 0.0
            if in_lanes and in_lane_id < len(in_lanes):
                in_width = in_lanes[in_lane_id].width_at(s_off_in)
                in_offset = in_ls.total_width_at(s_off_in, side_in, in_lane_id)
            if side_in == LaneSide.RIGHT:
                in_offset = -in_offset

            side_out = LaneSide.RIGHT if out_is_forward else LaneSide.LEFT
            out_ls = out_road.lane_sections[0] if out_is_forward else out_road.lane_sections[-1]
            s_off_out = 0.0 if out_is_forward else (out_road.length - out_ls.s)
            out_lanes = out_ls.right if out_is_forward else out_ls.left

            out_width = 3.5
            out_offset = 0.0
            if out_lanes and out_lane_id < len(out_lanes):
                out_width = out_lanes[out_lane_id].width_at(s_off_out)
                out_offset = out_ls.total_width_at(s_off_out, side_out, out_lane_id)
            if side_out == LaneSide.RIGHT:
                out_offset = -out_offset

            if in_is_forward:
                x_start, y_start = in_road.point_at_offset(in_road.length, in_offset)
                _, _, h_in = in_road.position_hdg_at(in_road.length)
                in_cp = "end"
            else:
                x_start, y_start = in_road.point_at_offset(0.0, in_offset)
                _, _, h_in = in_road.position_hdg_at(0.0)
                h_in += math.pi
                in_cp = "start"

            if out_is_forward:
                x_end, y_end = out_road.point_at_offset(0.0, out_offset)
                _, _, h_out = out_road.position_hdg_at(0.0)
                out_cp = "start"
            else:
                x_end, y_end = out_road.point_at_offset(out_road.length, out_offset)
                _, _, h_out = out_road.position_hdg_at(out_road.length)
                h_out += math.pi
                out_cp = "end"

            p_in_prev = (x_start - math.cos(h_in), y_start - math.sin(h_in))
            p_in = (x_start, y_start)
            p_out = (x_end, y_end)
            p_out_next = (x_end + math.cos(h_out), y_end + math.sin(h_out))

            conn_geom = create_smooth_geometry(p_in_prev, p_in, p_out, p_out_next)
            length = conn_geom.length
            conn_road_id = str(next_road_id)
            next_road_id += 1

            in_od_id = -(in_lane_id + 1) if in_is_forward else (in_lane_id + 1)
            real_out_od_id = -(out_lane_id + 1) if out_is_forward else (out_lane_id + 1)

            conn_lane_id = -1
            width_b = (out_width - in_width) / max(length, 1e-3)
            lane_link = LaneLink(predecessor_id=in_od_id, successor_id=real_out_od_id)
            conn_lane = Lane(
                id=conn_lane_id,
                type="driving",
                widths=[LaneWidth(s_offset=0.0, a=in_width, b=width_b, c=0, d=0)],
                link=lane_link,
            )

            center_lane = Lane(id=0, type="none", level="false", widths=[], road_marks=[])
            if (is_split_junction or is_lane_transition_junction or is_merge_junction) and (
                in_lane_id != 0 or out_lane_id != 0
            ):
                center_lane.road_marks.append(
                    LaneRoadMark(
                        s_offset=0.0,
                        type="broken",
                        width=0.12,
                    )
                )
            elif is_lane_transition_junction and (in_lane_id == 0 and out_lane_id == 0):
                center_lane.road_marks.append(
                    LaneRoadMark(
                        s_offset=0.0,
                        type="solid",
                        width=0.12,
                    )
                )

            lane_section = LaneSection(s=0.0, right=[conn_lane], center=[center_lane])

            connecting_road = Road(
                id=conn_road_id,
                length=length,
                junction_id=junction_id,
                surface=junction_surface,
                geometries=[conn_geom],
                elevation_profile=constant_elevation_profile(junction_plane),
                lane_sections=[lane_section],
                predecessor=RoadLink(element_type="road", element_id=in_road.id, contact_point=in_cp),
                successor=RoadLink(element_type="road", element_id=out_road.id, contact_point=out_cp),
            )
            xodr.roads[conn_road_id] = connecting_road

            if in_is_forward:
                in_road.successor = RoadLink(element_type="junction", element_id=junction_id)
            else:
                in_road.predecessor = RoadLink(element_type="junction", element_id=junction_id)
            if out_is_forward:
                out_road.predecessor = RoadLink(element_type="junction", element_id=junction_id)
            else:
                out_road.successor = RoadLink(element_type="junction", element_id=junction_id)

            junction.connections.append(
                JunctionConnection(
                    id=str(len(junction.connections)),
                    incoming_road=in_road.id,
                    connecting_road=conn_road_id,
                    contact_point="start",
                    lane_links=[JunctionLaneLink(from_id=in_od_id, to_id=conn_lane_id)],
                )
            )

    next_road_id, next_junction_id = _add_dead_end_uturn_caps(
        xodr,
        next_road_id=next_road_id,
        next_junction_id=next_junction_id,
    )

    return xodr
