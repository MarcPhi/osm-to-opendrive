import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import osmium
from geopy.distance import geodesic
from osmium import osm

from osm_to_opendrive.graph.height_provider import (
    HeightProvider,
    HighwayWayInfo,
    LayerTagHeightProvider,
)
from osm_to_opendrive.graph.pedestrian_crossings import (
    collect_pedestrian_crossing_node,
    map_pedestrian_crossings_to_edges,
)
from osm_to_opendrive.graph.traffic_signals import (
    build_directional_signal_specs,
    build_signals_from_specs,
    collect_traffic_light_node,
)
from osm_to_opendrive.graph.traffic_signs import (
    append_way_end_sign_specs,
    collect_traffic_sign_node,
    get_way_sign_codes,
    map_node_signs_to_edges,
)
from osm_to_opendrive.helper import geometry
from osm_to_opendrive.helper.osm_helper import HIGHWAY_DEFAULTS, TurnDirection, get_lane_info
from osm_to_opendrive.helper.polyline import Polyline, intersect_rays
from osm_to_opendrive.helper.projector import Projector

logger = logging.getLogger(__name__)

CONNECT_ALL_JUNCTION_LANES = True


def sort_polylines_around_circle(polylines, center, radius=30.0):
    cx, cy = center

    def get_projection_angle(item):
        polyline, _, is_incoming = item
        pts = polyline[::-1] if is_incoming else polyline

        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            a = dx**2 + dy**2
            if a < 1e-9:
                continue

            b = 2 * (dx * (p1[0] - cx) + dy * (p1[1] - cy))
            c = (p1[0] - cx) ** 2 + (p1[1] - cy) ** 2 - radius**2

            discriminant = b**2 - 4 * a * c
            if discriminant >= 0:
                t1 = (-b - math.sqrt(discriminant)) / (2 * a)
                t2 = (-b + math.sqrt(discriminant)) / (2 * a)

                valid_ts = [t for t in [t1, t2] if 0 <= t <= 1]
                if valid_ts:
                    t = min(valid_ts)
                    return math.atan2(p1[1] + t * dy - cy, p1[0] + t * dx - cx)

        p_far = pts[-1]
        return math.atan2(p_far[1] - cy, p_far[0] - cx)

    return sorted(polylines, key=get_projection_angle)


def sort_edges_around_circle(in_edges, out_edges, center, radius=30.0) -> list[tuple[tuple, bool]]:
    edges = []  # (edge, is_incoming)
    for edge in in_edges:
        edges.append((edge, True))
    for edge in out_edges:
        edges.append((edge, False))

    cx, cy = center

    def get_projection_angle(edge_data):
        edge, is_incoming = edge_data
        polyline = edge[3]["center_polyline"]

        pts = polyline[::-1] if is_incoming else polyline
        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            a = dx**2 + dy**2
            if a < 1e-9:
                continue

            b = 2 * (dx * (p1[0] - cx) + dy * (p1[1] - cy))
            c = (p1[0] - cx) ** 2 + (p1[1] - cy) ** 2 - radius**2

            discriminant = b**2 - 4 * a * c
            if discriminant >= 0:
                t1 = (-b - math.sqrt(discriminant)) / (2 * a)
                t2 = (-b + math.sqrt(discriminant)) / (2 * a)

                valid_ts = [t for t in [t1, t2] if 0 <= t <= 1]
                if valid_ts:
                    t = min(valid_ts)
                    return math.atan2(p1[1] + t * dy - cy, p1[0] + t * dx - cx)

        p_far = pts[-1]
        return math.atan2(p_far[1] - cy, p_far[0] - cx)

    return sorted(edges, key=get_projection_angle)


@dataclass
class Restriction:
    from_way: int = -1
    to_way: int = -1
    via_node: int | None = None
    via_way: int | None = None
    restriction_type: str = ""


@dataclass
class JunctionGroup:
    node_ids: set[int]
    traffic_light: bool = False
    shape: list[tuple[float, float]] = None
    safe_radius: float = 0.0


class RoadGraph(nx.MultiDiGraph):
    def __init__(self, osm_file: str, height_provider: HeightProvider | None = None, remove_dead_ends: bool = False):
        super().__init__()

        self.restrictions: dict[int, Restriction] = {}  # from_way_id -> Restriction
        self.junction_groups: list[JunctionGroup] = []
        self.node_coords: dict[int, tuple[float, float]] = {}  # node_id -> (lat, lon)
        self.node_xy: dict[int, tuple[float, float]] = {}  # node_id -> (x, y)

        self.height_provider = height_provider or LayerTagHeightProvider()
        self.bridge_heights: dict[int, float] = {}
        self.remove_dead_ends_flag = remove_dead_ends
        self._build_graph(osm_file)

    def get_bridge_heights(self) -> dict[int, float]:
        return self.bridge_heights

    def _build_graph(self, osm_file: str):
        # 1
        temp_g = nx.MultiDiGraph()

        traffic_light_nodes: dict[int, dict] = {}
        traffic_sign_nodes: dict[int, dict] = {}
        pedestrian_crossing_nodes: dict[int, dict] = {}
        # street_parking_features: dict[str, dict] = {}
        way_geometries: dict[int, list[tuple[float, float]]] = {}

        def process_node(node: osm.Node):
            collect_traffic_light_node(node, traffic_light_nodes)
            collect_traffic_sign_node(node, traffic_sign_nodes)
            collect_pedestrian_crossing_node(node, pedestrian_crossing_nodes)

        way_infos: dict[int, HighwayWayInfo] = {}

        def process_way(way: osm.Way):
            nodes = list(way.nodes)
            if len(nodes) >= 2:
                way_geom = [(node.lat, node.lon) for node in nodes]
                way_geometries[way.id] = way_geom
                # collect_street_parking_way(way, street_parking_features, way_geom)

            h_type = way.tags.get("highway")
            if h_type not in HIGHWAY_DEFAULTS:
                return
            if len(nodes) < 2:
                return

            lane_info = get_lane_info(way)
            way_infos[way.id] = HighwayWayInfo(
                id=way.id,
                node_ids=[n.ref for n in nodes],
                tags=dict(way.tags),
            )

            way_sign_forward, way_sign_backward = get_way_sign_codes(way)

            for i in range(len(nodes) - 1):
                from_node = nodes[i]
                to_node = nodes[i + 1]

                self.node_coords[from_node.ref] = (from_node.lat, from_node.lon)
                self.node_coords[to_node.ref] = (to_node.lat, to_node.lon)

                forward_signal_specs, backward_signal_specs = build_directional_signal_specs(
                    from_node.ref,
                    to_node.ref,
                    traffic_light_nodes,
                )

                append_way_end_sign_specs(
                    forward_signal_specs,
                    backward_signal_specs,
                    way_sign_forward,
                    way_sign_backward,
                    segment_index=i,
                    last_segment_index=len(nodes) - 2,
                    from_node_id=from_node.ref,
                    to_node_id=to_node.ref,
                )

                length = geodesic((from_node.lat, from_node.lon), (to_node.lat, to_node.lon)).meters
                surface = str(way.tags.get("surface", "asphalt") or "asphalt")
                if len(lane_info.forward_lanes) > 0:
                    temp_g.add_edge(
                        from_node.ref,
                        to_node.ref,
                        way_id=way.id,
                        lane_types=lane_info.forward_lanes,
                        maxspeed=lane_info.forward_maxspeed,
                        length=length,
                        lane_widths=lane_info.forward_widths,
                        turns=lane_info.forward_turns,
                        placement=lane_info.placement_forward or lane_info.placement,
                        left_outer_offset=lane_info.forward_left_outer_offset,
                        right_outer_offset=lane_info.forward_right_outer_offset,
                        signal_specs=forward_signal_specs,
                        roundabout=lane_info.roundabout,
                        surface=surface,
                    )
                if len(lane_info.backward_lanes) > 0:
                    temp_g.add_edge(
                        to_node.ref,
                        from_node.ref,
                        way_id=way.id,
                        lane_types=lane_info.backward_lanes,
                        maxspeed=lane_info.backward_maxspeed,
                        length=length,
                        lane_widths=lane_info.backward_widths,
                        turns=lane_info.backward_turns,
                        placement=lane_info.placement_backward or lane_info.placement,
                        left_outer_offset=lane_info.backward_left_outer_offset,
                        right_outer_offset=lane_info.backward_right_outer_offset,
                        signal_specs=backward_signal_specs,
                        roundabout=lane_info.roundabout,
                        surface=surface,
                    )

        def process_relation(rel: osm.Relation):
            # collect_street_parking_relation(rel, street_parking_features, way_geometries)
            if rel.tags.get("type") == "restriction" and "restriction" in rel.tags:
                restriction = Restriction(restriction_type=rel.tags["restriction"])
                for member in rel.members:
                    if member.role == "from" and member.type == "w":
                        restriction.from_way = member.ref
                    elif member.role == "to" and member.type == "w":
                        restriction.to_way = member.ref
                    elif member.role == "via":
                        if member.type == "n":
                            restriction.via_node = member.ref
                        elif member.type == "w":
                            restriction.via_way = member.ref
                self.restrictions[restriction.from_way] = restriction

        for o in osmium.FileProcessor(osm_file).with_locations():
            if o.is_node():
                process_node(o)
            if o.is_way():
                process_way(o)
            if o.is_relation():
                process_relation(o)

        lats = [lat for lat, _ in self.node_coords.values()]
        lons = [lon for _, lon in self.node_coords.values()]
        center_lat = (min(lats) + max(lats)) / 2.0
        center_lon = (min(lons) + max(lons)) / 2.0
        self.projector = Projector(center_lat, center_lon)
        self.node_xy = {node_id: self.projector.project(lat, lon) for node_id, (lat, lon) in self.node_coords.items()}

        way_heights = self.height_provider.build_way_heights(way_infos, self.node_xy)
        for way_id, way_info in way_infos.items():
            bridge = way_info.tags.get("bridge")
            if bridge and bridge.lower() not in ("no", "false", "0"):
                height_m, _ = way_heights.get(way_id, (0.0, False))
                self.bridge_heights[way_id] = float(height_m)

        for _, _, _, edge_data in temp_g.edges(keys=True, data=True):
            way_id = edge_data.get("way_id")
            height_m, is_fixed = way_heights.get(way_id, (0.0, False))
            edge_data["height"] = float(height_m)
            edge_data["height_fixed"] = bool(is_fixed)

            way_info = way_infos.get(way_id)
            if way_info:
                edge_data["bridge"] = way_info.tags.get("bridge")
                edge_data["tunnel"] = way_info.tags.get("tunnel")

        for _, _, _, edge_data in temp_g.edges(keys=True, data=True):
            signal_specs: list[dict] = edge_data.get("signal_specs", [])
            edge_data["signals"] = build_signals_from_specs(signal_specs, self.node_xy)

        self._remove_isolated_components(temp_g)

        if self.remove_dead_ends_flag:
            self._remove_dead_ends(temp_g)

        # 2
        def is_pass_through(n):
            in_edges = list(temp_g.in_edges(n))
            out_edges = list(temp_g.out_edges(n))

            if len(in_edges) == 1 and len(out_edges) == 1:
                return in_edges[0][0] != out_edges[0][1]

            if len(in_edges) == 2 and len(out_edges) == 2:
                in_nodes = {u for u, v in in_edges}
                out_nodes = {v for u, v in out_edges}
                if in_nodes != out_nodes or len(in_nodes) != 2:
                    return False

                for in_u, _ in in_edges:
                    forward_out = [e for e in out_edges if e[1] != in_u]
                    if len(forward_out) != 1:
                        return False
                return True

            return False

        def is_lane_count_transition_node(n):
            in_edges = list(temp_g.in_edges(n))
            out_edges = list(temp_g.out_edges(n))

            def edge_lanes(e):
                u, v = e
                data = temp_g.get_edge_data(u, v)
                if not data:
                    return None
                first_key = next(iter(data))
                return tuple(data[first_key].get("lane_types", []))

            if len(in_edges) != 1 or len(out_edges) != 1:
                # Two-way pass-through topology: check each direction against
                # its non-backtracking continuation and flag mismatches.
                if len(in_edges) == 2 and len(out_edges) == 2:
                    in_nodes = {u for u, _ in in_edges}
                    out_nodes = {v for _, v in out_edges}
                    if in_nodes != out_nodes or len(in_nodes) != 2:
                        return False
                    for in_u, _ in in_edges:
                        forward_out = [e for e in out_edges if e[1] != in_u]
                        if len(forward_out) != 1:
                            return False
                        if edge_lanes((in_u, n)) != edge_lanes(forward_out[0]):
                            return True
                return False

            # One-way pass-through topology.
            # Ignore U-turn-only loops.
            if in_edges[0][0] == out_edges[0][1]:
                return False
            return edge_lanes(in_edges[0]) != edge_lanes(out_edges[0])

        junctions = set()
        for n in temp_g.nodes():
            if not is_pass_through(n):
                junctions.add(n)
        lane_transition_nodes = {n for n in junctions if is_lane_count_transition_node(n)}

        # edge cases: fully isolated circular tracks with no intersections
        # for comp in nx.weakly_connected_components(temp_g):
        #     if not any(n in junctions for n in comp):
        #         junctions.add(next(iter(comp)))

        # 3 condense graph between junctions
        for start_j in junctions:
            for _, next_node, key, edge_data in temp_g.out_edges(start_j, keys=True, data=True):
                current_node = next_node
                prev_node = start_j

                path_nodes = [start_j, current_node]
                way_ids = [edge_data["way_id"]]
                lane_types = [edge_data["lane_types"]]
                maxspeeds = [edge_data.get("maxspeed", 50)]
                lane_widths = [edge_data.get("lane_widths", [])]
                heights = [edge_data.get("height", 0.0)]
                heights_fixed = [bool(edge_data.get("height_fixed", False))]
                left_outer_offsets = [edge_data.get("left_outer_offset", 0.0)]
                right_outer_offsets = [edge_data.get("right_outer_offset", 0.0)]
                total_length = edge_data.get("length", 0.0)
                turns = [edge_data["turns"]] if edge_data.get("turns") is not None else [None]
                signals = list(edge_data.get("signals", []))
                surfaces = [str(edge_data.get("surface", "asphalt") or "asphalt")]
                is_roundabout = edge_data["roundabout"]

                bridges = []
                tunnels = []
                if edge_data.get("bridge"):
                    bridges.append({"s": 0.0, "len": edge_data["length"], "type": edge_data["bridge"]})
                if edge_data.get("tunnel"):
                    tunnels.append({"s": 0.0, "len": edge_data["length"], "type": edge_data["tunnel"]})

                while current_node not in junctions:
                    out_edges = list(temp_g.out_edges(current_node, keys=True, data=True))

                    forward_edges = [e for e in out_edges if e[1] != prev_node]

                    if not forward_edges:
                        break

                    next_e = forward_edges[0]
                    next_node = next_e[1]
                    path_nodes.append(next_node)

                    next_way_id = next_e[3]["way_id"]
                    if next_way_id != way_ids[-1]:
                        way_ids.append(next_way_id)

                    lane_types.append(next_e[3]["lane_types"])
                    maxspeeds.append(next_e[3].get("maxspeed", maxspeeds[-1]))
                    lane_widths.append(next_e[3].get("lane_widths", lane_widths[-1]))
                    heights.append(float(next_e[3].get("height", heights[-1])))
                    heights_fixed.append(
                        bool(
                            next_e[3].get(
                                "height_fixed",
                                heights_fixed[-1] if heights_fixed else False,
                            )
                        )
                    )

                    next_len = next_e[3].get("length", 0.0)
                    if next_e[3].get("bridge"):
                        bridges.append({"s": total_length, "len": next_len, "type": next_e[3]["bridge"]})
                    if next_e[3].get("tunnel"):
                        tunnels.append({"s": total_length, "len": next_len, "type": next_e[3]["tunnel"]})

                    total_length += next_len
                    turns.append(next_e[3].get("turns", None))
                    left_outer_offsets.append(next_e[3].get("left_outer_offset", left_outer_offsets[-1]))
                    right_outer_offsets.append(next_e[3].get("right_outer_offset", right_outer_offsets[-1]))
                    signals.extend(next_e[3].get("signals", []))
                    surfaces.append(str(next_e[3].get("surface", surfaces[-1] if surfaces else "asphalt") or "asphalt"))

                    prev_node = current_node
                    current_node = next_node

                center_polyline = Polyline([self.node_xy[n] for n in path_nodes])
                left_outer_polyline = center_polyline.offset_polyline_variable(left_outer_offsets)
                right_outer_polyline = center_polyline.offset_polyline_variable(right_outer_offsets)

                self.add_edge(
                    start_j,
                    current_node,
                    node_ids=path_nodes,
                    way_ids=way_ids,
                    lane_types=lane_types,
                    maxspeeds=maxspeeds,
                    lane_widths=lane_widths,
                    heights=heights,
                    heights_fixed=heights_fixed,
                    length=total_length,
                    turns=turns,
                    signals=signals,
                    left_outer_offsets=left_outer_offsets,
                    right_outer_offsets=right_outer_offsets,
                    center_polyline=center_polyline,
                    left_outer_polyline=left_outer_polyline,
                    right_outer_polyline=right_outer_polyline,
                    roundabout=is_roundabout,
                    surface=max(set(surfaces), key=surfaces.count) if surfaces else "asphalt",
                    bridges=bridges,
                    tunnels=tunnels,
                )

                edge_out = self.get_edge_data(start_j, current_node)
                trim = lane_widths[0][0] if lane_widths[0] else 3.5
                if edge_out:
                    edge_key = next(reversed(edge_out))
                    out_data = edge_out[edge_key]
                    if start_j in lane_transition_nodes:
                        out_data["start_trim"] = max(out_data.get("start_trim", 0.0), trim)
                    if current_node in lane_transition_nodes:
                        out_data["end_trim"] = max(out_data.get("end_trim", 0.0), trim)

                    # Keep two-way edge trims consistent even when the converter
                    # later picks only one direction for road creation.
                    opp = self.get_opposite_edge((start_j, current_node, edge_key, out_data))
                    if opp is not None:
                        _, _, _, opp_data = opp
                        s_trim = out_data.get("start_trim", 0.0)
                        e_trim = out_data.get("end_trim", 0.0)
                        opp_data["end_trim"] = max(opp_data.get("end_trim", 0.0), s_trim)
                        opp_data["start_trim"] = max(opp_data.get("start_trim", 0.0), e_trim)

                if is_roundabout:
                    self.nodes[start_j]["on_roundabout"] = True
                    self.nodes[current_node]["on_roundabout"] = True

        node_to_edge_map = defaultdict(list)
        for u, v, k, data in self.edges(keys=True, data=True):
            for node_id in data.get("node_ids", []):
                node_to_edge_map[node_id].append((u, v, k, data))

        map_node_signs_to_edges(traffic_sign_nodes, self.projector, self.iter_edge_pairs, node_to_edge_map)
        map_pedestrian_crossings_to_edges(pedestrian_crossing_nodes, self.projector, node_to_edge_map)
        # map_street_parking_to_edges(street_parking_features, self.projector, self.iter_edge_pairs)

        self._build_junction_groups(junctions, lane_transition_nodes)

    def is_dual_carriageway(self, u: int, v: int) -> bool:
        def get_incoming_headings(node, neighbor_to_exclude):
            headings = []
            for u_in, _, _, d in self.in_edges(node, keys=True, data=True):
                if u_in == neighbor_to_exclude:
                    continue
                poly = d["center_polyline"]
                pos = max(0.0, poly.length() - 10.0)
                _, tangent = poly.interpolate(pos)
                headings.append(tangent)
            for _, v_out, _, d in self.out_edges(node, keys=True, data=True):
                if v_out == neighbor_to_exclude:
                    continue
                poly = d["center_polyline"]
                pos = min(poly.length(), 10.0)
                _, tangent = poly.interpolate(pos)
                headings.append(-tangent)
            return headings

        h_u = get_incoming_headings(u, v)
        h_v = get_incoming_headings(v, u)

        p1 = np.array(self.node_xy[u])
        p2 = np.array(self.node_xy[v])
        dist = np.linalg.norm(p2 - p1)
        if dist < 1e-9:
            return False
        heading = (p2 - p1) / dist

        for head_u in h_u:
            for head_v in h_v:
                if np.dot(head_u, head_v) < -0.9 and abs(np.dot(head_u, heading)) < 0.5:
                    return True
        return False

    def _build_junction_groups(
        self, junctions: set[int], lane_transition_nodes: set[int] | None = None
    ) -> list[set[int]]:
        if lane_transition_nodes is None:
            lane_transition_nodes = set()
        j_graph = nx.Graph()
        j_graph.add_nodes_from(junctions)

        for u, v, data in self.edges(data=True):
            if u in lane_transition_nodes or v in lane_transition_nodes:
                continue
            if self.is_merge_junction({u}) or self.is_merge_junction({v}):
                continue
            if self.is_split_junction({u}) or self.is_split_junction({v}):
                continue

            if u in junctions and v in junctions:
                merge_threshold = 15.0

                if self.is_dual_carriageway(u, v):
                    merge_threshold = 36.0  # dual carriageways

                if (
                    data.get("length") < merge_threshold
                    and not self.nodes[u].get("on_roundabout")
                    and not self.nodes[v].get("on_roundabout")
                ):
                    j_graph.add_edge(u, v, length=data["length"])

        for merge_j in junctions:
            if merge_j in lane_transition_nodes:
                continue
            if self.is_merge_junction({merge_j}):
                in_edges, _, _ = self.get_group_edges({merge_j})
                if len(in_edges) == 2:
                    u1 = in_edges[0][0]
                    u2 = in_edges[1][0]
                    if u1 in j_graph and u2 in j_graph and nx.has_path(j_graph, u1, u2):
                        len1 = in_edges[0][3].get("length", float("inf"))
                        len2 = in_edges[1][3].get("length", float("inf"))
                        if len1 < 26.0 and len2 < 26.0:
                            j_graph.add_edge(u1, merge_j, length=len1)
                            j_graph.add_edge(u2, merge_j, length=len2)

        for node_ids in nx.connected_components(j_graph):
            junction_center = sum(np.array(self.node_xy[node]) for node in node_ids) / len(node_ids)
            safe_radius = max(np.linalg.norm(np.array(self.node_xy[node]) - junction_center) for node in node_ids)
            junction_group = JunctionGroup(node_ids=node_ids, safe_radius=safe_radius)
            self.junction_groups.append(junction_group)

        self._populate_edge_trims()

    def _populate_edge_trims(self):
        for group_id in range(len(self.junction_groups)):
            if self.is_lane_transition_junction(self.junction_groups[group_id].node_ids):
                continue

            if self.is_split_junction(self.junction_groups[group_id].node_ids):
                self._process_split_junction(group_id)
                continue

            if self.is_merge_junction(self.junction_groups[group_id].node_ids):
                self._process_merge_junction(group_id)
                continue

            self.junction_groups[group_id].shape = self.get_junction_shape(group_id)

        # Cap trims to ensure roads are not trimmed to death
        for u, v, k, data in self.edges(keys=True, data=True):
            start_trim = data.get("start_trim", 0.0)
            end_trim = data.get("end_trim", 0.0)
            if start_trim + end_trim > 0:
                left_poly = data["left_outer_polyline"]
                poly_len = left_poly.length()
                if start_trim + end_trim >= poly_len:
                    # Ensure at least 0.5m remains, or if edge is shorter, don't trim at all
                    if poly_len > 0.5:
                        scale = (poly_len - 0.5) / (start_trim + end_trim)
                        data["start_trim"] = start_trim * scale
                        data["end_trim"] = end_trim * scale
                    else:
                        data["start_trim"] = 0.0
                        data["end_trim"] = 0.0

    def _process_split_junction(self, group_id: int):
        in_edges, out_edges, _ = self.get_group_edges(self.junction_groups[group_id].node_ids)

        # paired_in = None
        # paired_out = None
        unpaired_in = None
        unpaired_out = None

        for in_e in in_edges:
            opp = self.get_opposite_edge(in_e)
            if opp in out_edges:
                pass
                # paired_in = in_e
                # paired_out = opp
            else:
                unpaired_in = in_e

        for out_e in out_edges:
            if self.get_opposite_edge(out_e) not in in_edges:
                unpaired_out = out_e

        unpaired_in_seg = unpaired_in[3]["center_polyline"][-2:]
        unpaired_out_seg = unpaired_out[3]["center_polyline"][:2]

        unpaired_in[3]["end_trim"] = Polyline(unpaired_in_seg).length()
        unpaired_out[3]["start_trim"] = Polyline(unpaired_out_seg).length()

    def _process_merge_junction(self, group_id: int):
        in_edges, out_edges, _ = self.get_group_edges(self.junction_groups[group_id].node_ids)
        sorted_edges = sort_edges_around_circle(in_edges, out_edges, out_edges[0][3]["center_polyline"][0], 30)

        if len(in_edges) == 2 and len(out_edges) == 1:
            merging_edge = sorted_edges[2][0] if sorted_edges[0][0] == out_edges[0] else sorted_edges[1][0]
            seg = merging_edge[3]["center_polyline"][-2:]
            trim = Polyline(seg).length()
            # seg1 = in_edges[0][3]["center_polyline"][-2:]
            # seg2 = in_edges[1][3]["center_polyline"][-2:]
            # trim = min(max(Polyline(seg2).length(), Polyline(seg1).length()), 30)
            in_edges[0][3]["end_trim"] = trim
            in_edges[1][3]["end_trim"] = trim

        elif len(in_edges) == 1 and len(out_edges) == 2:
            leaving_edge = sorted_edges[1][0] if sorted_edges[0][0] == in_edges[0] else sorted_edges[2][0]
            seg = leaving_edge[3]["center_polyline"][:2]
            trim = Polyline(seg).length()
            # seg1 = out_edges[0][3]["center_polyline"][:2]
            # seg2 = out_edges[1][3]["center_polyline"][:2]
            # trim = min(max(Polyline(seg2).length(), Polyline(seg1).length()), 30)
            out_edges[0][3]["start_trim"] = trim
            out_edges[1][3]["start_trim"] = trim

    def get_opposite_edge(self, edge: tuple, strict: bool = True) -> tuple | None:
        u, v, k, data = edge
        for out_e in self.out_edges(v, keys=True, data=True):
            out_u, out_v, out_k, out_data = out_e
            if out_v != u:
                continue
            if data.get("node_ids") == out_data.get("node_ids", [])[::-1]:
                return out_e

        if not strict:
            for out_e in self.out_edges(v, keys=True, data=True):
                out_u, out_v, out_k, out_data = out_e
                if out_v != u:
                    continue
                return out_e

        return None

    def iter_edge_pairs(self):
        visited: set[tuple[int, int, int]] = set()
        for edge in self.edges(keys=True, data=True):
            u, v, k, _ = edge
            edge_key = (u, v, k)
            if edge_key in visited:
                continue

            opp = self.get_opposite_edge(edge)
            visited.add(edge_key)
            if opp is not None:
                visited.add((opp[0], opp[1], opp[2]))

            yield edge, opp

    def is_merge_junction(self, node_ids: set[int], angle_threshold_deg: float = 35.0) -> bool:
        for node in node_ids:
            if self.nodes[node].get("on_roundabout"):
                return False

        in_edges, out_edges, _ = self.get_group_edges(node_ids)

        if not ((len(in_edges) == 1 and len(out_edges) == 2) or (len(in_edges) == 2 and len(out_edges) == 1)):
            return False

        def node_angle(n1, n2):
            p1, p2 = self.node_coords[n1], self.node_coords[n2]
            return math.atan2(p2[0] - p1[0], p2[1] - p1[1])

        def angle_diff(a1, a2):
            diff = (a2 - a1) % (2 * math.pi)
            if diff > math.pi:
                diff -= 2 * math.pi
            return abs(diff)

        threshold_rad = math.radians(angle_threshold_deg)

        if len(in_edges) == 1 and len(out_edges) == 2:
            in_angle = node_angle(in_edges[0][3]["node_ids"][-2], in_edges[0][3]["node_ids"][-1])
            out1_angle = node_angle(out_edges[0][3]["node_ids"][0], out_edges[0][3]["node_ids"][1])
            out2_angle = node_angle(out_edges[1][3]["node_ids"][0], out_edges[1][3]["node_ids"][1])

            if angle_diff(in_angle, out1_angle) > threshold_rad or angle_diff(in_angle, out2_angle) > threshold_rad:
                return False

        if len(in_edges) == 2 and len(out_edges) == 1:
            out_angle = node_angle(out_edges[0][3]["node_ids"][0], out_edges[0][3]["node_ids"][1])
            in1_angle = node_angle(in_edges[0][3]["node_ids"][-2], in_edges[0][3]["node_ids"][-1])
            in2_angle = node_angle(in_edges[1][3]["node_ids"][-2], in_edges[1][3]["node_ids"][-1])

            if angle_diff(in1_angle, out_angle) > threshold_rad or angle_diff(in2_angle, out_angle) > threshold_rad:
                return False

        return True

    def is_split_junction(self, node_ids: set[int], angle_threshold_deg: float = 25.0) -> bool:
        in_edges, out_edges, _ = self.get_group_edges(node_ids)

        if len(in_edges) != 2 or len(out_edges) != 2:
            return False

        paired_in = None
        paired_out = None
        unpaired_in = None
        unpaired_out = None

        for in_e in in_edges:
            opp = self.get_opposite_edge(in_e)
            if opp in out_edges:
                paired_in = in_e
                paired_out = opp
            else:
                unpaired_in = in_e

        for out_e in out_edges:
            if self.get_opposite_edge(out_e) not in in_edges:
                unpaired_out = out_e

        if not paired_in or not unpaired_in or not unpaired_out:
            return False

        unpaired_in_seg = unpaired_in[3]["center_polyline"][-3:-1]
        paired_out_seg = paired_out[3]["center_polyline"][:2]

        paired_in_seg = paired_in[3]["center_polyline"][-2:]
        unpaired_out_seg = unpaired_out[3]["center_polyline"][1:3]

        if len(paired_in_seg) < 2 or len(unpaired_in_seg) < 2 or len(paired_out_seg) < 2 or len(unpaired_out_seg) < 2:
            return False

        angle1 = geometry.get_angle(unpaired_in_seg, paired_out_seg)
        angle2 = geometry.get_angle(paired_in_seg, unpaired_out_seg)

        threshold_rad = math.radians(angle_threshold_deg)

        return abs(angle1) <= threshold_rad and abs(angle2) <= threshold_rad

    def get_junction_group_connections(self, group_id: int) -> list[tuple]:
        group_nodes = list(self.junction_groups)[group_id].node_ids

        in_edges = []
        ways = set()
        for u, v, k, d in self.in_edges(group_nodes, data=True, keys=True):
            if u not in group_nodes:
                in_edges.append((u, v, k, d))
                ways.add(d["way_ids"][-1])
        out_edges = []
        for u, v, k, d in self.out_edges(group_nodes, data=True, keys=True):
            if v not in group_nodes:
                out_edges.append((u, v, k, d))
                ways.add(d["way_ids"][0])

        connections = []
        for in_e in in_edges:
            for out_e in out_edges:
                if in_e[0] == out_e[1]:
                    continue

                from_way = in_e[3]["way_ids"][-1]
                to_way = out_e[3]["way_ids"][0]

                restriction = self.restrictions.get(from_way)
                forbidden = False

                if (
                    restriction is not None
                    and restriction.to_way in ways
                    and (
                        restriction.restriction_type.startswith("no_")
                        and restriction.to_way == to_way
                        or restriction.restriction_type.startswith("only_")
                        and restriction.to_way != to_way
                    )
                ):
                    forbidden = True

                if not forbidden:
                    connections.append((in_e, out_e))

        return connections

    def _map_lane_indices_by_type(
        self, in_edge, out_edge, in_subset=None, out_subset=None, dr=None
    ) -> list[tuple[int, int]]:
        in_types = in_edge[3].get("lane_types", [[]])[-1]
        out_types = out_edge[3].get("lane_types", [[]])[0]
        in_subset = in_subset if in_subset is not None else list(range(len(in_types)))
        out_subset = out_subset if out_subset is not None else list(range(len(out_types)))

        conns = set()
        for lt in set(in_types).intersection(out_types):
            if str(lt) == "parking":
                continue
            in_indices = [i for i in in_subset if in_types[i] == lt]
            out_indices = [j for j in out_subset if out_types[j] == lt]

            if not in_indices or not out_indices:
                continue

            n_in = len(in_indices)
            n_out = len(out_indices)

            is_left = dr and ("left" in dr.value or dr == TurnDirection.REVERSE)
            is_right = dr and "right" in dr.value

            if CONNECT_ALL_JUNCTION_LANES:
                for i in range(n_in):
                    if is_left:
                        out_idx = min(i, n_out - 1)
                    elif is_right:
                        out_idx = max(0, n_out - (n_in - i))
                    else:
                        out_idx = round(i * (n_out - 1) / (n_in - 1)) if n_in > 1 else n_out // 2
                    conns.add((in_indices[i], out_indices[out_idx]))

                for j in range(n_out):
                    if is_left:
                        in_idx = min(j, n_in - 1)
                    elif is_right:
                        in_idx = max(0, n_in - (n_out - j))
                    else:
                        in_idx = round(j * (n_in - 1) / (n_out - 1)) if n_out > 1 else n_in // 2
                    conns.add((in_indices[in_idx], out_indices[j]))
            else:
                if n_in <= n_out:
                    for i in range(n_in):
                        if is_left:
                            out_idx = i
                        elif is_right:
                            out_idx = n_out - n_in + i
                        else:
                            out_idx = round(i * (n_out - 1) / (n_in - 1)) if n_in > 1 else n_out // 2
                        conns.add((in_indices[i], out_indices[out_idx]))
                else:
                    for j in range(n_out):
                        if is_left:
                            in_idx = j
                        elif is_right:
                            in_idx = n_in - n_out + j
                        else:
                            in_idx = round(j * (n_in - 1) / (n_out - 1)) if n_out > 1 else n_in // 2
                        conns.add((in_indices[in_idx], out_indices[j]))
        return list(conns)

    def _get_split_junction_lane_connections(self, group_id: int) -> list[tuple]:
        connections = []

        def connect_one_to_one(in_edge, out_edge):
            if in_edge is None or out_edge is None:
                return
            for in_idx, out_idx in self._map_lane_indices_by_type(in_edge, out_edge):
                connections.append((in_edge, out_edge, in_idx, out_idx))

        in_edges, out_edges, _ = self.get_group_edges(self.junction_groups[group_id].node_ids)
        paired_in = None
        paired_out = None
        unpaired_in = None
        unpaired_out = None
        for in_e in in_edges:
            opp = self.get_opposite_edge(in_e)
            if opp in out_edges:
                paired_in = in_e
                paired_out = opp
            else:
                unpaired_in = in_e
        for out_e in out_edges:
            if self.get_opposite_edge(out_e) not in in_edges:
                unpaired_out = out_e

        connect_one_to_one(paired_in, unpaired_out)
        connect_one_to_one(unpaired_in, paired_out)
        return connections

    def is_lane_transition_junction(self, node_ids: set[int]) -> bool:
        in_edges, out_edges, _ = self.get_group_edges(node_ids)

        if len(in_edges) == 1 and len(out_edges) == 1:
            if in_edges[0][0] == out_edges[0][1]:
                return False
            in_lanes = len(in_edges[0][3].get("lane_types", [[]])[-1])
            out_lanes = len(out_edges[0][3].get("lane_types", [[]])[0])
            return in_lanes != out_lanes

        if len(in_edges) == 2 and len(out_edges) == 2:
            if (
                self.get_opposite_edge(in_edges[0]) not in out_edges
                or self.get_opposite_edge(in_edges[1]) not in out_edges
            ):
                return False
            # in_nodes = {u for u, _, _, _ in in_edges}
            # out_nodes = {v for _, v, _, _ in out_edges}
            # if in_nodes != out_nodes or len(in_nodes) != 2:
            #     return False

            for in_e in in_edges:
                in_u = in_e[0]
                forward_out = [e for e in out_edges if e[1] != in_u]
                if len(forward_out) != 1:
                    return False
                in_lanes = len(in_e[3].get("lane_types", [[]])[-1])
                out_lanes = len(forward_out[0][3].get("lane_types", [[]])[0])
                if in_lanes != out_lanes:
                    return True
            return False

        return False

    def _get_lane_transition_junction_lane_connections(self, group_id: int) -> list[tuple]:
        lane_connections = []

        def connect_one_to_one(in_edge, out_edge):
            if in_edge is None or out_edge is None:
                return
            for in_idx, out_idx in self._map_lane_indices_by_type(in_edge, out_edge):
                lane_connections.append((in_edge, out_edge, in_idx, out_idx))

        in_edges, out_edges, _ = self.get_group_edges(self.junction_groups[group_id].node_ids)

        if len(in_edges) == 1 and len(out_edges) == 1:
            connect_one_to_one(in_edges[0], out_edges[0])
            return lane_connections

        if len(in_edges) == 2 and len(out_edges) == 2:
            # Connect each incoming direction to its non-backtracking outgoing
            # continuation, mirroring pass-through topology.
            for in_e in in_edges:
                in_u = in_e[0]
                forward_out = [e for e in out_edges if e[1] != in_u]
                if len(forward_out) == 1:
                    connect_one_to_one(in_e, forward_out[0])

        return lane_connections

    def _get_merge_junction_lane_connections(self, group_id: int) -> list[tuple]:
        connections = []
        in_edges, out_edges, _ = self.get_group_edges(self.junction_groups[group_id].node_ids)

        def node_angle(n1, n2):
            p1, p2 = self.node_coords[n1], self.node_coords[n2]
            return math.atan2(p2[0] - p1[0], p2[1] - p1[1])

        def angle_diff(a1, a2):
            diff = (a2 - a1) % (2 * math.pi)
            if diff > math.pi:
                diff -= 2 * math.pi
            return diff

        def get_lanes_by_type(edge, is_incoming):
            types = edge[3].get("lane_types", [[]])[-1 if is_incoming else 0]
            lanes_by_type = defaultdict(list)
            for i, t in enumerate(types):
                if str(t) != "parking":
                    lanes_by_type[str(t)].append(i)
            return lanes_by_type

        def map_sequential(n_in, n_out):
            conns = set()
            if n_in == 0 or n_out == 0:
                return []
            if n_in <= n_out:
                for j in range(n_out):
                    i = int(j * (n_in - 1) / (n_out - 1) + 0.5) if n_out > 1 else 0
                    conns.add((i, j))
                for i in range(n_in):
                    if not any(c[0] == i for c in conns):
                        j = int(i * (n_out - 1) / (n_in - 1) + 0.5) if n_in > 1 else 0
                        conns.add((i, j))
            else:
                for i in range(n_in):
                    j = int(i * (n_out - 1) / (n_in - 1) + 0.5) if n_in > 1 else 0
                    conns.add((i, j))
                for j in range(n_out):
                    if not any(c[1] == j for c in conns):
                        i = int(j * (n_in - 1) / (n_out - 1) + 0.5) if n_out > 1 else 0
                        conns.add((i, j))
            return sorted(conns)

        if len(in_edges) == 1 and len(out_edges) == 2:
            # 1 in, 2 out -> split
            in_e = in_edges[0]
            out_e1, out_e2 = out_edges

            in_angle = node_angle(in_e[3]["node_ids"][-2], in_e[3]["node_ids"][-1])
            out1_angle = node_angle(out_e1[3]["node_ids"][0], out_e1[3]["node_ids"][1])
            out2_angle = node_angle(out_e2[3]["node_ids"][0], out_e2[3]["node_ids"][1])

            diff1 = angle_diff(in_angle, out1_angle)
            diff2 = angle_diff(in_angle, out2_angle)

            # diff is (out_angle - in_angle). Positive means out is to the left (counter-clockwise).
            # So if diff1 > diff2, out1 is more to the left.
            left_out = out_e1 if diff1 > diff2 else out_e2
            right_out = out_e2 if diff1 > diff2 else out_e1

            in_lanes_by_type = get_lanes_by_type(in_e, True)
            left_out_lanes_by_type = get_lanes_by_type(left_out, False)
            right_out_lanes_by_type = get_lanes_by_type(right_out, False)

            all_types = set(in_lanes_by_type.keys()).intersection(
                set(left_out_lanes_by_type.keys()).union(set(right_out_lanes_by_type.keys()))
            )

            for t in all_types:
                in_lanes = in_lanes_by_type[t]
                left_out_lanes = left_out_lanes_by_type[t]
                right_out_lanes = right_out_lanes_by_type[t]

                n_in = len(in_lanes)
                n_out = len(left_out_lanes) + len(right_out_lanes)

                for i, j in map_sequential(n_in, n_out):
                    actual_in = in_lanes[i]
                    if j < len(left_out_lanes):
                        connections.append((in_e, left_out, actual_in, left_out_lanes[j]))
                    else:
                        connections.append((in_e, right_out, actual_in, right_out_lanes[j - len(left_out_lanes)]))

        elif len(in_edges) == 2 and len(out_edges) == 1:
            # 2 in, 1 out -> merge
            in_e1, in_e2 = in_edges
            out_e = out_edges[0]

            in1_angle = node_angle(in_e1[3]["node_ids"][-2], in_e1[3]["node_ids"][-1])
            in2_angle = node_angle(in_e2[3]["node_ids"][-2], in_e2[3]["node_ids"][-1])
            out_angle = node_angle(out_e[3]["node_ids"][0], out_e[3]["node_ids"][1])

            diff1 = angle_diff(in1_angle, out_angle)
            diff2 = angle_diff(in2_angle, out_angle)

            left_in = in_e1 if diff1 > diff2 else in_e2
            right_in = in_e2 if diff1 > diff2 else in_e1

            out_lanes_by_type = get_lanes_by_type(out_e, False)
            left_in_lanes_by_type = get_lanes_by_type(left_in, True)
            right_in_lanes_by_type = get_lanes_by_type(right_in, True)

            all_types = set(out_lanes_by_type.keys()).intersection(
                set(left_in_lanes_by_type.keys()).union(set(right_in_lanes_by_type.keys()))
            )

            for t in all_types:
                out_lanes = out_lanes_by_type[t]
                left_in_lanes = left_in_lanes_by_type[t]
                right_in_lanes = right_in_lanes_by_type[t]

                n_in = len(left_in_lanes) + len(right_in_lanes)
                n_out = len(out_lanes)

                for i, j in map_sequential(n_in, n_out):
                    actual_out = out_lanes[j]
                    if i < len(left_in_lanes):
                        connections.append((left_in, out_e, left_in_lanes[i], actual_out))
                    else:
                        connections.append((right_in, out_e, right_in_lanes[i - len(left_in_lanes)], actual_out))

        return connections

    def get_junction_group_lane_connections(self, group_id: int) -> list[tuple]:
        def node_angle(n1, n2):
            p1, p2 = self.node_coords[n1], self.node_coords[n2]
            return math.atan2(p2[0] - p1[0], p2[1] - p1[1])

        def angle_diff(a1, a2):
            diff = (a2 - a1) % (2 * math.pi)
            if diff > math.pi:
                diff -= 2 * math.pi
            return diff

        def is_physically_separated_uturn(in_edge, out_edge, dr: TurnDirection) -> bool:
            if dr != TurnDirection.REVERSE:
                return False
            if in_edge[1] != out_edge[0]:
                return self.is_dual_carriageway(in_edge[1], out_edge[0])
            return False

        if self.is_lane_transition_junction(self.junction_groups[group_id].node_ids):
            return self._get_lane_transition_junction_lane_connections(group_id)

        if self.is_split_junction(self.junction_groups[group_id].node_ids):
            return self._get_split_junction_lane_connections(group_id)

        if self.is_merge_junction(self.junction_groups[group_id].node_ids):
            return self._get_merge_junction_lane_connections(group_id)

        connections = self.get_junction_group_connections(group_id)
        lane_connections = []

        connection_map = {}  # (u, v, k) -> (in_edge, list of out_edges)
        for in_e, out_e in connections:
            edge_key = (in_e[0], in_e[1], in_e[2])
            if edge_key not in connection_map:
                connection_map[edge_key] = (in_e, [])
            connection_map[edge_key][1].append(out_e)

        incoming_by_out_edge = defaultdict(list)
        for in_e, out_e in connections:
            out_key = (out_e[0], out_e[1], out_e[2])
            incoming_by_out_edge[out_key].append(in_e)

        handled_pairs: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()

        for edge_key, (in_edge, out_edges) in connection_map.items():
            in_attrs = in_edge[3]
            in_lanes = len(in_attrs.get("lane_types", [[]])[-1])
            turns = in_attrs.get("turns", [None])[-1]
            lane_has_connection = [False] * max(in_lanes, 0)

            # In larger intersections, some edges still form an isolated one-to-one
            # continuation. For these, preserve lane index mapping directly,
            # but only when the lane types match at every position
            if len(out_edges) == 1:
                out_e = out_edges[0]
                out_key = (out_e[0], out_e[1], out_e[2])
                if len(incoming_by_out_edge[out_key]) == 1:
                    in_types = in_attrs.get("lane_types", [[]])[-1]
                    out_types = out_e[3].get("lane_types", [[]])[0]
                    out_lanes = len(out_types)
                    types_match = in_lanes == out_lanes and all(it == ot for it, ot in zip(in_types, out_types))
                    if types_match and in_lanes > 0:
                        pair_key = (edge_key, out_key)
                        if pair_key not in handled_pairs:
                            for lane_id in range(in_lanes):
                                if str(in_types[lane_id]) == "parking":
                                    continue
                                lane_connections.append((in_edge, out_e, lane_id, lane_id))
                            handled_pairs.add(pair_key)
                        continue

            in_angle = node_angle(in_attrs["node_ids"][-2], in_attrs["node_ids"][-1])

            out_candidates = []
            for out_e in out_edges:
                out_angle = node_angle(out_e[3]["node_ids"][0], out_e[3]["node_ids"][1])
                diff = angle_diff(in_angle, out_angle)
                out_candidates.append({"edge": out_e, "diff": diff, "abs_diff": abs(diff)})

            through_edge = None
            if out_candidates:
                best_straight = min(out_candidates, key=lambda x: x["abs_diff"])

                if best_straight["abs_diff"] <= math.pi / 3:
                    through_edge = best_straight["edge"]

            out_directions = []
            for cand in out_candidates:
                out_e = cand["edge"]
                diff = cand["diff"]
                abs_diff = cand["abs_diff"]

                if out_e == through_edge:
                    dr = TurnDirection.THROUGH
                elif abs_diff > 3 * math.pi / 4:  # > 135 degrees
                    dr = TurnDirection.REVERSE
                elif diff > 0:
                    if diff > 11 * math.pi / 18:  # > 110 degrees
                        dr = TurnDirection.SHARP_LEFT
                    elif diff < math.pi / 4 and through_edge is None:  # < 45 degrees
                        dr = TurnDirection.SLIGHT_LEFT
                    else:
                        dr = TurnDirection.LEFT
                else:
                    if diff < -11 * math.pi / 18:  # < -110 degrees
                        dr = TurnDirection.SHARP_RIGHT
                    elif diff > -math.pi / 4 and through_edge is None:  # > -45 degrees
                        dr = TurnDirection.SLIGHT_RIGHT
                    else:
                        dr = TurnDirection.RIGHT

                out_directions.append((out_e, dr))

            out_direction_map = {(e[0], e[1], e[2]): dr for e, dr in out_directions}

            turn_priority = {
                TurnDirection.REVERSE: 5,
                TurnDirection.SHARP_LEFT: 4,
                TurnDirection.LEFT: 3,
                TurnDirection.SLIGHT_LEFT: 2,
                TurnDirection.THROUGH: 1,
                TurnDirection.SLIGHT_RIGHT: 0,
                TurnDirection.RIGHT: -1,
                TurnDirection.SHARP_RIGHT: -2,
                TurnDirection.MERGE_TO_LEFT: 2,
                TurnDirection.MERGE_TO_RIGHT: 0,
            }

            for out_e, dr in out_directions:
                if is_physically_separated_uturn(in_edge, out_e, dr):
                    continue

                out_lanes = len(out_e[3]["lane_types"][0])

                matching_in_lanes = []
                if turns:
                    for in_lane_id in range(in_lanes):
                        turn_directions = turns[in_lane_id] if in_lane_id < len(turns) else set()
                        has_merge_direction = (
                            TurnDirection.MERGE_TO_LEFT in turn_directions
                            or TurnDirection.MERGE_TO_RIGHT in turn_directions
                        )

                        # If this lane is tagged as merge_to_* and we found a through candidate,
                        # prefer that straight continuation over side branches.
                        if has_merge_direction and through_edge is not None and dr != TurnDirection.THROUGH:
                            continue

                        match = False

                        if dr in turn_directions:
                            match = True
                        elif TurnDirection.NONE in turn_directions:
                            # NONE acts as a wildcard but should not cross explicit arrows in other lanes.
                            crossing = False
                            dr_val = turn_priority.get(dr, 1)
                            for other_lane_id, other_turns in enumerate(turns):
                                if other_lane_id == in_lane_id:
                                    continue
                                for ot in other_turns:
                                    if ot == TurnDirection.NONE:
                                        continue
                                    ot_val = turn_priority.get(ot)
                                    if ot_val is None:
                                        continue
                                    if other_lane_id < in_lane_id and ot_val < dr_val:
                                        crossing = True
                                        break
                                    if other_lane_id > in_lane_id and ot_val > dr_val:
                                        crossing = True
                                        break
                                if crossing:
                                    break
                            if not crossing:
                                match = True
                        elif (
                            has_merge_direction
                            and dr == TurnDirection.THROUGH
                            or "left" in dr.value
                            and any("left" in td.value for td in turn_directions if isinstance(td, TurnDirection))
                            or "right" in dr.value
                            and any("right" in td.value for td in turn_directions if isinstance(td, TurnDirection))
                            or TurnDirection.THROUGH in turn_directions
                            and dr == TurnDirection.THROUGH
                        ):
                            match = True

                        if match:
                            matching_in_lanes.append(in_lane_id)
                else:
                    matching_in_lanes = list(range(in_lanes))

                if not matching_in_lanes:
                    continue

                for in_lane_id, out_lane_id in self._map_lane_indices_by_type(
                    in_edge, out_e, in_subset=matching_in_lanes, dr=dr
                ):
                    lane_connections.append((in_edge, out_e, in_lane_id, out_lane_id))
                    lane_has_connection[in_lane_id] = True

            # ensure each incoming lane has at least one connection
            if in_lanes > 0 and not all(lane_has_connection):
                fallback_out = through_edge
                if fallback_out is not None:
                    fallback_dr = out_direction_map.get(
                        (fallback_out[0], fallback_out[1], fallback_out[2]),
                        TurnDirection.THROUGH,
                    )
                    if is_physically_separated_uturn(in_edge, fallback_out, fallback_dr):
                        fallback_out = None

                if fallback_out is None and out_candidates:
                    filtered_candidates = [
                        cand
                        for cand in out_candidates
                        if not is_physically_separated_uturn(
                            in_edge,
                            cand["edge"],
                            TurnDirection.REVERSE if cand["abs_diff"] > 3 * math.pi / 4 else TurnDirection.THROUGH,
                        )
                    ]
                    if filtered_candidates:
                        fallback_out = min(filtered_candidates, key=lambda x: x["abs_diff"])["edge"]
                if fallback_out is None and out_edges:
                    for out_e in out_edges:
                        fallback_dr = out_direction_map.get((out_e[0], out_e[1], out_e[2]), TurnDirection.THROUGH)
                        if not is_physically_separated_uturn(in_edge, out_e, fallback_dr):
                            fallback_out = out_e
                            break

                if fallback_out is not None:
                    fallback_out_lanes = len(fallback_out[3].get("lane_types", [[]])[0])
                    if fallback_out_lanes > 0:
                        fallback_dr = out_direction_map.get(
                            (fallback_out[0], fallback_out[1], fallback_out[2]), TurnDirection.THROUGH
                        )
                        for in_lane_id, connected in enumerate(lane_has_connection):
                            if connected:
                                continue

                            for in_lane_id, out_lane_id in self._map_lane_indices_by_type(
                                in_edge,
                                fallback_out,
                                in_subset=[i for i, c in enumerate(lane_has_connection) if not c],
                                dr=fallback_dr,
                            ):
                                lane_connections.append((in_edge, fallback_out, in_lane_id, out_lane_id))
                                lane_has_connection[in_lane_id] = True

        return lane_connections

    def get_edge_lane_polylines(self, edge: tuple) -> list[list[Polyline]]:
        u, v, k, data = edge
        center_polyline = data["center_polyline"]

        lane_counts = [len(lt) for lt in data.get("lane_types", [[]])]
        left_outer_offsets = data.get("left_outer_offsets", [0.0] * (len(center_polyline) - 1))
        right_outer_offsets = data.get("right_outer_offsets", [0.0] * (len(center_polyline) - 1))

        all_lane_polylines = []

        start_seg = 0
        while start_seg < len(lane_counts):
            count = lane_counts[start_seg]
            end_seg = start_seg
            while end_seg < len(lane_counts) and lane_counts[end_seg] == count:
                end_seg += 1

            if count > 0:
                segment_polylines = []
                sub_poly = Polyline(center_polyline[start_seg : end_seg + 1])
                for l_idx in range(count):
                    segment_offsets = []
                    for i in range(start_seg, end_seg):
                        l_off = left_outer_offsets[i]
                        r_off = right_outer_offsets[i]
                        w = (l_off - r_off) / count
                        off = l_off - (l_idx + 0.5) * w
                        segment_offsets.append(off)

                    lane_poly = sub_poly.offset_polyline_variable(segment_offsets)
                    segment_polylines.append(lane_poly)
                all_lane_polylines.append(segment_polylines)
            start_seg = end_seg

        return all_lane_polylines

    def get_group_edges(self, node_ids: set[int]) -> list[tuple]:
        in_edges, out_edges, internal_edges = [], [], []
        for u, v, k, data in self.edges(keys=True, data=True):
            if u in node_ids and v in node_ids:
                internal_edges.append((u, v, k, data))
            elif u in node_ids:
                out_edges.append((u, v, k, data))
            elif v in node_ids:
                in_edges.append((u, v, k, data))
        return in_edges, out_edges, internal_edges

    def get_junction_shape(self, group_id: int, debug: bool = False, return_segments: bool = False):
        def snap_distance_out_of_jumps(poly: Polyline, d: float, center_poly: Polyline) -> float:
            cum_dist = poly.get_cumulative_lengths()
            for j in range(len(cum_dist) - 1):
                if cum_dist[j] <= d <= cum_dist[j + 1]:
                    seg_len = cum_dist[j + 1] - cum_dist[j]
                    if seg_len < 1e-4:
                        return float(d)
                    p_start = poly.points[j]
                    p_end = poly.points[j + 1]
                    _, d_c_start_proj = center_poly.snap_point(p_start)
                    _, d_c_end_proj = center_poly.snap_point(p_end)
                    if abs(d_c_end_proj - d_c_start_proj) < 0.2 * seg_len:
                        if d - cum_dist[j] < cum_dist[j + 1] - d:
                            return float(cum_dist[j])
                        else:
                            return float(cum_dist[j + 1])
            return float(d)

        def get_trim_distance_for_jump(
            poly: Polyline, center_poly: Polyline, junction_center: np.ndarray
        ) -> float | None:
            cum_dist = poly.get_cumulative_lengths()
            for j in range(len(cum_dist) - 2, -1, -1):
                seg_len = cum_dist[j + 1] - cum_dist[j]
                if seg_len >= 1e-4:
                    p_start = poly.points[j]
                    p_end = poly.points[j + 1]
                    _, d_c_start_proj = center_poly.snap_point(p_start)
                    _, d_c_end_proj = center_poly.snap_point(p_end)
                    if abs(d_c_end_proj - d_c_start_proj) < 0.2 * seg_len:
                        dist_to_center = np.linalg.norm(p_start - junction_center)
                        if dist_to_center < 14.0:
                            return float(cum_dist[j])
                        break
            return None

        @dataclass
        class RoadInfo:
            edge: tuple
            is_incoming: bool
            left: Polyline
            right: Polyline
            center: Polyline
            dir: np.ndarray
            left_dir: np.ndarray
            right_dir: np.ndarray
            cut_L: np.ndarray = field(default_factory=lambda: np.zeros(2))
            cut_R: np.ndarray = field(default_factory=lambda: np.zeros(2))
            d_cut_L: float = 0.0
            d_cut_R: float = 0.0

        @dataclass
        class IntersectionInfo:
            ctrl_pt: np.ndarray
            curve_start: np.ndarray
            curve_end: np.ndarray
            tangent_start: np.ndarray
            tangent_end: np.ndarray
            d_curve_start: float
            d_curve_end: float
            req_curr: float
            req_next: float
            is_u_turn: bool
            is_straight_connect: bool
            avg_dir: np.ndarray

        junction = self.junction_groups[group_id]
        junctions = junction.node_ids
        junction_center = sum(np.array(self.node_xy[node]) for node in junctions) / len(junctions)

        in_edges, out_edges, _ = self.get_group_edges(self.junction_groups[group_id].node_ids)

        def get_dual_carriageway_pairs():
            pairs = []
            for in_e in in_edges:
                if self.get_opposite_edge(in_e) is not None:
                    continue
                for out_e in out_edges:
                    if self.get_opposite_edge(out_e) is not None:
                        continue
                    if self.is_dual_carriageway(in_e[1], out_e[0]):
                        pairs.append((in_e, out_e))
            return pairs

        sorted_edges = sort_edges_around_circle(in_edges, out_edges, junction_center, 30)  # (edge, is_incoming)

        roads: list[RoadInfo] = []
        for i, (edge, is_incoming) in enumerate(sorted_edges):
            if sorted_edges[i - 1][0] == self.get_opposite_edge(edge):
                continue

            left_raw = edge[3]["center_polyline"].offset_polyline_variable_hard(edge[3]["left_outer_offsets"]).points
            right_raw = edge[3]["center_polyline"].offset_polyline_variable_hard(edge[3]["right_outer_offsets"]).points

            next_edge = sorted_edges[(i + 1) % len(sorted_edges)][0]
            if next_edge == self.get_opposite_edge(edge):
                left_raw = (
                    next_edge[3]["center_polyline"]
                    .offset_polyline_variable_hard(next_edge[3]["right_outer_offsets"])
                    .reversed()
                    .points
                )

            if len(left_raw) < 2 or len(right_raw) < 2:
                continue

            if is_incoming:
                left_poly = Polyline(left_raw)
                right_poly = Polyline(right_raw)
            else:
                left_poly = Polyline(right_raw[::-1])
                right_poly = Polyline(left_raw[::-1])

            if is_incoming:
                center_poly = Polyline(edge[3]["center_polyline"].points)
            else:
                center_poly = Polyline(edge[3]["center_polyline"].points[::-1])

            v = center_poly[-1] - center_poly[-2]
            v_norm = np.linalg.norm(v)
            road_dir = v / v_norm if v_norm > 1e-9 else np.array([1.0, 0.0])

            roads.append(
                RoadInfo(
                    edge=edge,
                    is_incoming=is_incoming,
                    left=left_poly,
                    right=right_poly,
                    center=center_poly,
                    dir=road_dir,
                    left_dir=center_poly.get_effective_dir(),
                    right_dir=center_poly.get_effective_dir(),
                )
            )

        road_count = len(roads)

        intersections: list[IntersectionInfo] = []
        for i in range(road_count):
            r_curr = roads[i]
            r_next = roads[(i + 1) % road_count]

            intersection = r_curr.right.find_last_intersection(r_next.left)
            same_dir_right_left = np.dot(r_curr.right_dir, r_next.left_dir) > 0.8
            same_dir_left_right = np.dot(r_curr.left_dir, r_next.right_dir) > 0.8
            is_u_turn = same_dir_right_left and same_dir_left_right
            is_straight_connect = intersection is None and not is_u_turn

            if debug:
                logger.debug(
                    f"Road {i}: is_u_turn={is_u_turn}, is_straight_connect={is_straight_connect}, same_dir_right_left={same_dir_right_left}, same_dir_left_right={same_dir_left_right}"
                )

            if is_u_turn:
                p_base = r_curr.right[-1]
                p_proj, _ = r_next.left.snap_point(p_base)
                gap = np.linalg.norm(p_base - p_proj)
                curve_radius = max(0.1, gap / 2.0)
                raw_ctrl_pt = (r_curr.right[-1] + r_next.left[-1]) / 2.0
            elif is_straight_connect:
                curve_radius = 6.0
                raw_ctrl_pt = (r_curr.right[-1] + r_next.left[-1]) / 2.0
            else:
                curve_radius = 6.0
                raw_ctrl_pt = intersection if intersection is not None else r_curr.right[-1]

            _, d_curr_right_raw = r_curr.right.snap_point(raw_ctrl_pt)
            _, d_next_left_raw = r_next.left.snap_point(raw_ctrl_pt)

            if is_u_turn:
                curr_len = r_curr.right.length()
                next_len = r_next.left.length()

                curr_tip = r_curr.right[-1]
                next_tip = r_next.left[-1]

                # Anchor the U-turn at the road tip that extends farther into
                # the junction (closer to the junction center).
                curr_depth = np.linalg.norm(curr_tip - junction_center)
                next_depth = np.linalg.norm(next_tip - junction_center)
                max_backtrack = max(8.0, 2.0 * curve_radius)

                if curr_depth <= next_depth:
                    d_curve_start = curr_len
                    _, d_curve_end = r_next.left.snap_point(curr_tip)
                    d_curve_end = max(0.0, min(next_len, d_curve_end))
                    d_curve_end = max(d_curve_end, next_len - max_backtrack)
                else:
                    d_curve_end = next_len
                    _, d_curve_start = r_curr.right.snap_point(next_tip)
                    d_curve_start = max(0.0, min(curr_len, d_curve_start))
                    d_curve_start = max(d_curve_start, curr_len - max_backtrack)
            elif is_straight_connect:
                curr_len = r_curr.right.length()
                next_len = r_next.left.length()
                d_curve_start = max(0.0, curr_len - 6.0)
                d_curve_end = max(0.0, next_len - 6.0)
            else:
                d_curve_start = max(0.0, d_curr_right_raw - curve_radius)
                d_curve_end = max(0.0, d_next_left_raw - curve_radius)
            trim_R = get_trim_distance_for_jump(r_curr.right, r_curr.center, junction_center)
            if trim_R is not None:
                d_curve_start = min(d_curve_start, trim_R)

            trim_L = get_trim_distance_for_jump(r_next.left, r_next.center, junction_center)
            if trim_L is not None:
                d_curve_end = min(d_curve_end, trim_L)

            d_curve_start = snap_distance_out_of_jumps(r_curr.right, d_curve_start, r_curr.center)
            d_curve_end = snap_distance_out_of_jumps(r_next.left, d_curve_end, r_next.center)

            curve_start, _ = r_curr.right.interpolate(d_curve_start)
            curve_end, _ = r_next.left.interpolate(d_curve_end)

            _, d_center_start = r_curr.center.snap_point(curve_start)
            _, tangent_start = r_curr.center.interpolate(d_center_start)

            _, d_center_end = r_next.center.snap_point(curve_end)
            _, tangent_end = r_next.center.interpolate(d_center_end)

            perfect_tangent_ctrl = intersect_rays(
                curve_start, tangent_start, curve_end, tangent_end, fallback=raw_ctrl_pt
            )

            _, d_center_proj_curr = r_curr.center.snap_point(curve_start)
            _, d_center_proj_next = r_next.center.snap_point(curve_end)

            dist_curr = r_curr.center.length() - d_center_proj_curr + 2.0
            dist_next = r_next.center.length() - d_center_proj_next + 2.0

            avg_dir = (tangent_start + tangent_end) / 2.0
            if np.linalg.norm(avg_dir) > 0:
                avg_dir = avg_dir / np.linalg.norm(avg_dir)
            else:
                avg_dir = r_curr.dir

            intersections.append(
                IntersectionInfo(
                    ctrl_pt=perfect_tangent_ctrl,
                    curve_start=curve_start,
                    curve_end=curve_end,
                    tangent_start=tangent_start,
                    tangent_end=tangent_end,
                    d_curve_start=d_curve_start,
                    d_curve_end=d_curve_end,
                    req_curr=dist_curr,
                    req_next=dist_next,
                    is_u_turn=is_u_turn,
                    is_straight_connect=is_straight_connect,
                    avg_dir=avg_dir,
                )
            )

        setbacks = []
        for i in range(road_count):
            setbacks.append(max(intersections[(i - 1) % road_count].req_next, intersections[i].req_curr))

        edge_to_road_idx = {r.edge[:3]: i for i, r in enumerate(roads)}

        def synchronize_pair(idx1, idx2):
            r1, r2 = roads[idx1], roads[idx2]

            d1 = r1.center.length() - setbacks[idx1]
            d2_proj = r2.center.project_distance_from(r1.center, d1)
            s2_proj = r2.center.length() - d2_proj

            d2 = r2.center.length() - setbacks[idx2]
            d1_proj = r1.center.project_distance_from(r2.center, d2)
            s1_proj = r1.center.length() - d1_proj

            setbacks[idx1] = max(setbacks[idx1], s1_proj)
            setbacks[idx2] = max(setbacks[idx2], s2_proj)

        for in_e, out_e in get_dual_carriageway_pairs():
            if in_e[:3] in edge_to_road_idx and out_e[:3] in edge_to_road_idx:
                synchronize_pair(edge_to_road_idx[in_e[:3]], edge_to_road_idx[out_e[:3]])

        for i in range(road_count):
            if intersections[i].is_u_turn:
                synchronize_pair(i, (i + 1) % road_count)

        for i in range(road_count):
            r = roads[i]
            final_setback = setbacks[i]

            target_d = r.center.length() - final_setback

            edge = r.edge
            is_incoming = r.is_incoming
            if is_incoming:
                edge[3]["end_trim"] = max(edge[3].get("end_trim", 0.0), final_setback)
            else:
                edge[3]["start_trim"] = max(edge[3].get("start_trim", 0.0), final_setback)

            opp = self.get_opposite_edge(edge)
            if opp:
                if is_incoming:
                    opp[3]["start_trim"] = max(opp[3].get("start_trim", 0.0), final_setback)
                else:
                    opp[3]["end_trim"] = max(opp[3].get("end_trim", 0.0), final_setback)

            cut_center, tangent = r.center.interpolate(target_d)

            perp = np.array([-tangent[1], tangent[0]])
            r.cut_L = r.left.line_intersect(cut_center, cut_center + perp)
            r.cut_R = r.right.line_intersect(cut_center, cut_center + perp)

            _, r.d_cut_L = r.left.snap_point(r.cut_L)
            _, r.d_cut_R = r.right.snap_point(r.cut_R)

            r.d_cut_L = snap_distance_out_of_jumps(r.left, r.d_cut_L, r.center)
            r.d_cut_R = snap_distance_out_of_jumps(r.right, r.d_cut_R, r.center)

            r.cut_L, _ = r.left.interpolate(r.d_cut_L)
            r.cut_R, _ = r.right.interpolate(r.d_cut_R)

        junction_poly = []
        segments = []
        for i in range(road_count):
            r_curr = roads[i]
            r_next = roads[(i + 1) % road_count]
            intersection = intersections[i]

            if i == 0:
                junction_poly.append(r_curr.cut_L)
            junction_poly.append(r_curr.cut_R)

            if return_segments:
                segments.append(
                    {
                        "type": "joint",
                        "edge": r_curr.edge[:3],
                        "is_incoming": r_curr.is_incoming,
                    }
                )

            gap_pts = []

            c_start, d_c_start = intersection.curve_start, intersection.d_curve_start
            c_end, d_c_end = intersection.curve_end, intersection.d_curve_end

            if intersection.is_u_turn:
                uturn_pad = 0.75
                curr_len = r_curr.right.length()
                next_len = r_next.left.length()

                d_c_start = min(curr_len, r_curr.d_cut_R + uturn_pad)
                d_c_end = min(next_len, r_next.d_cut_L + uturn_pad)

                trim_R = get_trim_distance_for_jump(r_curr.right, r_curr.center, junction_center)
                if trim_R is not None:
                    d_c_start = min(d_c_start, trim_R)

                trim_L = get_trim_distance_for_jump(r_next.left, r_next.center, junction_center)
                if trim_L is not None:
                    d_c_end = min(d_c_end, trim_L)

                d_c_start = snap_distance_out_of_jumps(r_curr.right, d_c_start, r_curr.center)
                d_c_end = snap_distance_out_of_jumps(r_next.left, d_c_end, r_next.center)

                c_start, _ = r_curr.right.interpolate(d_c_start)
                c_end, _ = r_next.left.interpolate(d_c_end)

            path_to_curve = r_curr.right.slice(r_curr.d_cut_R, d_c_start)
            junction_poly.extend(path_to_curve[1:])
            gap_pts.extend(path_to_curve[1:])

            if intersection.is_u_turn:
                center = (c_start + c_end) / 2.0
                u_vec = c_start - center
                avg_dir = intersection.avg_dir
                axis_radius = np.linalg.norm(u_vec)

                v_vec = np.array([-u_vec[1], u_vec[0]], dtype=float)
                v_norm = np.linalg.norm(v_vec)
                if v_norm > 1e-9:
                    v_hat = v_vec / v_norm
                    if np.dot(v_hat, avg_dir) < 0:
                        v_hat = -v_hat
                else:
                    v_hat = avg_dir / (np.linalg.norm(avg_dir) if np.linalg.norm(avg_dir) > 1e-9 else 1.0)

                u_hat = u_vec / axis_radius if axis_radius > 1e-9 else np.array([1.0, 0.0])

                max_r = 2.5
                if axis_radius <= max_r:
                    for theta in np.linspace(0.05, np.pi - 0.05, 15):
                        pt = center + np.cos(theta) * u_vec + np.sin(theta) * (v_hat * axis_radius)
                        junction_poly.append(pt)
                        gap_pts.append(pt)
                else:
                    center1 = center + (axis_radius - max_r) * u_hat
                    center2 = center - (axis_radius - max_r) * u_hat

                    for theta in np.linspace(0.05, np.pi / 2.0, 8):
                        pt = center1 + max_r * np.cos(theta) * u_hat + max_r * np.sin(theta) * v_hat
                        junction_poly.append(pt)
                        gap_pts.append(pt)

                    for theta in np.linspace(np.pi / 2.0, np.pi - 0.05, 8):
                        pt = center2 + max_r * np.cos(theta) * u_hat + max_r * np.sin(theta) * v_hat
                        junction_poly.append(pt)
                        gap_pts.append(pt)
            elif intersection.is_straight_connect:
                p0 = c_start
                p3 = intersection.curve_end
                t0 = intersection.tangent_start
                t1 = intersection.tangent_end
                dist = np.linalg.norm(p3 - p0)
                K = dist / 3.0
                p1 = p0 + t0 * K
                p2 = p3 + t1 * K
                for t in np.linspace(0.05, 0.95, 15):
                    pt = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t**2) * p2 + (t**3) * p3
                    junction_poly.append(pt)
                    gap_pts.append(pt)
            else:
                p0, p1, p2 = c_start, intersection.ctrl_pt, intersection.curve_end
                for t in np.linspace(0.05, 0.95, 15):
                    pt = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t**2) * p2
                    junction_poly.append(pt)
                    gap_pts.append(pt)

            path_to_cut = r_next.left.slice(d_c_end, r_next.d_cut_L)
            junction_poly.extend(path_to_cut)
            gap_pts.extend(path_to_cut)

            if return_segments:
                gap_pts_full = [r_curr.cut_R] + gap_pts
                segments.append({"type": "lane", "points": gap_pts_full})

        if debug:
            from matplotlib import pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 10))
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"Junction Group {group_id} Debug")

            # Junction center
            ax.scatter([junction_center[0]], [junction_center[1]], color="blue", s=50, label="Center", zorder=5)

            # Sort radius circle
            ax.add_patch(
                plt.Circle(junction_center, 30.0, color="blue", fill=False, linestyle="--", alpha=0.3, zorder=0)
            )

            for i, r in enumerate(roads):
                # Left boundary
                l_pts = np.array(r.left)
                ax.plot(l_pts[:, 0], l_pts[:, 1], color="tab:orange", linewidth=1)
                # Right boundary
                r_pts = np.array(r.right)
                ax.plot(r_pts[:, 0], r_pts[:, 1], color="tab:green", linewidth=1)

                # Numbering
                label_pt, _ = r.center.interpolate(r.center.length() / 2.0)
                ax.text(label_pt[0], label_pt[1], f"R{i}", fontsize=10, color="red", fontweight="bold")

                # Cut points
                ax.scatter([r.cut_L[0]], [r.cut_L[1]], color="orange", s=20)
                ax.scatter([r.cut_R[0]], [r.cut_R[1]], color="green", s=20)

            for i, inter in enumerate(intersections):
                # Ctrl points
                ax.scatter([inter.ctrl_pt[0]], [inter.ctrl_pt[1]], color="red", marker="x", s=40)
                # Curve points
                ax.scatter([inter.curve_start[0]], [inter.curve_start[1]], color="orange", marker="o", s=20)
                ax.scatter([inter.curve_end[0]], [inter.curve_end[1]], color="green", marker="o", s=20)

            # Junction poly
            if junction_poly:
                j_pts = np.array(junction_poly)
                ax.plot(j_pts[:, 0], j_pts[:, 1], color="black", linewidth=2, alpha=0.6)
                ax.plot([j_pts[-1, 0], j_pts[0, 0]], [j_pts[-1, 1], j_pts[0, 1]], color="black", linewidth=2, alpha=0.6)

            plt.show()

        poly_xy = [tuple(float(v) for v in pt) for pt in junction_poly]
        if return_segments:
            return poly_xy, segments
        return poly_xy

    def dump_junction_polys_geojson(self, output_path: str) -> None:
        features = []

        for group_id, group in enumerate(self.junction_groups):
            if self.is_lane_transition_junction(group.node_ids) or self.is_split_junction(group.node_ids):
                continue
            poly_xy = group.shape if group.shape is not None else self.get_junction_shape(group_id)
            if len(poly_xy) < 3:
                continue

            ring = []
            for x, y in poly_xy:
                lat, lon = self.projector.unproject(x, y)
                ring.append([float(lon), float(lat)])

            if ring[0] != ring[-1]:
                ring.append(ring[0])

            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "group_id": group_id,
                        "node_ids": list(group.node_ids),
                        "point_count": len(poly_xy),
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [ring],
                    },
                }
            )

        fc = {
            "type": "FeatureCollection",
            "features": features,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(fc, f, indent=2)

    def _remove_dead_ends(self, g: nx.MultiDiGraph):
        removed_any = True
        removed_count = 0
        while removed_any:
            removed_any = False
            dead_ends = []
            for node in list(g.nodes()):
                neighbors = set(g.predecessors(node)) | set(g.successors(node))
                neighbors.discard(node)
                if len(neighbors) <= 1:
                    dead_ends.append(node)

            if dead_ends:
                g.remove_nodes_from(dead_ends)
                removed_count += len(dead_ends)
                removed_any = True

        if removed_count > 0:
            logger.info(f"Removed {removed_count} dead end nodes.")

    def _remove_isolated_components(self, g: nx.MultiDiGraph, min_nodes: int = 3):
        components = sorted(nx.weakly_connected_components(g), key=len, reverse=True)
        if len(components) <= 1:
            return

        removed_nodes = 0
        removed_components = 0
        for comp in components[1:]:
            if len(comp) < min_nodes:
                g.remove_nodes_from(comp)
                removed_nodes += len(comp)
                removed_components += 1

        if removed_components > 0:
            logger.info(f"Removed {removed_components} isolated subgraphs (total {removed_nodes} nodes).")
