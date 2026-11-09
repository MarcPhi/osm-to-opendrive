from collections.abc import Callable

import numpy as np
from osmium import osm

from osm_to_opendrive.graph.traffic_signals import Signal, SignalKind
from osm_to_opendrive.helper.osm_helper import parse_direction


def split_sign_codes(raw_signs: str | None) -> list[str]:
    if not raw_signs:
        return []
    return [token.strip() for token in raw_signs.split(";") if token.strip()]


def is_relevant_sign(sign_type: str) -> bool:
    s = sign_type.lower()
    return any(x in s for x in ["206", "205", "274", "stop", "give_way"])


def get_kind_from_sign_type(sign_type: str) -> SignalKind:
    s = sign_type.lower()
    if "206" in s or "stop" in s:
        return SignalKind.STOP_SIGN
    if "205" in s or "give_way" in s:
        return SignalKind.GIVE_WAY_SIGN
    if "274" in s:
        return SignalKind.SPEED_SIGN
    return SignalKind.TRAFFIC_SIGN


def collect_traffic_sign_node(node: osm.Node, traffic_sign_nodes: dict[int, dict]) -> None:
    traffic_sign = node.tags.get("traffic_sign")
    highway_sign = node.tags.get("highway")

    if not traffic_sign:
        if highway_sign == "stop":
            traffic_sign = "DE:206"
        elif highway_sign == "give_way":
            traffic_sign = "DE:205"
        else:
            return

    codes = [c for c in split_sign_codes(traffic_sign) if is_relevant_sign(c)]
    if not codes:
        return

    direction_raw = node.tags.get("traffic_sign:direction") or node.tags.get("direction")
    traffic_sign_nodes[node.id] = {
        "types": codes,
        "bearing": parse_direction(direction_raw),
        "lat": node.lat,
        "lon": node.lon,
        "node_id": node.id,
    }


def get_way_sign_codes(way: osm.Way) -> tuple[list[str], list[str]]:
    way_sign_forward = [c for c in split_sign_codes(way.tags.get("traffic_sign:forward")) if is_relevant_sign(c)]
    way_sign_backward = [c for c in split_sign_codes(way.tags.get("traffic_sign:backward")) if is_relevant_sign(c)]
    way_sign_generic = [c for c in split_sign_codes(way.tags.get("traffic_sign")) if is_relevant_sign(c)]

    if way_sign_generic:
        way_sign_forward.extend(way_sign_generic)
        way_sign_backward.extend(way_sign_generic)
    return way_sign_forward, way_sign_backward


def append_way_end_sign_specs(
    forward_signal_specs: list[dict],
    backward_signal_specs: list[dict],
    way_sign_forward: list[str],
    way_sign_backward: list[str],
    segment_index: int,
    last_segment_index: int,
    from_node_id: int,
    to_node_id: int,
) -> None:
    if segment_index == 0:
        for sign_type in way_sign_forward:
            forward_signal_specs.append(
                {
                    "kind": get_kind_from_sign_type(sign_type),
                    "type": sign_type,
                    "node_id": from_node_id,
                    "mapped_on_way": True,
                }
            )

    if segment_index == last_segment_index:
        for sign_type in way_sign_backward:
            backward_signal_specs.append(
                {
                    "kind": get_kind_from_sign_type(sign_type),
                    "type": sign_type,
                    "node_id": to_node_id,
                    "mapped_on_way": True,
                }
            )


def snap_to_edge(
    point_xy: tuple[float, float],
    iter_edge_pairs: Callable,
    max_distance: float = 16.0,
) -> tuple[int, int, int, dict] | None:
    best_edge = None
    best_score = float("inf")
    point_arr = np.asarray(point_xy)

    for edge, _opp in iter_edge_pairs():
        u, v, k, edge_data = edge
        polyline = edge_data["center_polyline"]

        proj_point, _t = polyline.snap_point(point_arr)
        distance = np.linalg.norm(point_arr - proj_point)

        if distance > max_distance:
            continue

        score = distance

        if score < best_score:
            best_score = score
            best_edge = (u, v, k, edge_data)

    return best_edge


def map_node_signs_to_edges(
    traffic_sign_nodes: dict[int, dict],
    projector,
    iter_edge_pairs: Callable,
    node_to_edge_map: dict[int, list[tuple]] | None = None,
) -> None:
    for sign_meta in traffic_sign_nodes.values():
        node_id = sign_meta.get("node_id")
        best_edge = None
        mapped_on_way = False

        if node_to_edge_map and node_id in node_to_edge_map:
            edges = node_to_edge_map[node_id]
            if edges:
                best_edge = edges[0]
                mapped_on_way = True

        sign_xy = projector.project(sign_meta["lat"], sign_meta["lon"])

        if best_edge is None:
            best_edge = snap_to_edge(sign_xy, iter_edge_pairs=iter_edge_pairs)

        if best_edge is None:
            continue

        edge_signals = best_edge[3].setdefault("signals", [])
        for sign_type in sign_meta["types"]:
            edge_signals.append(
                Signal(
                    type=sign_type,
                    position=sign_xy,
                    kind=get_kind_from_sign_type(sign_type),
                    mapped_on_way=mapped_on_way,
                )
            )
