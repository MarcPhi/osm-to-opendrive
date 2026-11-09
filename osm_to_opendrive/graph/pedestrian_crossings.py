import math

from osmium import osm

from osm_to_opendrive.graph.traffic_signals import Signal, SignalKind
from osm_to_opendrive.helper.projector import Projector


def collect_pedestrian_crossing_node(node: osm.Node, pedestrian_crossing_nodes: dict[int, dict]) -> None:
    if node.tags.get("highway") != "crossing":
        return

    crossing_value = node.tags.get("crossing", "").strip().lower()
    markings_value = node.tags.get("crossing:markings", "").strip().lower()
    crossing_ref_value = node.tags.get("crossing_ref", "").strip().lower()

    crossing_type = SignalKind.NO_MARKING_CROSSING
    if crossing_value == "informal":
        return
    if crossing_value == "zebra" or markings_value == "zebra" or crossing_ref_value == "zebra":
        crossing_type = SignalKind.ZEBRA_CROSSING
    elif crossing_value in ("traffic_signals", "marked") or markings_value == ("dashes", "yes", "dots"):
        crossing_type = SignalKind.DASHED_CROSSING

    pedestrian_crossing_nodes[node.id] = {
        "lat": node.lat,
        "lon": node.lon,
        "node_id": node.id,
        "type": crossing_type,
    }


def _has_nearby_crossing_signal(signals: list[Signal], point_xy: tuple[float, float], tolerance_m: float = 1.0) -> bool:
    for signal in signals:
        if signal.kind not in {SignalKind.ZEBRA_CROSSING, SignalKind.DASHED_CROSSING, SignalKind.NO_MARKING_CROSSING}:
            continue
        dx = signal.position[0] - point_xy[0]
        dy = signal.position[1] - point_xy[1]
        if math.hypot(dx, dy) <= tolerance_m:
            return True
    return False


def map_pedestrian_crossings_to_edges(
    pedestrian_crossing_nodes: dict[int, dict],
    projector: Projector,
    node_to_edge_map: dict[int, list[tuple]],
) -> None:
    for crossing_meta in pedestrian_crossing_nodes.values():
        node_id = crossing_meta.get("node_id")
        edge = None

        if node_id in node_to_edge_map:
            edge = node_to_edge_map[node_id][0]
        else:
            continue

        crossing_xy = projector.project(crossing_meta["lat"], crossing_meta["lon"])

        edge_signals = edge[3].setdefault("signals", [])
        if _has_nearby_crossing_signal(edge_signals, crossing_xy):
            continue

        kind = crossing_meta["type"]
        sig_type = "293" if kind == SignalKind.ZEBRA_CROSSING else kind.value

        edge_signals.append(
            Signal(
                type=sig_type,
                position=crossing_xy,
                kind=kind,
                mapped_on_way=True,
            )
        )
