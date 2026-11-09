from dataclasses import dataclass
from enum import Enum

from osmium import osm

from osm_to_opendrive.helper.osm_helper import _parse_signal_directions


class SignalKind(Enum):
    TRAFFIC_LIGHT = "traffic_light"
    STOP_SIGN = "stop_sign"
    GIVE_WAY_SIGN = "give_way_sign"
    SPEED_SIGN = "speed_sign"
    DASHED_CROSSING = "dashed_crossing"
    ZEBRA_CROSSING = "zebra_crossing"
    NO_MARKING_CROSSING = "no_marking_crossing"
    TRAFFIC_SIGN = "traffic_sign"
    TURN_ARROW = "turn_arrow"


@dataclass
class Signal:
    type: str
    position: tuple[float, float]
    kind: SignalKind = SignalKind.TRAFFIC_LIGHT
    mapped_on_way: bool = False
    orientation: float | None = None
    country: str = "DE"
    subtype: str | None = None
    value: float | None = None


def collect_traffic_light_node(node: osm.Node, traffic_light_nodes: dict[int, dict]) -> None:
    if node.tags.get("highway") != "traffic_signals":
        return

    traffic_light_nodes[node.id] = {
        "type": node.tags.get("traffic_signals", "traffic_light"),
        "directions": _parse_signal_directions(node.tags.get("traffic_signals:direction")),
    }


def build_directional_signal_specs(
    from_node_id: int,
    to_node_id: int,
    traffic_light_nodes: dict[int, dict],
) -> tuple[list[dict], list[dict]]:
    forward_signal_specs: list[dict] = []
    backward_signal_specs: list[dict] = []

    forward_signal_meta = traffic_light_nodes.get(to_node_id)
    if forward_signal_meta and "forward" in forward_signal_meta["directions"]:
        forward_signal_specs.append(
            {
                "kind": SignalKind.TRAFFIC_LIGHT,
                "type": forward_signal_meta["type"],
                "node_id": to_node_id,
            }
        )

    backward_signal_meta = traffic_light_nodes.get(from_node_id)
    if backward_signal_meta and "backward" in backward_signal_meta["directions"]:
        backward_signal_specs.append(
            {
                "kind": SignalKind.TRAFFIC_LIGHT,
                "type": backward_signal_meta["type"],
                "node_id": from_node_id,
            }
        )

    return forward_signal_specs, backward_signal_specs


def build_signals_from_specs(signal_specs: list[dict], node_xy: dict[int, tuple[float, float]]) -> list[Signal]:
    signals = []
    for spec in signal_specs:
        node_id = spec.get("node_id")
        if node_id in node_xy:
            signals.append(
                Signal(
                    type=spec["type"],
                    position=node_xy[node_id],
                    kind=spec.get("kind", SignalKind.TRAFFIC_LIGHT),
                    mapped_on_way=bool(spec.get("mapped_on_way", False)),
                )
            )
    return signals
