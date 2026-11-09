import math

import networkx as nx

from osm_to_opendrive.graph.graph import RoadGraph
from osm_to_opendrive.graph.traffic_signals import Signal, SignalKind


class SpeedSignPatcher:
    """
    Guesses missing speed signs and patches them into the graph.
    """

    def __init__(self, graph: RoadGraph):
        self.graph = graph

    def patch(self):
        junction_nodes = set()
        for group in self.graph.junction_groups:
            junction_nodes.update(group.node_ids)
            self._patch_junction_group(group)

        for u, v, k, data in self.graph.edges(data=True, keys=True):
            maxspeeds = data.get("maxspeeds")
            if not maxspeeds:
                continue

            node_ids = data.get("node_ids", [])
            if len(maxspeeds) > 1 and len(node_ids) == len(maxspeeds):
                for i in range(1, len(maxspeeds)):
                    if maxspeeds[i] != maxspeeds[i - 1]:
                        change_node = node_ids[i]
                        current_speed = maxspeeds[i]
                        if not self._has_speed_sign_near_node(data, change_node):
                            self._add_speed_sign(change_node, data, current_speed)

            if u not in junction_nodes:
                first_speed = maxspeeds[0]
                incoming_edges = self.graph.in_edges(u, data=True)
                needs_start_sign = False

                if not incoming_edges:
                    needs_start_sign = True
                else:
                    for _iu, _iv, i_data in incoming_edges:
                        i_maxspeeds = i_data.get("maxspeeds")
                        i_last_speed = i_maxspeeds[-1] if i_maxspeeds else None
                        if i_last_speed != first_speed:
                            needs_start_sign = True
                            break

                if needs_start_sign and not self._has_speed_sign_near_node(data, u):
                    self._add_speed_sign(u, data, first_speed)

    def _patch_junction_group(self, group):
        in_edges, out_edges, internal_edges = self.graph.get_group_edges(group.node_ids)

        internal_g = nx.DiGraph()
        for u, v, k, data in internal_edges:
            internal_g.add_edge(u, v)

        edge_speeds = []
        in_edge_info = []
        for u, v, k, data in in_edges:
            s = data.get("maxspeeds")[-1] if data.get("maxspeeds") else None
            if s is not None:
                edge_speeds.append(s)
                in_edge_info.append(((u, v, k), data, s))

        out_edge_info = []
        for u, v, k, data in out_edges:
            s = data.get("maxspeeds")[0] if data.get("maxspeeds") else None
            if s is not None:
                edge_speeds.append(s)
                out_edge_info.append(((u, v, k), data, s))

        if not edge_speeds:
            return

        unique_speeds = set(edge_speeds)
        if len(unique_speeds) == 2:
            counts = {s: edge_speeds.count(s) for s in unique_speeds}
            odd_speed = [s for s, count in counts.items() if count == 1]
            if odd_speed:
                odd_speed = odd_speed[0]
                common_speed = next(s for s in unique_speeds if s != odd_speed)

                for key, data, s in in_edge_info:
                    if s == odd_speed:
                        if not self._has_speed_sign_near_node(data, key[1]):
                            self._add_speed_sign(key[1], data, common_speed)
                        return

                for key, data, s in out_edge_info:
                    if s == odd_speed:
                        if not self._has_speed_sign_near_node(data, key[0]):
                            self._add_speed_sign(key[0], data, s)
                        return

        for oe_key, oe_data, s_out in out_edge_info:
            oe_u, oe_v, oe_k = oe_key
            needs_sign = False
            for ie_key, ie_data, s_in in in_edge_info:
                if s_in != s_out:
                    ie_u, ie_v, ie_k = ie_key
                    if ie_v == oe_u or (
                        internal_g.has_node(ie_v) and internal_g.has_node(oe_u) and nx.has_path(internal_g, ie_v, oe_u)
                    ):
                        needs_sign = True
                        break

            if needs_sign and not self._has_speed_sign_near_node(oe_data, oe_u):
                self._add_speed_sign(oe_u, oe_data, s_out)

    def _has_speed_sign_near_node(self, edge_data: dict, node_id: int) -> bool:
        signals = edge_data.get("signals", [])
        pos = self.graph.node_xy.get(node_id)
        if pos is None:
            return False
        for signal in signals:
            if (
                signal.kind == SignalKind.SPEED_SIGN
                or signal.type.startswith("DE:274")
                or signal.type.startswith("274")
            ):
                dist = math.hypot(signal.position[0] - pos[0], signal.position[1] - pos[1])
                if dist < 1.0:
                    return True
        return False

    def _add_speed_sign(self, node_id: int, edge_data: dict, speed: int):
        if "signals" not in edge_data:
            edge_data["signals"] = []

        position = self.graph.node_xy.get(node_id)
        if position is None:
            coords = self.graph.node_coords.get(node_id)
            if coords:
                position = self.graph.projector.project(coords[0], coords[1])

        if position:
            for s in edge_data["signals"]:
                if s.type == f"DE:274-{speed}" and s.position == position:
                    return

            edge_data["signals"].append(
                Signal(
                    type=f"DE:274-{speed}",
                    position=position,
                    kind=SignalKind.SPEED_SIGN,
                    mapped_on_way=True,
                )
            )
