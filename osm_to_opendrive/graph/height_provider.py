from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from shapely.geometry import LineString
from shapely.strtree import STRtree


@dataclass
class HighwayWayInfo:
    id: int
    node_ids: list[int]
    tags: dict[str, str]


class HeightProvider(Protocol):
    def build_way_heights(
        self,
        way_infos: dict[int, HighwayWayInfo],
        node_xy: dict[int, tuple[float, float]],
    ) -> dict[int, tuple[float, bool]]:
        """Return per-way (height_m, is_fixed) mapping."""


class LayerTagHeightProvider:
    def __init__(self, layer_step_m: float = 5.0):
        self.layer_step_m = layer_step_m

    def build_way_heights(
        self,
        way_infos: dict[int, HighwayWayInfo],
        node_xy: dict[int, tuple[float, float]],
    ) -> dict[int, tuple[float, bool]]:
        way_heights: dict[int, tuple[float, bool]] = {}
        for way_id, way in way_infos.items():
            raw_layer = way.tags.get("layer")
            layer_tagged = raw_layer is not None
            layer = 0
            if raw_layer is not None:
                try:
                    layer = int(raw_layer)
                except (TypeError, ValueError):
                    layer = 0
            way_heights[way_id] = (float(layer) * self.layer_step_m, layer_tagged)
        return way_heights


class BridgeOverRoadHeightProvider:
    def __init__(self, layer_step_m: float = 5.0):
        self.layer_step_m = layer_step_m

    @staticmethod
    def _is_bridge(tags: dict[str, str]) -> bool:
        bridge = (tags.get("bridge") or "").lower()
        if bridge and bridge not in {"no", "false", "0"}:
            return True
        return (tags.get("man_made") or "").lower() == "bridge"

    @staticmethod
    def _is_tunnel(tags: dict[str, str]) -> bool:
        tunnel = (tags.get("tunnel") or "").lower()
        return tunnel and tunnel not in {"no", "0", "building_passage", "avalanche_protector"}

    @staticmethod
    def _parse_layer(tags: dict[str, str]) -> int:
        raw_layer = tags.get("layer")
        if raw_layer is None:
            return 0
        try:
            return int(raw_layer)
        except (TypeError, ValueError):
            return 0

    def build_way_heights(
        self,
        way_infos: dict[int, HighwayWayInfo],
        node_xy: dict[int, tuple[float, float]],
    ) -> dict[int, tuple[float, bool]]:
        way_heights: dict[int, tuple[float, bool]] = {way_id: (0.0, False) for way_id in way_infos}

        geom_way_ids: list[int] = []
        geoms: list[LineString] = []
        ref_nodes: dict[int, set[int]] = {}

        for way_id, way in way_infos.items():
            coords = [node_xy[nid] for nid in way.node_ids if nid in node_xy]
            if len(coords) < 2:
                continue
            geom_way_ids.append(way_id)
            geoms.append(LineString(coords))
            ref_nodes[way_id] = set(way.node_ids)

        if not geoms:
            return way_heights

        tree = STRtree(geoms)

        for idx, geom in enumerate(geoms):
            way_id = geom_way_ids[idx]
            way = way_infos[way_id]

            is_bridge = self._is_bridge(way.tags)
            is_tunnel = self._is_tunnel(way.tags)
            if not is_bridge and not is_tunnel:
                continue

            layer = self._parse_layer(way.tags)
            if layer == 0:
                continue

            candidate_indices = tree.query(geom)
            intersects_other_road = False
            for cand_idx in candidate_indices:
                other_idx = int(cand_idx)
                if other_idx == idx:
                    continue

                other_way_id = geom_way_ids[other_idx]
                other_geom = geoms[other_idx]
                if not geom.intersects(other_geom):
                    continue

                if ref_nodes.get(way_id, set()).intersection(ref_nodes.get(other_way_id, set())):
                    continue

                intersects_other_road = True
                break

            if intersects_other_road:
                way_heights[way_id] = (float(layer) * self.layer_step_m, True)

        return way_heights
