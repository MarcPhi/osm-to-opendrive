from collections.abc import Callable

from helper import geometry
from helper.polyline import Polyline
from osmium import osm

DEFAULT_PARKING_LANE_WIDTH = 2.0


def _is_street_side_parking(tags) -> bool:
    return (tags.get("parking") or "").strip().lower() == "street_side"


def _is_closed_way(nodes: list[osm.NodeRef]) -> bool:
    return len(nodes) >= 4 and nodes[0].ref == nodes[-1].ref


def _ring_centroid(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    if len(points) < 3:
        return None
    lat = sum(p[0] for p in points) / len(points)
    lon = sum(p[1] for p in points) / len(points)
    return lat, lon


def collect_street_parking_way(
    way: osm.Way,
    street_parking_features: dict[str, dict],
    way_geom: list[tuple[float, float]],
) -> None:
    if not _is_street_side_parking(way.tags):
        return

    nodes = list(way.nodes)
    if not _is_closed_way(nodes):
        return

    centroid = _ring_centroid(way_geom)
    if centroid is None:
        return

    source_id = f"way:{way.id}"
    street_parking_features[source_id] = {
        "source_id": source_id,
        "centroid_lat": centroid[0],
        "centroid_lon": centroid[1],
        "outline_latlon": way_geom,
    }


def collect_street_parking_relation(
    relation: osm.Relation,
    street_parking_features: dict[str, dict],
    way_geometries: dict[int, list[tuple[float, float]]],
) -> None:
    relation_type = (relation.tags.get("type") or "").strip().lower()
    if relation_type != "multipolygon" or not _is_street_side_parking(relation.tags):
        return

    outer_points: list[tuple[float, float]] = []
    for member in relation.members:
        if member.type != "w":
            continue
        if member.role not in {"", "outer"}:
            continue
        coords = way_geometries.get(member.ref)
        if not coords:
            continue
        outer_points.extend(coords)

    centroid = _ring_centroid(outer_points)
    if centroid is None:
        return

    source_id = f"relation:{relation.id}"
    street_parking_features[source_id] = {
        "source_id": source_id,
        "centroid_lat": centroid[0],
        "centroid_lon": centroid[1],
        "outline_latlon": outer_points,
    }


def map_street_parking_to_edges(
    street_parking_features: dict[str, dict],
    projector,
    iter_edge_pairs: Callable,
    max_distance: float = 30.0,
) -> None:
    edge_pairs = list(iter_edge_pairs())

    def best_segment_for_point(
        point_xy: tuple[float, float],
        polyline: Polyline,
    ) -> tuple[int, float, float] | None:
        best_idx = -1
        best_dist = float("inf")
        best_signed_lat = 0.0
        for i in range(len(polyline) - 1):
            p0 = polyline[i]
            p1 = polyline[i + 1]
            _t, proj_x, proj_y, signed_lat = geometry.project_point_to_segment_signed(point_xy, p0, p1)
            dist = ((point_xy[0] - proj_x) ** 2 + (point_xy[1] - proj_y) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_idx = i
                best_signed_lat = signed_lat

        if best_idx < 0:
            return None
        return best_idx, best_dist, best_signed_lat

    def point_s_and_signed_lat(
        point_xy: tuple[float, float],
        polyline: list[tuple[float, float]],
    ) -> tuple[float, float, float] | None:
        cumulative_s = [0.0]
        for i in range(len(polyline) - 1):
            p0 = polyline[i]
            p1 = polyline[i + 1]
            seg_len = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5
            cumulative_s.append(cumulative_s[-1] + seg_len)

        best_dist = float("inf")
        best_s = 0.0
        best_signed_lat = 0.0
        for i in range(len(polyline) - 1):
            p0 = polyline[i]
            p1 = polyline[i + 1]
            t, proj_x, proj_y, signed_lat = geometry.project_point_to_segment_signed(point_xy, p0, p1)
            dist = ((point_xy[0] - proj_x) ** 2 + (point_xy[1] - proj_y) ** 2) ** 0.5
            if dist < best_dist:
                seg_len = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5
                best_dist = dist
                best_s = cumulative_s[i] + max(0.0, min(1.0, t)) * seg_len
                best_signed_lat = signed_lat

        return best_s, best_dist, best_signed_lat

    def normalize_series(values, length: int, default_value):
        if values is None:
            return [default_value] * length
        result = list(values)
        if not result:
            return [default_value] * length
        if len(result) < length:
            result.extend([result[-1]] * (length - len(result)))
        return result[:length]

    def ensure_parking_series(edge_data: dict) -> None:
        segment_count = len(edge_data.get("lane_types", []))
        if segment_count <= 0:
            return

        edge_data["right_parking_counts"] = normalize_series(edge_data.get("right_parking_counts"), segment_count, 0)
        edge_data["left_parking_counts"] = normalize_series(edge_data.get("left_parking_counts"), segment_count, 0)
        edge_data["right_parking_widths"] = normalize_series(
            edge_data.get("right_parking_widths"), segment_count, DEFAULT_PARKING_LANE_WIDTH
        )
        edge_data["left_parking_widths"] = normalize_series(
            edge_data.get("left_parking_widths"), segment_count, DEFAULT_PARKING_LANE_WIDTH
        )

    def ensure_parking_intervals(edge_data: dict, side: str) -> list[dict]:
        key = "right_parking_intervals" if side == "right" else "left_parking_intervals"
        intervals = edge_data.get(key)
        if intervals is None:
            intervals = []
            edge_data[key] = intervals
        return intervals

    def add_parking_interval(edge_data: dict, side: str, s_start: float, s_end: float, width: float) -> None:
        polyline = edge_data["center_polyline"]

        total_length = 0.0
        for i in range(len(polyline) - 1):
            p0 = polyline[i]
            p1 = polyline[i + 1]
            total_length += ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5

        if total_length <= 1e-6:
            return

        s0 = max(0.0, min(s_start, total_length))
        s1 = max(0.0, min(s_end, total_length))
        if s1 < s0:
            s0, s1 = s1, s0
        if s1 - s0 <= 0.1:
            return

        intervals = ensure_parking_intervals(edge_data, side)
        intervals.append(
            {
                "s_start": s0,
                "s_end": s1,
                "width": max(float(width), DEFAULT_PARKING_LANE_WIDTH),
            }
        )

    def set_lane_range(edge_data: dict, side: str, seg_start: int, seg_end: int) -> None:
        ensure_parking_series(edge_data)
        segment_count = len(edge_data.get("lane_types", []))
        if segment_count <= 0:
            return

        s0 = max(0, min(seg_start, segment_count - 1))
        s1 = max(0, min(seg_end, segment_count - 1))
        if s1 < s0:
            s0, s1 = s1, s0

        if side == "right":
            for i in range(s0, s1 + 1):
                edge_data["right_parking_counts"][i] = max(1, int(edge_data["right_parking_counts"][i]))
                edge_data["right_parking_widths"][i] = max(
                    float(edge_data["right_parking_widths"][i]), DEFAULT_PARKING_LANE_WIDTH
                )
        else:
            for i in range(s0, s1 + 1):
                edge_data["left_parking_counts"][i] = max(1, int(edge_data["left_parking_counts"][i]))
                edge_data["left_parking_widths"][i] = max(
                    float(edge_data["left_parking_widths"][i]), DEFAULT_PARKING_LANE_WIDTH
                )

    def project_feature_interval_to_edge(
        edge_data: dict,
        points_xy: list[tuple[float, float]],
        max_proj_distance: float,
    ) -> tuple[float, float] | None:
        polyline = edge_data["center_polyline"]

        projected_s: list[float] = []
        for point_xy in points_xy:
            s_info = point_s_and_signed_lat(point_xy, polyline)
            if s_info is None:
                continue
            s_pos, dist, _signed_lat = s_info
            if dist <= max_proj_distance:
                projected_s.append(s_pos)

        if not projected_s:
            return None

        return min(projected_s), max(projected_s)

    for feature in street_parking_features.values():
        anchor_xy = projector.project(feature["centroid_lat"], feature["centroid_lon"])
        outline_xy = [projector.project(lat, lon) for lat, lon in feature.get("outline_latlon", [])]
        if len(outline_xy) < 3:
            continue

        best_match = None
        best_score = float("inf")
        for edge, opp in edge_pairs:
            edge_data = edge[3]
            polyline = edge_data["center_polyline"]

            seg_info = best_segment_for_point(anchor_xy, polyline)
            if seg_info is None:
                continue

            seg_idx, distance, signed_lat = seg_info
            if distance > max_distance:
                continue

            if distance < best_score:
                best_score = distance
                best_match = {
                    "edge": edge,
                    "opp": opp,
                    "seg_idx": seg_idx,
                    "signed_lat": signed_lat,
                }

        if best_match is None:
            continue

        edge = best_match["edge"]
        opp = best_match["opp"]
        edge_data = edge[3]

        anchor_s_info = point_s_and_signed_lat(anchor_xy, edge_data["center_polyline"])
        if anchor_s_info is None:
            continue

        anchor_s, _anchor_dist, anchor_signed_lat = anchor_s_info

        is_right_of_edge = anchor_signed_lat < 0.0
        if is_right_of_edge:
            interval = project_feature_interval_to_edge(edge_data, outline_xy, max_distance * 1.5)
            if interval is None:
                interval = (anchor_s, anchor_s)
            add_parking_interval(edge_data, "right", interval[0], interval[1], DEFAULT_PARKING_LANE_WIDTH)

            seg_info = best_segment_for_point(anchor_xy, edge_data["center_polyline"])
            if seg_info is not None:
                set_lane_range(edge_data, "right", seg_info[0], seg_info[0])
        else:
            if opp is not None:
                opp_data = opp[3]
                interval = project_feature_interval_to_edge(opp_data, outline_xy, max_distance * 1.5)
                if interval is not None:
                    add_parking_interval(opp_data, "right", interval[0], interval[1], DEFAULT_PARKING_LANE_WIDTH)

                seg_info = best_segment_for_point(anchor_xy, opp_data["center_polyline"])
                if seg_info is not None:
                    set_lane_range(opp_data, "right", seg_info[0], seg_info[0])
            else:
                interval = project_feature_interval_to_edge(edge_data, outline_xy, max_distance * 1.5)
                if interval is None:
                    interval = (anchor_s, anchor_s)
                add_parking_interval(edge_data, "left", interval[0], interval[1], DEFAULT_PARKING_LANE_WIDTH)

                seg_info = best_segment_for_point(anchor_xy, edge_data["center_polyline"])
                if seg_info is not None:
                    set_lane_range(edge_data, "left", seg_info[0], seg_info[0])
