import numpy as np


class Polyline:
    def __init__(self, points):
        if len(points) < 2:
            raise ValueError("A polyline must have at least two points.")
        self.points = np.asarray(points, dtype=np.float64)

    def __getitem__(self, index):
        return self.points[index]

    def __setitem__(self, index, value):
        self.points[index] = value

    def __len__(self):
        return len(self.points)

    def __iter__(self):
        return iter(self.points)

    def __add__(self, other):
        if isinstance(other, Polyline):
            return Polyline(np.vstack([self.points, other.points]))
        elif isinstance(other, (list, tuple, np.ndarray)):
            return Polyline(np.vstack([self.points, np.asarray(other)]))
        return NotImplemented

    def __radd__(self, other):
        if isinstance(other, (list, tuple, np.ndarray)):
            return Polyline(np.vstack([np.asarray(other), self.points]))
        return NotImplemented

    def length(self) -> float:
        diff = np.diff(self.points, axis=0)
        return float(np.sum(np.sqrt(np.sum(diff**2, axis=1))))

    def reversed(self) -> "Polyline":
        return Polyline(self.points[::-1].copy())

    def snap_point(self, point: np.ndarray) -> tuple[np.ndarray, float]:
        min_distance, best_proj, best_t, current_t = float("inf"), self.points[0], 0.0, 0.0
        for i in range(len(self.points) - 1):
            p1, p2 = self.points[i], self.points[i + 1]
            segment_length = np.linalg.norm(p2 - p1)
            if segment_length == 0:
                continue
            v = (p2 - p1) / segment_length
            t = max(0, min(segment_length, np.dot(point - p1, v)))
            proj = p1 + t * v
            distance = np.linalg.norm(point - proj)
            if distance < min_distance:
                min_distance = distance
                best_proj = proj
                best_t = current_t + t
            current_t += segment_length
        return best_proj, float(best_t)

    def interpolate(self, distance: float) -> tuple[np.ndarray, np.ndarray]:
        """Returns the point and tangent vector at a given distance"""
        curr_d = 0.0
        for i in range(len(self.points) - 1):
            p1, p2 = self.points[i], self.points[i + 1]
            seg_len = np.linalg.norm(p2 - p1)
            if curr_d + seg_len >= distance - 1e-4:
                t = (distance - curr_d) / seg_len if seg_len > 0 else 0
                return p1 + t * (p2 - p1), (p2 - p1) / seg_len if seg_len > 0 else np.array([1.0, 0.0])
            curr_d += seg_len
        p1, p2 = self.points[-2], self.points[-1]
        return self.points[-1], (p2 - p1) / np.linalg.norm(p2 - p1)

    def slice(self, start_distance: float, end_distance: float) -> "Polyline":
        pt1, _ = self.interpolate(start_distance)
        pt2, _ = self.interpolate(end_distance)
        diffs = self.points[1:] - self.points[:-1]
        seg_lengths = np.sqrt(np.sum(diffs**2, axis=1))
        cum_dist = np.concatenate(([0], np.cumsum(seg_lengths)))

        start_d, end_d = min(start_distance, end_distance), max(start_distance, end_distance)
        mask = (cum_dist > start_d + 1e-4) & (cum_dist < end_d - 1e-4)
        mid_points = self.points[mask]

        if start_distance > end_distance:
            mid_points = mid_points[::-1]

        new_nodes = np.vstack([pt1, mid_points, pt2])
        return Polyline(new_nodes)

    def find_intersections(self, polyline: "Polyline") -> list[np.ndarray]:
        intersections = []
        nodes1 = self.points
        nodes2 = polyline

        for i in range(len(nodes1) - 1):
            a1, a2 = nodes1[i], nodes1[i + 1]
            min_a = np.minimum(a1, a2)
            max_a = np.maximum(a1, a2)

            for j in range(len(nodes2) - 1):
                b1, b2 = nodes2[j], nodes2[j + 1]
                min_b = np.minimum(b1, b2)
                max_b = np.maximum(b1, b2)

                if np.all(max_a >= min_b) and np.all(max_b >= min_a):
                    pt = intersect_segments(a1, a2, b1, b2)
                    if pt is not None:
                        intersections.append(pt)
        return intersections

    def find_last_intersection(self, other: "Polyline") -> np.ndarray | None:
        """Finds the intersection closest to the end of both polylines."""
        for i in range(len(self) - 2, -1, -1):
            for j in range(len(other) - 2, -1, -1):
                inter = intersect_segments(self[i], self[i + 1], other[j], other[j + 1])
                if inter is not None:
                    return inter
        return None

    def line_intersect(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        x1, y1 = p1
        x2, y2 = p2
        best_intersection, min_dist = None, float("inf")
        for i in range(len(self.points) - 1):
            p3, p4 = self.points[i], self.points[i + 1]
            x3, y3 = p3
            x4, y4 = p4
            denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(denom) < 1e-6:
                continue
            u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
            if 0 <= u <= 1:
                inter = p3 + u * (p4 - p3)
                d = np.linalg.norm(inter - p1)
                if d < min_dist:
                    min_dist, best_intersection = d, inter
        return best_intersection if best_intersection is not None else self.points[0]

    def get_effective_dir(self) -> np.ndarray:
        """Calculates the general heading of the polyline, ignoring the very first point if possible."""
        if len(self.points) >= 3:
            v = self.points[-1] - self.points[1]
        else:
            v = self.points[-1] - self.points[0]

        norm = np.linalg.norm(v)
        if norm < 1e-9:
            return np.array([1.0, 0.0])
        return v / norm

    def get_segment_lengths(self) -> np.ndarray:
        """Returns the lengths of each segment in the polyline."""
        diffs = self.points[1:] - self.points[:-1]
        return np.sqrt(np.sum(diffs**2, axis=1))

    def get_cumulative_lengths(self) -> np.ndarray:
        """Returns the cumulative lengths at each point in the polyline."""
        segment_lengths = self.get_segment_lengths()
        return np.concatenate(([0], np.cumsum(segment_lengths)))

    def project_distance_from(self, other: "Polyline", distance_on_other: float) -> float:
        """Projects a point at a given distance on another polyline onto this one and returns the distance."""
        p, _ = other.interpolate(distance_on_other)
        _, d = self.snap_point(p)
        return d

    def offset_polyline_variable(self, segment_offsets: list[float]) -> "Polyline":
        """Returns a new Polyline offset by a variable amount per segment."""
        points = self.points
        segment_count = len(points) - 1
        if segment_count <= 0:
            return Polyline(points.copy())

        if not segment_offsets:
            offsets = np.zeros(segment_count)
        elif len(segment_offsets) < segment_count:
            offsets = np.pad(segment_offsets, (0, segment_count - len(segment_offsets)), mode="edge")
        elif len(segment_offsets) > segment_count:
            offsets = np.array(segment_offsets[:segment_count])
        else:
            offsets = np.array(segment_offsets)

        def segment_left_normal(p0, p1):
            d = p1 - p0
            length = np.linalg.norm(d)
            if length == 0.0:
                return np.array([0.0, 0.0])
            return np.array([-d[1] / length, d[0] / length])

        def normalize(v):
            length = np.linalg.norm(v)
            if length == 0.0:
                return np.array([0.0, 0.0])
            return v / length

        seg_normals = [segment_left_normal(points[i], points[i + 1]) for i in range(segment_count)]

        out_points = []
        for i, p in enumerate(points):
            if i == 0:
                n = seg_normals[0]
                offset = offsets[0]
            elif i == len(points) - 1:
                n = seg_normals[-1]
                offset = offsets[-1]
            else:
                n_prev = seg_normals[i - 1]
                n_next = seg_normals[i]
                n = normalize(n_prev + n_next)
                if np.all(n == 0.0):
                    n = n_next if not np.all(n_next == 0.0) else n_prev
                offset = 0.5 * (offsets[i - 1] + offsets[i])

            out_points.append(p + offset * n)

        return Polyline(out_points)

    def offset_polyline_variable_hard(self, segment_offsets: list[float]) -> "Polyline":
        """Returns a new Polyline offset by a variable amount per segment with hard straight joints."""
        points = self.points
        segment_count = len(points) - 1
        offsets = np.array(segment_offsets)

        def segment_left_normal(p0, p1):
            d = p1 - p0
            length = np.linalg.norm(d)
            if length == 0.0:
                return np.array([0.0, 0.0])
            return np.array([-d[1] / length, d[0] / length])

        seg_normals = [segment_left_normal(points[i], points[i + 1]) for i in range(segment_count)]

        out_points = []

        for i in range(segment_count):
            p_start = points[i]
            p_end = points[i + 1]
            n = seg_normals[i]
            offset = offsets[i]

            offset_p_start = p_start + offset * n
            offset_p_end = p_end + offset * n

            if not out_points or not np.allclose(out_points[-1], offset_p_start, atol=1e-9):
                out_points.append(offset_p_start)

            out_points.append(offset_p_end)

        return Polyline(out_points)

    def smooth(self, iterations: int = 1) -> "Polyline":
        """Smooths the polyline using Chaikin's corner-cutting algorithm."""
        if len(self.points) < 3 or iterations < 1:
            return Polyline(self.points.copy())

        current_points = self.points
        for _ in range(iterations):
            p0 = current_points[:-1]
            p1 = current_points[1:]
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            qr = np.empty((len(q) * 2, 2))
            qr[0::2] = q
            qr[1::2] = r
            current_points = np.vstack([current_points[0], qr, current_points[-1]])

        return Polyline(current_points)

    def simplify(self, angle_tolerance: float = 1e-5, dist_tolerance: float = 1e-4) -> "Polyline":
        if len(self.points) <= 2:
            return Polyline(self.points.copy())

        cleaned = [self.points[0]]
        for p in self.points[1:]:
            if np.linalg.norm(p - cleaned[-1]) > dist_tolerance:
                cleaned.append(p)

        if len(cleaned) < 2:
            return Polyline([self.points[0], self.points[-1]])

        merged = [cleaned[0]]
        for i in range(1, len(cleaned) - 1):
            p_prev = merged[-1]
            p_curr = cleaned[i]
            p_next = cleaned[i + 1]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            h1 = np.arctan2(v1[1], v1[0])
            h2 = np.arctan2(v2[1], v2[0])
            diff = abs(h1 - h2)
            diff = min(diff, 2 * np.pi - diff)
            if diff >= angle_tolerance:
                merged.append(p_curr)
        merged.append(cleaned[-1])

        return Polyline(merged)


def intersect_rays(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    if abs(cross) < 1e-6:
        return fallback
    dp = p2 - p1
    t = (dp[0] * v2[1] - dp[1] * v2[0]) / cross
    if t < -1.0:
        return fallback
    return p1 + t * v1


def intersect_segments(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> np.ndarray | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * (p2 - p1)
    return None
