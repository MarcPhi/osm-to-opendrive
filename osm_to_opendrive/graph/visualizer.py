import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.patches import Polygon

from ..helper.polyline import Polyline

logger = logging.getLogger(__name__)


class GraphVisualizer:
    def __init__(self, graph):
        self.graph = graph

    def create_figure(self, figsize=(12, 12)):
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_aspect("equal")
        return fig, ax

    def draw_nodes(self, ax, color="black", size=15, zorder=4):
        x_coords = []
        y_coords = []
        for node_id in self.graph.nodes():
            if node_id in self.graph.node_xy:
                x, y = self.graph.node_xy[node_id]
                x_coords.append(x)
                y_coords.append(y)
        if x_coords:
            ax.scatter(x_coords, y_coords, c=color, s=size, zorder=zorder, label="Nodes")

    def draw_center_lines(self, ax, color="blue", linewidth=1.5, linestyle="-", zorder=2):
        drawn_label = False
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            if "center_polyline" in data:
                pts = data["center_polyline"].points
                if len(pts) > 0:
                    label = "Center Lines" if not drawn_label else None
                    ax.plot(
                        pts[:, 0],
                        pts[:, 1],
                        color=color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        zorder=zorder,
                        label=label,
                    )
                    drawn_label = True

    def draw_trimmed_center_lines(self, ax, color="cyan", linewidth=1.5, linestyle="-", zorder=3):
        drawn_label = False
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            if "center_polyline" in data:
                poly: Polyline = data["center_polyline"]
                start_trim = data.get("start_trim", 0.0)
                end_trim = data.get("end_trim", 0.0)
                length = poly.length()

                if start_trim + end_trim < length and length > 0.0:
                    try:
                        sliced_poly = poly.slice(start_trim, length - end_trim)
                        pts = sliced_poly.points
                        if len(pts) > 0:
                            label = "Trimmed Center Lines" if not drawn_label else None
                            ax.plot(
                                pts[:, 0],
                                pts[:, 1],
                                color=color,
                                linewidth=linewidth,
                                linestyle=linestyle,
                                zorder=zorder,
                                label=label,
                            )
                            drawn_label = True
                    except Exception:
                        logger.exception("Error occurred while slicing polyline")

    def draw_road_outlines(self, ax, color="gray", linewidth=1.0, linestyle="--", zorder=1):
        drawn_label = False
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            for key in ["left_outer_polyline", "right_outer_polyline"]:
                if key in data:
                    poly = data[key]
                    if poly is not None and len(poly) > 0:
                        pts = poly.points
                        label = "Road Outlines" if not drawn_label else None
                        ax.plot(
                            pts[:, 0],
                            pts[:, 1],
                            color=color,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            zorder=zorder,
                            label=label,
                        )
                        drawn_label = True

    def draw_junction_shapes(self, ax, facecolor="red", edgecolor="darkred", alpha=0.3, zorder=1):
        drawn_label = False
        for group in self.graph.junction_groups:
            if group.shape is not None and len(group.shape) >= 3:
                label = "Junction Shapes" if not drawn_label else None
                poly = Polygon(
                    group.shape,
                    closed=True,
                    facecolor=facecolor,
                    edgecolor=edgecolor,
                    alpha=alpha,
                    zorder=zorder,
                    label=label,
                )
                ax.add_patch(poly)
                drawn_label = True

    def draw_lane_center_lines(self, ax, linewidth=1.0, linestyle=":", zorder=3):
        """
        Forward lines are blue, backward lines are orange.
        """
        drawn_blue = False
        drawn_orange = False
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            if "center_polyline" in data and "lane_widths" in data and "left_outer_offsets" in data:
                center_poly = data["center_polyline"]
                lane_widths = data["lane_widths"]
                left_outer_offsets = data["left_outer_offsets"]

                if not lane_widths:
                    continue

                is_forward = u < v
                color = "blue" if is_forward else "orange"

                max_lanes = max(len(w) for w in lane_widths)
                for lane_idx in range(max_lanes):
                    segment_offsets = []
                    for i in range(len(lane_widths)):
                        widths = lane_widths[i]
                        left_outer = left_outer_offsets[i]
                        if lane_idx >= len(widths):
                            offset = left_outer - sum(widths)
                        else:
                            offset = left_outer - sum(widths[:lane_idx]) - 0.5 * widths[lane_idx]
                        segment_offsets.append(offset)

                    try:
                        lane_poly = center_poly.offset_polyline_variable(segment_offsets)

                        current_line = []
                        for i in range(len(lane_widths)):
                            if lane_idx < len(lane_widths[i]):
                                if not current_line:
                                    current_line.append(lane_poly.points[i])
                                current_line.append(lane_poly.points[i + 1])
                            else:
                                if len(current_line) > 1:
                                    pts = np.array(current_line)
                                    label = None
                                    if is_forward and not drawn_blue:
                                        label = "Lane Center Lines (Forward)"
                                        drawn_blue = True
                                    elif not is_forward and not drawn_orange:
                                        label = "Lane Center Lines (Backward)"
                                        drawn_orange = True
                                    ax.plot(
                                        pts[:, 0],
                                        pts[:, 1],
                                        color=color,
                                        linewidth=linewidth,
                                        linestyle=linestyle,
                                        zorder=zorder,
                                        label=label,
                                    )
                                current_line = []

                        if len(current_line) > 1:
                            pts = np.array(current_line)
                            label = None
                            if is_forward and not drawn_blue:
                                label = "Lane Center Lines (Forward)"
                                drawn_blue = True
                            elif not is_forward and not drawn_orange:
                                label = "Lane Center Lines (Backward)"
                                drawn_orange = True
                            ax.plot(
                                pts[:, 0],
                                pts[:, 1],
                                color=color,
                                linewidth=linewidth,
                                linestyle=linestyle,
                                zorder=zorder,
                                label=label,
                            )
                    except Exception:
                        logger.exception("Error occurred while plotting lane center lines")

    def draw_lane_areas(self, ax, alpha=0.5, zorder=0):
        lane_color_map = {
            "driving": cm.Greys,
            "sidewalk": cm.Greens,
            "biking": cm.Reds,
            "parking": cm.Blues,
            "shoulder": cm.Oranges,
            "none": cm.Purples,
            "restricted": cm.YlOrRd,
            "stop": cm.Reds,
            "mwyEntry": cm.Blues,
            "mwyExit": cm.Blues,
            "special1": cm.Purples,
            "special2": cm.Purples,
            "special3": cm.Purples,
            "roadWorks": cm.YlOrBr,
            "tram": cm.RdPu,
            "rail": cm.RdPu,
            "entry": cm.Blues,
            "exit": cm.Blues,
            "offRamp": cm.Blues,
            "onRamp": cm.Blues,
            "connectingRamp": cm.Blues,
            "bus": cm.YlGnBu,
            "taxi": cm.YlGnBu,
            "HOV": cm.YlGnBu,
        }

        drawn_types = set()

        for u, v, k, data in self.graph.edges(keys=True, data=True):
            if "center_polyline" in data and "lane_widths" in data and "left_outer_offsets" in data:
                center_poly = data["center_polyline"]
                lane_widths = data["lane_widths"]
                left_outer_offsets = data["left_outer_offsets"]
                lane_types = data.get("lane_types")

                if not lane_widths:
                    continue

                max_lanes = max(len(w) for w in lane_widths)

                for lane_idx in range(max_lanes):
                    left_offsets = []
                    right_offsets = []
                    for i in range(len(lane_widths)):
                        widths = lane_widths[i]
                        left_outer = left_outer_offsets[i]

                        if lane_idx >= len(widths):
                            l_off = left_outer - sum(widths)
                            r_off = l_off
                        else:
                            l_off = left_outer - sum(widths[:lane_idx])
                            r_off = l_off - widths[lane_idx]

                        left_offsets.append(l_off)
                        right_offsets.append(r_off)

                    try:
                        left_poly = center_poly.offset_polyline_variable(left_offsets)
                        right_poly = center_poly.offset_polyline_variable(right_offsets)

                        for i in range(len(lane_widths)):
                            if lane_idx < len(lane_widths[i]):
                                lane_type = "driving"
                                if lane_types and i < len(lane_types) and lane_idx < len(lane_types[i]):
                                    lane_type = lane_types[i][lane_idx]

                                cmap = lane_color_map.get(lane_type, cm.Greys)

                                num_lanes_in_seg = len(lane_widths[i])
                                if num_lanes_in_seg <= 1:
                                    color = cmap(0.5)
                                else:
                                    color = cmap(0.3 + 0.6 * (lane_idx / (num_lanes_in_seg - 1)))

                                pts = [
                                    left_poly.points[i],
                                    left_poly.points[i + 1],
                                    right_poly.points[i + 1],
                                    right_poly.points[i],
                                ]

                                label = None
                                if lane_type not in drawn_types:
                                    label = f"Lane Area ({lane_type})"
                                    drawn_types.add(lane_type)

                                poly = Polygon(
                                    pts,
                                    closed=True,
                                    facecolor=color,
                                    edgecolor="none",
                                    alpha=alpha,
                                    zorder=zorder,
                                    label=label,
                                )
                                ax.add_patch(poly)
                    except Exception:
                        logger.exception("Error occurred while plotting lane areas")

    def draw_all(self, ax):
        self.draw_junction_shapes(ax)
        self.draw_lane_areas(ax)
        self.draw_road_outlines(ax)
        self.draw_center_lines(ax)
        self.draw_lane_center_lines(ax)
        self.draw_nodes(ax)

    def add_legend(self, ax):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels)

    def show(self):
        plt.show()
