import logging
import math
import re
from dataclasses import dataclass, field
from enum import StrEnum

from osmium import osm

logger = logging.getLogger(__name__)

HIGHWAY_DEFAULTS = {
    "motorway": {"maxspeed": 130, "lanes": 2, "oneway": True, "lane_width": 3.5},
    "motorway_link": {"maxspeed": 60, "lanes": 1, "oneway": True, "lane_width": 3.5},
    "trunk": {"maxspeed": 100, "lanes": 2, "oneway": False, "lane_width": 3.5},
    "trunk_link": {"maxspeed": 60, "lanes": 1, "oneway": False, "lane_width": 3.5},
    "primary": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.5},
    "primary_link": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.5},
    "secondary": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.25},
    "secondary_link": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.25},
    "tertiary": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.0},
    "tertiary_link": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.0},
    "residential": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.0},
    "living_street": {"maxspeed": 10, "lanes": 1, "oneway": False, "lane_width": 3.0},
    "unclassified": {"maxspeed": 50, "lanes": 1, "oneway": False, "lane_width": 3.0},
    # "service": {"maxspeed": 20, "lanes": 1, "oneway": False, "lane_width": 2.6, "forbidden": True},
}

MAXSPEED_UNLIMITED_VALUE = 130

DEFAULT_PARKING_LANE_WIDTH = 2.0

DEFAULT_PARKING_LANE_ORIENTATION = "parallel"
DEFAULT_PARKING_ORIENTATION_WIDTHS = {
    "parallel": 2.0,
    "diagonal": 2.8,
    "perpendicular": 3.4,
}

MINIMUM_DRIVING_LANE_WIDTH = 2.5


def value_to_int(value: str, default=None):
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def value_to_float(value: str, default=None):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def length_value_to_float(value: str, default=None):
    try:
        val_str = str(value).strip().lower()
        multipliers = {
            "km": 1000.0,
            "cm": 0.01,
            "mm": 0.001,
            "mi": 1609.344,
            "nmi": 1852.0,
            "yd": 0.9144,
            "ft": 0.3048,
            "'": 0.3048,
            "in": 0.0254,
            '"': 0.0254,
            "m": 1.0,
        }
        for unit, multiplier in multipliers.items():
            if val_str.endswith(unit):
                num_str = val_str[: -len(unit)].strip()
                return float(num_str) * multiplier
        return float(val_str)
    except (ValueError, TypeError, AttributeError):
        return default


class TurnDirection(StrEnum):
    NONE = "none"
    THROUGH = "through"
    LEFT = "left"
    RIGHT = "right"
    SLIGHT_LEFT = "slight_left"
    SLIGHT_RIGHT = "slight_right"
    SHARP_LEFT = "sharp_left"
    SHARP_RIGHT = "sharp_right"
    REVERSE = "reverse"
    MERGE_TO_LEFT = "merge_to_left"
    MERGE_TO_RIGHT = "merge_to_right"
    # TODO slide_left, slide_right


class LaneType(StrEnum):
    NONE = "none"
    DRIVING = "driving"
    BICYCLE = "biking"
    PARKING = "parking"
    BUS = "bus"


class ParkingLaneTagValue(StrEnum):
    NONE = "none"
    STREET_SIDE = "street_side"


@dataclass
class LaneInfo:
    forward_lanes: list[LaneType] = field(default_factory=list)
    backward_lanes: list[LaneType] = field(default_factory=list)
    forward_widths: list[float] = field(default_factory=list)
    backward_widths: list[float] = field(default_factory=list)
    forward_maxspeed: int = 50
    backward_maxspeed: int = 50
    forward_turns: list[set[TurnDirection]] | None = None
    backward_turns: list[set[TurnDirection]] | None = None
    placement: str | None = None
    placement_forward: str | None = None
    placement_backward: str | None = None
    forward_left_outer_offset: float = 0.0
    forward_right_outer_offset: float = 0.0
    backward_left_outer_offset: float = 0.0
    backward_right_outer_offset: float = 0.0
    roundabout: bool = False


PLACEMENT_PATTERN = re.compile(r"^(left_of|middle_of|right_of):(\d+)$")


def estimate_direction_outer_offsets(
    direction_widths: list[float], opposite_widths: list[float]
) -> tuple[float, float]:
    if not direction_widths:
        return (0.0, 0.0)

    total_opposite = sum(opposite_widths)
    total_direction = sum(direction_widths)
    right_outer = -0.5 * (total_direction + total_opposite)
    left_outer = right_outer + total_direction
    return (left_outer, right_outer)


def parse_placement_position_from_left(tag_value: str | None, widths: list[float]) -> float | None:
    if not tag_value or not widths:
        return None

    match = PLACEMENT_PATTERN.match(tag_value.strip().lower())
    if not match:
        return None

    kind = match.group(1)
    lane_index = int(match.group(2))
    if lane_index < 1 or lane_index > len(widths):
        return None

    x = sum(widths[: lane_index - 1])
    if kind == "left_of":
        return x
    if kind == "middle_of":
        return x + 0.5 * widths[lane_index - 1]
    return x + widths[lane_index - 1]


def directional_outer_offsets_from_placement(tag_value: str | None, widths: list[float]) -> tuple[float, float] | None:
    x_from_left = parse_placement_position_from_left(tag_value, widths)
    if x_from_left is None:
        return None

    left_outer = x_from_left
    right_outer = x_from_left - sum(widths)
    return (left_outer, right_outer)


def parse_turn_lanes(tag_value: str | None, expected_lanes: int) -> list[set[TurnDirection]] | None:
    if not tag_value:
        return None
    lanes = tag_value.split("|")
    if len(lanes) != expected_lanes:
        return None

    result = []
    for lane in lanes:
        turns = set()
        for turn in lane.split(";"):
            try:
                turns.add(TurnDirection(turn.strip().lower()))
            except ValueError:
                turns.add(TurnDirection.NONE)
        result.append(turns)
    return result


def _parse_signal_directions(raw_direction: str | None) -> set[str]:
    if not raw_direction:
        return {"forward", "backward"}

    normalized = raw_direction.lower().replace(",", ";").strip()
    tokens = {token.strip() for token in normalized.split(";") if token.strip()}

    directions = set()
    if "forward" in tokens:
        directions.add("forward")
    if "backward" in tokens:
        directions.add("backward")
    if "both" in tokens:
        directions.update({"forward", "backward"})

    if not directions:
        return {"forward", "backward"}
    return directions


def parse_direction(direction_raw: str | None) -> float | None:
    if not direction_raw:
        return None
    token = direction_raw.strip().lower()
    cardinals = {
        "n": 0.0,
        "ne": 45.0,
        "e": 90.0,
        "se": 135.0,
        "s": 180.0,
        "sw": 225.0,
        "w": 270.0,
        "nw": 315.0,
    }
    value = cardinals.get(token, value_to_float(token))
    if value is None:
        return None
    return math.radians(90.0 - value)


def _parse_parking_lane_tag_value(value: str | None) -> ParkingLaneTagValue:
    if value is None:
        return ParkingLaneTagValue.NONE

    token = str(value).strip().lower()
    if token == ParkingLaneTagValue.STREET_SIDE:
        return ParkingLaneTagValue.STREET_SIDE
    return ParkingLaneTagValue.NONE


def _parse_street_parking_sides(tags) -> tuple[bool, bool]:
    left_value = _parse_parking_lane_tag_value(tags.get("parking:left"))
    right_value = _parse_parking_lane_tag_value(tags.get("parking:right"))
    both_value = _parse_parking_lane_tag_value(tags.get("parking:both"))

    left_present = left_value != ParkingLaneTagValue.NONE
    right_present = right_value != ParkingLaneTagValue.NONE

    if both_value != ParkingLaneTagValue.NONE:
        left_present = True
        right_present = True

    return left_present, right_present


def get_maxspeed_value(maxspeed_raw: str | None, default_maxspeed: int) -> int:
    if not maxspeed_raw:
        return default_maxspeed

    if maxspeed_raw in ("none", "unlimited"):
        return MAXSPEED_UNLIMITED_VALUE

    match = re.match(r"^(\d+)(?:\s*([a-z/]*))?$", maxspeed_raw.strip().lower())
    if not match:
        return default_maxspeed

    val = int(match.group(1))
    unit = match.group(2)

    if unit in ("", "km/h", "kmh", "kph"):
        return val
    if unit == "mph":
        return round(val * 1.60934)

    logger.warning(f"Unrecognized maxspeed unit '{unit}' in value '{maxspeed_raw}'")

    return val


def get_lane_info(way: osm.Way) -> LaneInfo:
    defaults = HIGHWAY_DEFAULTS[way.tags.get("highway")]

    oneway_tag = way.tags.get("oneway")
    if oneway_tag:
        oneway_val = str(oneway_tag).lower()
    elif way.tags.get("junction") in ("roundabout", "circular"):
        oneway_val = "yes"
    else:
        oneway_val = str(defaults["oneway"]).lower()

    is_oneway = oneway_val in ("yes", "1", "true")
    is_reversed = oneway_val in ("-1", "reverse")

    lanes_forward_value = value_to_int(way.tags.get("lanes:forward"))
    lanes_backward_value = value_to_int(way.tags.get("lanes:backward"))
    lanes_total_value = value_to_int(way.tags.get("lanes"))

    fw_count = defaults["lanes"]
    bw_count = defaults["lanes"]

    if lanes_total_value is not None:
        if is_oneway:
            fw_count = lanes_forward_value if lanes_forward_value is not None else lanes_total_value
            bw_count = lanes_backward_value if lanes_backward_value is not None else 0
        elif is_reversed:
            fw_count = lanes_forward_value if lanes_forward_value is not None else 0
            bw_count = lanes_backward_value if lanes_backward_value is not None else lanes_total_value
        else:
            if lanes_forward_value is None and lanes_backward_value is None:
                fw_count = (lanes_total_value // 2) + (lanes_total_value % 2)
                bw_count = lanes_total_value // 2
            elif lanes_forward_value is not None and lanes_backward_value is None:
                fw_count = lanes_forward_value
                bw_count = max(0, lanes_total_value - lanes_forward_value)
            elif lanes_backward_value is not None and lanes_forward_value is None:
                bw_count = lanes_backward_value
                fw_count = max(0, lanes_total_value - lanes_backward_value)
            else:
                fw_count = lanes_forward_value
                bw_count = lanes_backward_value
    else:
        if is_oneway and lanes_backward_value is None:
            bw_count = 0
            if lanes_forward_value is not None:
                fw_count = lanes_forward_value
        elif is_reversed and lanes_forward_value is None:
            fw_count = 0
            if lanes_backward_value is not None:
                bw_count = lanes_backward_value

    lane_info = LaneInfo(
        forward_lanes=[],
        backward_lanes=[],
        forward_widths=[],
        backward_widths=[],
        placement=way.tags.get("placement"),
        placement_forward=way.tags.get("placement:forward"),
        placement_backward=way.tags.get("placement:backward"),
    )

    default_maxspeed = defaults.get("maxspeed", 50)
    common_maxspeed_raw = way.tags.get("maxspeed")
    forward_maxspeed_raw = way.tags.get("maxspeed:forward")
    backward_maxspeed_raw = way.tags.get("maxspeed:backward")

    base_maxspeed = get_maxspeed_value(common_maxspeed_raw, default_maxspeed)
    lane_info.forward_maxspeed = get_maxspeed_value(forward_maxspeed_raw, base_maxspeed)
    lane_info.backward_maxspeed = get_maxspeed_value(backward_maxspeed_raw, base_maxspeed)

    default_lane_width = defaults["lane_width"]
    ignore_parking = False
    if "width" in way.tags:
        total_width = length_value_to_float(way.tags["width"])
        if total_width is not None:
            total_motorized_lanes = fw_count + bw_count
            cycleway_total_width = 0.0
            has_cycleway_left = way.tags.get("cycleway:left") == "lane" or way.tags.get("cycleway:both") == "lane"
            has_cycleway_right = way.tags.get("cycleway:right") == "lane" or way.tags.get("cycleway:both") == "lane"
            if way.tags.get("cycleway") == "lane" and not has_cycleway_left and not has_cycleway_right:
                has_cycleway_left = True
                has_cycleway_right = True

            if has_cycleway_left:
                w = (
                    length_value_to_float(way.tags.get("cycleway:left:width"))
                    or length_value_to_float(way.tags.get("cycleway:both:width"))
                    or length_value_to_float(way.tags.get("cycleway:width"), 1.0)
                )
                cycleway_total_width += w
            if has_cycleway_right:
                w = (
                    length_value_to_float(way.tags.get("cycleway:right:width"))
                    or length_value_to_float(way.tags.get("cycleway:both:width"))
                    or length_value_to_float(way.tags.get("cycleway:width"), 1.0)
                )
                cycleway_total_width += w

            parking_total_width = 0.0
            parking_left = way.tags.get("parking:left") or way.tags.get("parking:both")
            parking_right = way.tags.get("parking:right") or way.tags.get("parking:both")
            if parking_left == "lane":
                w = DEFAULT_PARKING_ORIENTATION_WIDTHS.get(
                    way.tags.get("parking:left:orientation")
                    or way.tags.get("parking:both:orientation")
                    or DEFAULT_PARKING_LANE_ORIENTATION,
                    DEFAULT_PARKING_LANE_WIDTH,
                )
                parking_total_width += w
            if parking_right == "lane":
                w = DEFAULT_PARKING_ORIENTATION_WIDTHS.get(
                    way.tags.get("parking:right:orientation")
                    or way.tags.get("parking:both:orientation")
                    or DEFAULT_PARKING_LANE_ORIENTATION,
                    DEFAULT_PARKING_LANE_WIDTH,
                )
                parking_total_width += w

            if total_motorized_lanes > 0:
                calc_width = (total_width - cycleway_total_width - parking_total_width) / total_motorized_lanes
                if calc_width < MINIMUM_DRIVING_LANE_WIDTH and parking_total_width > 0:
                    ignore_parking = True
                    parking_total_width = 0.0
                    calc_width = (total_width - cycleway_total_width) / total_motorized_lanes
                default_lane_width = max(0.5, calc_width)

    lane_info.forward_lanes = [LaneType.DRIVING] * fw_count
    lane_info.forward_widths = [default_lane_width] * fw_count
    lane_info.backward_lanes = [LaneType.DRIVING] * bw_count
    lane_info.backward_widths = [default_lane_width] * bw_count

    has_cycleway_left = way.tags.get("cycleway:left") == "lane" or way.tags.get("cycleway:both") == "lane"
    has_cycleway_right = way.tags.get("cycleway:right") == "lane" or way.tags.get("cycleway:both") == "lane"
    if way.tags.get("cycleway") == "lane" and not has_cycleway_left and not has_cycleway_right:
        has_cycleway_left = True
        has_cycleway_right = True

    if has_cycleway_right:
        w = (
            length_value_to_float(way.tags.get("cycleway:right:width"))
            or length_value_to_float(way.tags.get("cycleway:both:width"))
            or length_value_to_float(way.tags.get("cycleway:width"), 1.0)
        )
        lane_info.forward_lanes.append(LaneType.BICYCLE)
        lane_info.forward_widths.append(w)

    if has_cycleway_left:
        w = (
            length_value_to_float(way.tags.get("cycleway:left:width"))
            or length_value_to_float(way.tags.get("cycleway:both:width"))
            or length_value_to_float(way.tags.get("cycleway:width"), 1.0)
        )
        lane_info.backward_lanes.append(LaneType.BICYCLE)
        lane_info.backward_widths.append(w)

    parking_left = way.tags.get("parking:left") or way.tags.get("parking:both")
    parking_right = way.tags.get("parking:right") or way.tags.get("parking:both")

    if ignore_parking:
        parking_left = None
        parking_right = None

    if parking_right == "lane":
        w = DEFAULT_PARKING_ORIENTATION_WIDTHS.get(
            way.tags.get("parking:right:orientation")
            or way.tags.get("parking:both:orientation")
            or DEFAULT_PARKING_LANE_ORIENTATION,
            DEFAULT_PARKING_LANE_WIDTH,
        )
        lane_info.forward_lanes.append(LaneType.PARKING)
        lane_info.forward_widths.append(w)

    if parking_left == "lane":
        w = DEFAULT_PARKING_ORIENTATION_WIDTHS.get(
            way.tags.get("parking:left:orientation")
            or way.tags.get("parking:both:orientation")
            or DEFAULT_PARKING_LANE_ORIENTATION,
            DEFAULT_PARKING_LANE_WIDTH,
        )
        lane_info.backward_lanes.append(LaneType.PARKING)
        lane_info.backward_widths.append(w)

    if way.tags.get("busway:right") == "lane":
        lane_info.forward_lanes.append(LaneType.BUS)
        lane_info.forward_widths.append(default_lane_width)
    if way.tags.get("busway:left") == "lane":
        lane_info.backward_lanes.append(LaneType.BUS)
        lane_info.backward_widths.append(default_lane_width)

    forward_offsets = estimate_direction_outer_offsets(lane_info.forward_widths, lane_info.backward_widths)
    backward_offsets = estimate_direction_outer_offsets(lane_info.backward_widths, lane_info.forward_widths)

    forward_tag = lane_info.placement_forward
    backward_tag = lane_info.placement_backward

    if (
        lane_info.placement
        and not forward_tag
        and not backward_tag
        and len(lane_info.forward_lanes) > 0
        and len(lane_info.backward_lanes) == 0
    ):
        forward_tag = lane_info.placement

    forward_tag_offsets = directional_outer_offsets_from_placement(forward_tag, lane_info.forward_widths)
    if forward_tag_offsets is not None:
        forward_offsets = forward_tag_offsets

    backward_tag_offsets = directional_outer_offsets_from_placement(backward_tag, lane_info.backward_widths)
    if backward_tag_offsets is not None:
        backward_offsets = backward_tag_offsets

    lane_info.forward_left_outer_offset, lane_info.forward_right_outer_offset = forward_offsets
    lane_info.backward_left_outer_offset, lane_info.backward_right_outer_offset = backward_offsets

    turn_lanes = way.tags.get("turn:lanes")
    turn_lanes_fw = way.tags.get("turn:lanes:forward")
    turn_lanes_bw = way.tags.get("turn:lanes:backward")

    if turn_lanes_fw:
        lane_info.forward_turns = parse_turn_lanes(turn_lanes_fw, fw_count)
    elif turn_lanes:
        forward_parsed = parse_turn_lanes(turn_lanes, fw_count)
        if forward_parsed is not None:
            lane_info.forward_turns = forward_parsed

    if turn_lanes_bw:
        lane_info.backward_turns = parse_turn_lanes(turn_lanes_bw, bw_count)
    elif turn_lanes and not lane_info.forward_turns:
        backward_parsed = parse_turn_lanes(turn_lanes, bw_count)
        if backward_parsed is not None:
            lane_info.backward_turns = backward_parsed

    if way.tags.get("junction") in ("roundabout", "circular"):
        lane_info.roundabout = True

    return lane_info
