import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Self
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent


class LaneSide(Enum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class LaneType(StrEnum):
    DRIVING = "driving"


@dataclass
class Offset:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    hdg: float = 0.0

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "offset",
            {
                "x": str(self.x),
                "y": str(self.y),
                "z": str(self.z),
                "hdg": str(self.hdg),
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            x=float(xml.get("x", 0.0)),
            y=float(xml.get("y", 0.0)),
            z=float(xml.get("z", 0.0)),
            hdg=float(xml.get("hdg", 0.0)),
        )


@dataclass
class Header:
    rev_major: int = 1
    rev_minor: int = 8
    name: str = ""
    version: str = "1.0"
    date: str = ""
    north: float = 0.0
    south: float = 0.0
    east: float = 0.0
    west: float = 0.0
    vendor: str = ""
    geo_reference: str | None = None
    offset: Offset | None = None

    def to_xml(self, parent: Element) -> Element:
        header = SubElement(
            parent,
            "header",
            {
                "revMajor": str(self.rev_major),
                "revMinor": str(self.rev_minor),
                "name": self.name,
                "version": self.version,
                "date": self.date,
                "north": str(self.north),
                "south": str(self.south),
                "east": str(self.east),
                "west": str(self.west),
                "vendor": self.vendor,
            },
        )
        if self.geo_reference:
            geo_ref = SubElement(header, "geoReference")
            geo_ref.text = self.geo_reference
        if self.offset:
            self.offset.to_xml(header)
        return header

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        header = cls(
            rev_major=int(xml.get("revMajor", 1)),
            rev_minor=int(xml.get("revMinor", 8)),
            name=xml.get("name", ""),
            version=xml.get("version", "1.0"),
            date=xml.get("date", ""),
            north=float(xml.get("north", 0.0)),
            south=float(xml.get("south", 0.0)),
            east=float(xml.get("east", 0.0)),
            west=float(xml.get("west", 0.0)),
            vendor=xml.get("vendor", ""),
        )
        geo_node = xml.find("geoReference")
        if geo_node is not None:
            header.geo_reference = geo_node.text

        offset_node = xml.find("offset")
        if offset_node is not None:
            header.offset = Offset.from_xml(offset_node)

        return header


@dataclass
class RoadLink:
    element_type: str
    element_id: str
    contact_point: str | None = None

    def to_xml(self, parent: Element, tag: str) -> Element:
        attrs = {"elementType": self.element_type, "elementId": self.element_id}
        if self.contact_point:
            attrs["contactPoint"] = self.contact_point
        return SubElement(parent, tag, attrs)

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            element_type=xml.get("elementType", ""),
            element_id=xml.get("elementId", ""),
            contact_point=xml.get("contactPoint"),
        )


@dataclass
class Line:
    def to_xml(self, parent: Element) -> Element:
        return SubElement(parent, "line")

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls()


class PRange(Enum):
    ARC_LENGTH = "arcLength"
    NORMALIZED = "normalized"

    def __str__(self):
        return self.value


@dataclass
class ParamPoly3:
    au: float
    bu: float
    cu: float
    du: float
    av: float
    bv: float
    cv: float
    dv: float
    p_range: PRange = PRange.ARC_LENGTH

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "paramPoly3",
            {
                "aU": str(self.au),
                "bU": str(self.bu),
                "cU": str(self.cu),
                "dU": str(self.du),
                "aV": str(self.av),
                "bV": str(self.bv),
                "cV": str(self.cv),
                "dV": str(self.dv),
                "pRange": str(self.p_range),
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            au=float(xml.get("aU", 0.0)),
            bu=float(xml.get("bU", 0.0)),
            cu=float(xml.get("cU", 0.0)),
            du=float(xml.get("dU", 0.0)),
            av=float(xml.get("aV", 0.0)),
            bv=float(xml.get("bV", 0.0)),
            cv=float(xml.get("cV", 0.0)),
            dv=float(xml.get("dV", 0.0)),
            p_range=PRange(xml.get("pRange", "arcLength")),
        )


@dataclass
class Geometry:
    s: float
    x: float
    y: float
    hdg: float
    length: float
    type: Line | ParamPoly3 = field(default_factory=Line)

    def to_xml(self, parent: Element) -> Element:
        geom = SubElement(
            parent,
            "geometry",
            {
                "s": str(self.s),
                "x": str(self.x),
                "y": str(self.y),
                "hdg": str(self.hdg),
                "length": str(self.length),
            },
        )
        self.type.to_xml(geom)
        return geom

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        geom = cls(
            s=float(xml.get("s", 0.0)),
            x=float(xml.get("x", 0.0)),
            y=float(xml.get("y", 0.0)),
            hdg=float(xml.get("hdg", 0.0)),
            length=float(xml.get("length", 0.0)),
        )
        if xml.find("line") is not None:
            geom.type = Line.from_xml(xml.find("line"))  # type: ignore
        elif xml.find("paramPoly3") is not None:
            geom.type = ParamPoly3.from_xml(xml.find("paramPoly3"))  # type: ignore
        return geom


@dataclass
class Elevation:
    s: float
    a: float
    b: float
    c: float
    d: float

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "elevation",
            {
                "s": str(self.s),
                "a": str(self.a),
                "b": str(self.b),
                "c": str(self.c),
                "d": str(self.d),
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            s=float(xml.get("s", 0.0)),
            a=float(xml.get("a", 0.0)),
            b=float(xml.get("b", 0.0)),
            c=float(xml.get("c", 0.0)),
            d=float(xml.get("d", 0.0)),
        )


@dataclass
class ElevationProfile:
    elevations: list[Elevation] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        profile = SubElement(parent, "elevationProfile")
        for elevation in self.elevations:
            elevation.to_xml(profile)
        return profile

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(elevations=[Elevation.from_xml(e) for e in xml.findall("elevation")])


@dataclass
class LaneWidth:
    s_offset: float
    a: float
    b: float = 0.0
    c: float = 0.0
    d: float = 0.0

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "width",
            {
                "sOffset": str(self.s_offset),
                "a": str(self.a),
                "b": str(self.b),
                "c": str(self.c),
                "d": str(self.d),
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            s_offset=float(xml.get("sOffset", 0.0)),
            a=float(xml.get("a", 0.0)),
            b=float(xml.get("b", 0.0)),
            c=float(xml.get("c", 0.0)),
            d=float(xml.get("d", 0.0)),
        )


@dataclass
class LaneRoadMarkLine:
    length: float
    space: float
    t_offset: float = 0.0
    s_offset: float = 0.0
    rule: str = "none"
    width: float | None = None

    def to_xml(self, parent: Element) -> Element:
        attrs = {
            "length": str(self.length),
            "space": str(self.space),
            "tOffset": str(self.t_offset),
            "sOffset": str(self.s_offset),
            "rule": self.rule,
        }
        if self.width is not None:
            attrs["width"] = str(self.width)
        return SubElement(parent, "line", attrs)

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            length=float(xml.get("length", 0.0)),
            space=float(xml.get("space", 0.0)),
            t_offset=float(xml.get("tOffset", 0.0)),
            s_offset=float(xml.get("sOffset", 0.0)),
            rule=xml.get("rule", "none"),
            width=float(xml.get("width")) if xml.get("width") is not None else None,
        )


@dataclass
class LaneRoadMarkType:
    name: str
    width: float | None = None
    lines: list[LaneRoadMarkLine] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        attrs = {"name": self.name}
        if self.width is not None:
            attrs["width"] = str(self.width)
        elem = SubElement(parent, "type", attrs)
        for line in self.lines:
            line.to_xml(elem)
        return elem

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            name=xml.get("name", "none"),
            width=float(xml.get("width")) if xml.get("width") is not None else None,
            lines=[LaneRoadMarkLine.from_xml(l) for l in xml.findall("line")],
        )


@dataclass
class LaneRoadMark:
    s_offset: float = 0.0
    type: str = "none"
    weight: str = "standard"
    color: str = "standard"
    width: float | None = None
    lane_change: str = "none"
    custom_types: list[LaneRoadMarkType] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        attrs = {
            "sOffset": str(self.s_offset),
            "type": self.type,
            "weight": self.weight,
            "color": self.color,
            "laneChange": self.lane_change,
        }
        if self.width is not None:
            attrs["width"] = str(self.width)
        elem = SubElement(parent, "roadMark", attrs)
        for t in self.custom_types:
            t.to_xml(elem)
        return elem

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            s_offset=float(xml.get("sOffset", 0.0)),
            type=xml.get("type", "none"),
            weight=xml.get("weight", "standard"),
            color=xml.get("color", "standard"),
            width=float(xml.get("width")) if xml.get("width") is not None else None,
            lane_change=xml.get("laneChange", "none"),
            custom_types=[LaneRoadMarkType.from_xml(t) for t in xml.findall("type")],
        )


@dataclass
class LaneLink:
    predecessor_id: int | None = None
    successor_id: int | None = None

    def to_xml(self, parent: Element) -> Element:
        link = SubElement(parent, "link")
        if self.predecessor_id is not None:
            SubElement(link, "predecessor", {"id": str(self.predecessor_id)})
        if self.successor_id is not None:
            SubElement(link, "successor", {"id": str(self.successor_id)})
        return link

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        link = cls()
        pred = xml.find("predecessor")
        if pred is not None:
            link.predecessor_id = int(pred.get("id", 0))
        succ = xml.find("successor")
        if succ is not None:
            link.successor_id = int(succ.get("id", 0))
        return link


@dataclass
class Lane:
    id: int
    type: LaneType | str
    level: str = "false"
    link: LaneLink | None = None
    widths: list[LaneWidth] = field(default_factory=list)
    road_marks: list[LaneRoadMark] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        lane = SubElement(parent, "lane", {"id": str(self.id), "type": self.type, "level": self.level})
        if self.link:
            self.link.to_xml(lane)
        for width in self.widths:
            width.to_xml(lane)
        for road_mark in self.road_marks:
            road_mark.to_xml(lane)
        return lane

    def width_at(self, s_offset: float) -> float:
        if not self.widths:
            return 0.0
        applicable = self.widths[0]
        for width in self.widths:
            if width.s_offset <= s_offset + 1e-6:
                applicable = width
            else:
                break
        ds = s_offset - applicable.s_offset
        return applicable.a + applicable.b * ds + applicable.c * ds**2 + applicable.d * ds**3

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        lane = cls(
            id=int(xml.get("id", 0)),
            type=xml.get("type", "none"),
            level=xml.get("level", "false"),
        )
        link_node = xml.find("link")
        if link_node is not None:
            lane.link = LaneLink.from_xml(link_node)
        lane.widths = [LaneWidth.from_xml(w) for w in xml.findall("width")]
        lane.road_marks = [LaneRoadMark.from_xml(rm) for rm in xml.findall("roadMark")]
        return lane


@dataclass
class LaneOffset:
    s: float
    a: float
    b: float = 0.0
    c: float = 0.0
    d: float = 0.0

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "laneOffset",
            {"s": str(self.s), "a": str(self.a), "b": str(self.b), "c": str(self.c), "d": str(self.d)},
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            s=float(xml.get("s", 0.0)),
            a=float(xml.get("a", 0.0)),
            b=float(xml.get("b", 0.0)),
            c=float(xml.get("c", 0.0)),
            d=float(xml.get("d", 0.0)),
        )


@dataclass
class LaneSection:
    s: float
    left: list[Lane] = field(default_factory=list)
    center: list[Lane] = field(default_factory=list)
    right: list[Lane] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        if len(self.center) == 0:
            raise ValueError("LaneSection must have at least one center lane")
        ls = SubElement(parent, "laneSection", {"s": str(self.s)})
        if self.left:
            l = SubElement(ls, "left")
            for lane in self.left:
                lane.to_xml(l)
        if self.center:
            c = SubElement(ls, "center")
            for lane in self.center:
                lane.to_xml(c)
        if self.right:
            r = SubElement(ls, "right")
            for lane in self.right:
                lane.to_xml(r)
        return ls

    def side_lanes(self, side: LaneSide) -> list[Lane]:
        if side == LaneSide.LEFT:
            return self.left
        if side == LaneSide.CENTER:
            return self.center
        return self.right

    def total_width_at(self, s_offset: float, side: LaneSide, num_lanes: int = sys.maxsize) -> float:
        total = 0.0
        lanes = self.side_lanes(side)
        for i in range(min(num_lanes, len(lanes))):
            total += lanes[i].width_at(s_offset)
        return total

    def lane_center_t(self, s_offset: float, lane_idx: int, side: LaneSide) -> float:
        lane_list = self.side_lanes(side)
        width = lane_list[lane_idx].width_at(s_offset)
        inner_offset = self.total_width_at(s_offset, side, lane_idx)
        center = inner_offset + 0.5 * width
        if side == LaneSide.RIGHT:
            return -center
        if side == LaneSide.LEFT:
            return center
        return 0.0

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        ls = cls(s=float(xml.get("s", 0.0)))
        left_node = xml.find("left")
        if left_node is not None:
            ls.left = [Lane.from_xml(l) for l in left_node.findall("lane")]
        center_node = xml.find("center")
        if center_node is not None:
            ls.center = [Lane.from_xml(l) for l in center_node.findall("lane")]
        right_node = xml.find("right")
        if right_node is not None:
            ls.right = [Lane.from_xml(l) for l in right_node.findall("lane")]
        return ls


@dataclass
class SignalValidity:
    from_lane: int
    to_lane: int

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "validity",
            {"fromLane": str(self.from_lane), "toLane": str(self.to_lane)},
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(from_lane=int(xml.get("fromLane", 0)), to_lane=int(xml.get("toLane", 0)))


@dataclass
class RoadSignal:
    s: float
    t: float
    id: str
    type: str
    subtype: str
    orientation: str = "+"
    dynamic: str = "yes"
    z_offset: float = 5.0
    h_offset: float = 0.0
    country: str = "OpenDRIVE"
    height: float = 0.0
    width: float = 0.0
    length: float = 0.0
    value: float | None = None
    validities: list[SignalValidity] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        attrs = {
            "s": str(self.s),
            "t": str(self.t),
            "id": self.id,
            "type": self.type,
            "subtype": self.subtype,
            "orientation": self.orientation,
            "dynamic": self.dynamic,
            "zOffset": str(self.z_offset),
            "hOffset": str(self.h_offset),
            "country": self.country,
            "height": str(self.height),
            "width": str(self.width),
            "length": str(self.length),
        }
        if self.value is not None:
            attrs["value"] = str(self.value)

        sig = SubElement(parent, "signal", attrs)
        for validity in self.validities:
            validity.to_xml(sig)
        return sig

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        value_str = xml.get("value")
        value_float = None
        if value_str is not None:
            try:
                value_float = float(value_str)
            except ValueError:
                value_float = None

        signal = cls(
            s=float(xml.get("s", 0.0)),
            t=float(xml.get("t", 0.0)),
            id=xml.get("id", ""),
            type=xml.get("type", ""),
            subtype=xml.get("subtype", ""),
            orientation=xml.get("orientation", "+"),
            dynamic=xml.get("dynamic", "yes"),
            z_offset=float(xml.get("zOffset", 0.0)),
            h_offset=float(xml.get("hOffset", 0.0)),
            country=xml.get("country", ""),
            height=float(xml.get("height", 0.0)),
            width=float(xml.get("width", 0.0)),
            length=float(xml.get("length", 0.0)),
            value=value_float,
        )
        signal.validities = [SignalValidity.from_xml(v) for v in xml.findall("validity")]
        return signal


@dataclass
class CornerLocal:
    u: float
    v: float
    z: float = 0.0
    height: float = 0.0

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "cornerLocal",
            {
                "u": str(self.u),
                "v": str(self.v),
                "z": str(self.z),
                "height": str(self.height),
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            u=float(xml.get("u", 0.0)),
            v=float(xml.get("v", 0.0)),
            z=float(xml.get("z", 0.0)),
            height=float(xml.get("height", 0.0)),
        )


@dataclass
class RoadObjectOutline:
    corners: list[CornerLocal] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        outline = SubElement(parent, "outline")
        for corner in self.corners:
            corner.to_xml(outline)
        return outline

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(corners=[CornerLocal.from_xml(c) for c in xml.findall("cornerLocal")])


@dataclass
class RoadObject:
    id: str
    name: str
    s: float
    t: float
    z_offset: float
    hdg: float
    roll: float = 0.0
    pitch: float = 0.0
    orientation: str = "+"
    type: str | None = None
    width: float | None = None
    length: float | None = None
    outline: RoadObjectOutline | None = None

    def to_xml(self, parent: Element) -> Element:
        attrs = {
            "id": self.id,
            "name": self.name,
            "s": str(self.s),
            "t": str(self.t),
            "zOffset": str(self.z_offset),
            "hdg": str(self.hdg),
            "roll": str(self.roll),
            "pitch": str(self.pitch),
            "orientation": self.orientation,
        }
        if self.type is not None:
            attrs["type"] = self.type
        if self.width is not None:
            attrs["width"] = str(self.width)
        if self.length is not None:
            attrs["length"] = str(self.length)

        obj = SubElement(parent, "object", attrs)
        if self.outline is not None and self.outline.corners:
            self.outline.to_xml(obj)
        return obj

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        obj = cls(
            id=xml.get("id", ""),
            name=xml.get("name", ""),
            s=float(xml.get("s", 0.0)),
            t=float(xml.get("t", 0.0)),
            z_offset=float(xml.get("zOffset", 0.0)),
            hdg=float(xml.get("hdg", 0.0)),
            roll=float(xml.get("roll", 0.0)),
            pitch=float(xml.get("pitch", 0.0)),
            orientation=xml.get("orientation", "+"),
            type=xml.get("type"),
            width=float(xml.get("width")) if xml.get("width") is not None else None,
            length=float(xml.get("length")) if xml.get("length") is not None else None,
        )

        outline_node = xml.find("outline")
        if outline_node is not None:
            obj.outline = RoadObjectOutline.from_xml(outline_node)
        return obj


@dataclass
class Bridge:
    s: float
    length: float
    id: str
    name: str = ""
    type: str = "concrete"

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "bridge",
            {
                "s": str(self.s),
                "length": str(self.length),
                "id": self.id,
                "name": self.name,
                "type": self.type,
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            s=float(xml.get("s", 0.0)),
            length=float(xml.get("length", 0.0)),
            id=xml.get("id", ""),
            name=xml.get("name", ""),
            type=xml.get("type", "concrete"),
        )


class TunnelType(str, Enum):
    STANDARD = "standard"
    UNDERPASS = "underpass"


@dataclass
class Tunnel:
    s: float
    length: float
    id: str
    name: str = ""
    type: TunnelType = TunnelType.STANDARD
    lighting: float | None = None
    daylight: float | None = None

    def to_xml(self, parent: Element) -> Element:
        attrs = {
            "s": str(self.s),
            "length": str(self.length),
            "id": self.id,
            "name": self.name,
            "type": self.type.value,
        }
        if self.lighting is not None:
            attrs["lighting"] = str(self.lighting)
        if self.daylight is not None:
            attrs["daylight"] = str(self.daylight)
        return SubElement(parent, "tunnel", attrs)

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        raw_type = xml.get("type", "standard")
        try:
            t_type = TunnelType(raw_type)
        except ValueError:
            t_type = TunnelType.STANDARD

        return cls(
            s=float(xml.get("s", 0.0)),
            length=float(xml.get("length", 0.0)),
            id=xml.get("id", ""),
            name=xml.get("name", ""),
            type=t_type,
            lighting=float(xml.get("lighting")) if xml.get("lighting") is not None else None,
            daylight=float(xml.get("daylight")) if xml.get("daylight") is not None else None,
        )


@dataclass
class Road:
    id: str
    length: float
    junction_id: str = "-1"
    surface: str = "asphalt"
    predecessor: RoadLink | None = None
    successor: RoadLink | None = None
    geometries: list[Geometry] = field(default_factory=list)
    elevation_profile: ElevationProfile | None = None
    lane_offsets: list[LaneOffset] = field(default_factory=list)
    lane_sections: list[LaneSection] = field(default_factory=list)
    signals: list[RoadSignal] = field(default_factory=list)
    objects: list[RoadObject | Bridge | Tunnel] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        road = SubElement(
            parent,
            "road",
            {
                "id": self.id,
                "length": str(self.length),
                "junction": self.junction_id,
            },
        )
        if self.predecessor or self.successor:
            link = SubElement(road, "link")
            if self.predecessor:
                self.predecessor.to_xml(link, "predecessor")
            if self.successor:
                self.successor.to_xml(link, "successor")

        plan_view = SubElement(road, "planView")
        for geom in self.geometries:
            geom.to_xml(plan_view)

        if self.elevation_profile and self.elevation_profile.elevations:
            self.elevation_profile.to_xml(road)

        lanes = SubElement(road, "lanes")
        for lo in self.lane_offsets:
            lo.to_xml(lanes)
        for ls in self.lane_sections:
            ls.to_xml(lanes)

        if self.objects:
            objects_elem = SubElement(road, "objects")
            for obj in self.objects:
                if isinstance(obj, RoadObject):
                    obj.to_xml(objects_elem)
            for obj in self.objects:
                if isinstance(obj, Tunnel):
                    obj.to_xml(objects_elem)
            for obj in self.objects:
                if isinstance(obj, Bridge):
                    obj.to_xml(objects_elem)

        if self.signals:
            signals = SubElement(road, "signals")
            for signal in self.signals:
                signal.to_xml(signals)

        if self.surface:
            SubElement(road, "userData", {"code": "surface", "value": self.surface})

        return road

    def position_hdg_at(self, s: float) -> tuple[float, float, float]:
        if not self.geometries:
            return 0.0, 0.0, 0.0

        target_geom = self.geometries[0]
        for geom in self.geometries:
            if geom.s <= s <= geom.s + geom.length + 1e-6:
                target_geom = geom
                break
        else:
            if s > self.geometries[-1].s + self.geometries[-1].length:
                target_geom = self.geometries[-1]

        ds = s - target_geom.s
        if type(target_geom.type) is Line:
            x = target_geom.x + ds * math.cos(target_geom.hdg)
            y = target_geom.y + ds * math.sin(target_geom.hdg)
            return x, y, target_geom.hdg
        elif type(target_geom.type) is ParamPoly3:
            if target_geom.type.p_range == PRange.NORMALIZED:
                ds = ds / target_geom.length
            p = target_geom.type
            u = p.au + p.bu * ds + p.cu * ds**2 + p.du * ds**3
            v = p.av + p.bv * ds + p.cv * ds**2 + p.dv * ds**3
            x = target_geom.x + u * math.cos(target_geom.hdg) - v * math.sin(target_geom.hdg)
            y = target_geom.y + u * math.sin(target_geom.hdg) + v * math.cos(target_geom.hdg)
            hdg = target_geom.hdg + math.atan2(
                p.bv + 2 * p.cv * ds + 3 * p.dv * ds**2, p.bu + 2 * p.cu * ds + 3 * p.du * ds**2
            )
            return x, y, hdg

    def lane_offset_at(self, s: float) -> float:
        if not self.lane_offsets:
            return 0.0

        active_offset = self.lane_offsets[0]
        for o in self.lane_offsets:
            if o.s <= s + 1e-6:
                active_offset = o
            else:
                break

        ds = s - active_offset.s
        return active_offset.a + active_offset.b * ds + active_offset.c * ds**2 + active_offset.d * ds**3

    def point_at_offset(self, s: float, offset: float) -> tuple[float, float]:
        x, y, hdg = self.position_hdg_at(s)
        total_offset = self.lane_offset_at(s) + offset
        return (x + total_offset * (-math.sin(hdg)), y + total_offset * math.cos(hdg))

    def find_lane(self, section_idx: int, lane_id: int) -> Lane | None:
        if section_idx < 0:
            section_idx = len(self.lane_sections) + section_idx
        if section_idx < 0 or section_idx >= len(self.lane_sections):
            return None
        section = self.lane_sections[section_idx]
        for lane in section.left + section.center + section.right:
            if lane.id == lane_id:
                return lane
        return None

    def lane_section_at(self, s: float) -> LaneSection | None:
        if not self.lane_sections:
            return None
        section = self.lane_sections[0]
        for lane_section in self.lane_sections:
            if lane_section.s <= s + 1e-6:
                section = lane_section
            else:
                break
        return section

    def project_point_to_st(self, point: tuple[float, float]) -> tuple[float, float]:
        px, py = point
        best_s = 0.0
        best_t = 0.0
        best_d2 = float("inf")

        for geom in self.geometries:
            gx, gy = geom.x, geom.y
            cos_h = math.cos(geom.hdg)
            sin_h = math.sin(geom.hdg)
            dx = px - gx
            dy = py - gy

            u = dx * cos_h + dy * sin_h
            v = -dx * sin_h + dy * cos_h
            u_clamped = min(max(0.0, u), geom.length)

            cx = gx + u_clamped * cos_h
            cy = gy + u_clamped * sin_h
            d2 = (px - cx) ** 2 + (py - cy) ** 2

            if d2 < best_d2:
                best_d2 = d2
                best_s = geom.s + u_clamped
                lane_offset = self.lane_offset_at(best_s)
                best_t = v - lane_offset

        return best_s, best_t

    def elevation_at(self, s: float) -> float:
        if not self.elevation_profile or not self.elevation_profile.elevations:
            return 0.0
        active_elevation = self.elevation_profile.elevations[0]
        for elevation in self.elevation_profile.elevations:
            if elevation.s <= s:
                active_elevation = elevation
            else:
                break
        ds = s - active_elevation.s
        return active_elevation.a + active_elevation.b * ds + active_elevation.c * ds**2 + active_elevation.d * ds**3

    def geometry_at(self, s: float) -> Geometry | None:
        if not self.geometries:
            return None
        active_geom = self.geometries[0]
        for geom in self.geometries:
            if geom.s <= s:
                active_geom = geom
            else:
                break
        return active_geom

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        surface = "asphalt"
        for user_data in xml.findall("userData"):
            if user_data.get("code") == "surface":
                surface = user_data.get("value", "asphalt")
                break

        road = cls(
            id=xml.get("id", ""),
            length=float(xml.get("length", 0.0)),
            junction_id=xml.get("junction", "-1"),
            surface=surface,
        )
        link_node = xml.find("link")
        if link_node is not None:
            pred = link_node.find("predecessor")
            if pred is not None:
                road.predecessor = RoadLink.from_xml(pred)
            succ = link_node.find("successor")
            if succ is not None:
                road.successor = RoadLink.from_xml(succ)

        plan_view = xml.find("planView")
        if plan_view is not None:
            road.geometries = [Geometry.from_xml(g) for g in plan_view.findall("geometry")]

        elevation_profile = xml.find("elevationProfile")
        if elevation_profile is not None:
            road.elevation_profile = ElevationProfile.from_xml(elevation_profile)

        lanes = xml.find("lanes")
        if lanes is not None:
            road.lane_sections = [LaneSection.from_xml(ls) for ls in lanes.findall("laneSection")]
            road.lane_offsets = [LaneOffset.from_xml(lo) for lo in lanes.findall("laneOffset")]

        signals = xml.find("signals")
        if signals is not None:
            road.signals = [RoadSignal.from_xml(s) for s in signals.findall("signal")]

        objects = xml.find("objects")
        if objects is not None:
            for obj_node in objects.findall("object"):
                road.objects.append(RoadObject.from_xml(obj_node))
            for bridge_node in objects.findall("bridge"):
                road.objects.append(Bridge.from_xml(bridge_node))
            for tunnel_node in objects.findall("tunnel"):
                road.objects.append(Tunnel.from_xml(tunnel_node))

        return road


@dataclass
class JunctionLaneLink:
    from_id: int
    to_id: int

    def to_xml(self, parent: Element) -> Element:
        return SubElement(parent, "laneLink", {"from": str(self.from_id), "to": str(self.to_id)})

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(from_id=int(xml.get("from", 0)), to_id=int(xml.get("to", 0)))


@dataclass
class JunctionConnection:
    id: str
    incoming_road: str
    connecting_road: str = ""
    linked_road: str = ""
    contact_point: str = ""
    lane_links: list[JunctionLaneLink] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        attrs = {
            "id": self.id,
            "incomingRoad": self.incoming_road,
        }
        if self.connecting_road:
            attrs["connectingRoad"] = self.connecting_road
        if self.linked_road:
            attrs["linkedRoad"] = self.linked_road
        if self.contact_point:
            attrs["contactPoint"] = self.contact_point

        conn = SubElement(parent, "connection", attrs)
        for ll in self.lane_links:
            ll.to_xml(conn)
        return conn

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        conn = cls(
            id=xml.get("id", ""),
            incoming_road=xml.get("incomingRoad", ""),
            connecting_road=xml.get("connectingRoad", ""),
            linked_road=xml.get("linkedRoad", ""),
            contact_point=xml.get("contactPoint", ""),
        )
        conn.lane_links = [JunctionLaneLink.from_xml(ll) for ll in xml.findall("laneLink")]
        return conn


@dataclass
class JunctionBoundarySegment:
    type: str  # "lane" or "joint"
    road_id: str
    contact_point: str | None = None
    boundary_lane: str | None = None
    s_start: str | None = None
    s_end: str | None = None
    joint_lane_start: str | None = None
    joint_lane_end: str | None = None
    transition_length: float | None = None

    def to_xml(self, parent: Element) -> Element:
        attrs = {"type": self.type, "roadId": self.road_id}
        if self.type == "lane":
            if self.boundary_lane is not None:
                attrs["boundaryLane"] = str(self.boundary_lane)
            if self.s_start is not None:
                attrs["sStart"] = str(self.s_start)
            if self.s_end is not None:
                attrs["sEnd"] = str(self.s_end)
        elif self.type == "joint":
            if self.contact_point is not None:
                attrs["contactPoint"] = self.contact_point
            if self.joint_lane_start is not None:
                attrs["jointLaneStart"] = str(self.joint_lane_start)
            if self.joint_lane_end is not None:
                attrs["jointLaneEnd"] = str(self.joint_lane_end)
            if self.transition_length is not None:
                attrs["transitionLength"] = str(self.transition_length)
        return SubElement(parent, "segment", attrs)

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            type=xml.get("type", "lane"),
            road_id=xml.get("roadId", ""),
            contact_point=xml.get("contactPoint"),
            boundary_lane=xml.get("boundaryLane"),
            s_start=xml.get("sStart"),
            s_end=xml.get("sEnd"),
            joint_lane_start=xml.get("jointLaneStart"),
            joint_lane_end=xml.get("jointLaneEnd"),
            transition_length=float(xml.get("transitionLength")) if xml.get("transitionLength") is not None else None,
        )


@dataclass
class JunctionBoundary:
    segments: list[JunctionBoundarySegment] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        boundary = SubElement(parent, "boundary")
        for seg in self.segments:
            seg.to_xml(boundary)
        return boundary

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        boundary = cls()
        boundary.segments = [JunctionBoundarySegment.from_xml(s) for s in xml.findall("segment")]
        return boundary


@dataclass
class JunctionControllerRef:
    id: str
    type: str = "0"
    sequence: int = 0

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "controller",
            {
                "id": self.id,
                "type": self.type,
                "sequence": str(self.sequence),
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            id=xml.get("id", ""),
            type=xml.get("type", "0"),
            sequence=int(xml.get("sequence", 0)),
        )


@dataclass
class Junction:
    id: str
    name: str = ""
    type: str = "default"
    connections: list[JunctionConnection] = field(default_factory=list)
    controllers: list[JunctionControllerRef] = field(default_factory=list)
    boundary: JunctionBoundary | None = None

    def to_xml(self, parent: Element) -> Element:
        junction = SubElement(parent, "junction", {"id": self.id, "name": self.name, "type": self.type})
        for conn in self.connections:
            conn.to_xml(junction)
        for controller in self.controllers:
            controller.to_xml(junction)
        if self.boundary is not None:
            self.boundary.to_xml(junction)
        return junction

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        junction = cls(id=xml.get("id", ""), name=xml.get("name", ""), type=xml.get("type", "default"))
        junction.connections = [JunctionConnection.from_xml(c) for c in xml.findall("connection")]
        junction.controllers = [JunctionControllerRef.from_xml(c) for c in xml.findall("controller")]
        boundary_node = xml.find("boundary")
        if boundary_node is not None:
            junction.boundary = JunctionBoundary.from_xml(boundary_node)
        return junction


@dataclass
class ControllerControl:
    signal_id: str
    type: str

    def to_xml(self, parent: Element) -> Element:
        return SubElement(
            parent,
            "control",
            {
                "signalId": self.signal_id,
                "type": self.type,
            },
        )

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        return cls(
            signal_id=xml.get("signalId", ""),
            type=xml.get("type", ""),
        )


@dataclass
class Controller:
    id: str
    name: str = ""
    controls: list[ControllerControl] = field(default_factory=list)

    def to_xml(self, parent: Element) -> Element:
        controller = SubElement(
            parent,
            "controller",
            {
                "id": self.id,
                "name": self.name,
            },
        )
        for control in self.controls:
            control.to_xml(controller)
        return controller

    @classmethod
    def from_xml(cls, xml: Element) -> Self:
        controller = cls(
            id=xml.get("id", ""),
            name=xml.get("name", ""),
        )
        controller.controls = [ControllerControl.from_xml(c) for c in xml.findall("control")]
        return controller


@dataclass
class OpenDrive:
    header: Header = field(default_factory=Header)
    roads: dict[str, Road] = field(default_factory=dict)
    controllers: dict[str, Controller] = field(default_factory=dict)
    junctions: dict[str, Junction] = field(default_factory=dict)

    def to_file(self, file_path: str):
        root = Element("OpenDRIVE")
        self.header.to_xml(root)
        for road in self.roads.values():
            road.to_xml(root)
        for controller in self.controllers.values():
            controller.to_xml(root)
        for junction in self.junctions.values():
            junction.to_xml(root)

        indent(root, space="  ", level=0)
        tree = ElementTree(root)
        tree.write(file_path, encoding="utf-8", xml_declaration=True)

    @classmethod
    def from_file(cls, file_path: str) -> Self:
        tree = ET.parse(file_path)
        root = tree.getroot()

        od = cls()
        header_node = root.find("header")
        if header_node is not None:
            od.header = Header.from_xml(header_node)

        for road_node in root.findall("road"):
            road = Road.from_xml(road_node)
            od.roads[road.id] = road

        for controller_node in root.findall("controller"):
            controller = Controller.from_xml(controller_node)
            od.controllers[controller.id] = controller

        for junction_node in root.findall("junction"):
            junction = Junction.from_xml(junction_node)
            od.junctions[junction.id] = junction

        return od
