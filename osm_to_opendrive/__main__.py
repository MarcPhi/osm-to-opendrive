import argparse
import logging
import os
import sys

from osm_to_opendrive.graph.graph import RoadGraph
from osm_to_opendrive.graph.height_provider import BridgeOverRoadHeightProvider
from osm_to_opendrive.graph.speed_signs import SpeedSignPatcher
from osm_to_opendrive.opendrive.builder import graph_to_opendrive

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stdout)

    parser = argparse.ArgumentParser(description="Convert OSM graph to OpenDRIVE format")
    parser.add_argument("input_file", help="Input OSM file")
    parser.add_argument("output_file", help="Output OpenDRIVE file")
    parser.add_argument(
        "--remove-dead-ends", action="store_true", help="Remove all dead ends from the graph before converting"
    )

    args = parser.parse_args()

    graph = RoadGraph(args.input_file, BridgeOverRoadHeightProvider(), remove_dead_ends=args.remove_dead_ends)

    SpeedSignPatcher(graph).patch()

    xodr = graph_to_opendrive(graph)
    xodr.to_file(args.output_file)

    logger.info(f"Graph successfully converted to OpenDRIVE format and saved to {args.output_file}.")

    base_output, _ = os.path.splitext(args.output_file)
    junction_polys_path = f"{base_output}.junction_polys.geojson"
    graph.dump_junction_polys_geojson(junction_polys_path)

    logger.info(f"Junction polygons saved to {junction_polys_path}.")
