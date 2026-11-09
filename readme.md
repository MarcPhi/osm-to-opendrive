# OSM to OpenDRIVE Converter

This project contains a python module that can converts [OpenStreetMap Data](https://www.openstreetmap.org/) into the [OpenDRIVE Format](https://www.asam.net/standards/detail/opendrive/).

## Usage

1. Clone Repository

2. Get OSM Region extract (download from https://www.openstreetmap.org/export or https://slice.openstreetmap.us/ or extract locally from planet dump)

4. run `uv run -m osm_to_opendrive <input_path.osm> <output_path.xodr>` (or manually create a virtual environment, install the dependencies and run with `python -m osm_to_opendrive`)

## Supports

- Road networks and roundabouts
- Lane types and lane widths
- Turn lanes and road arrows
- Intersections and junction connections
- Traffic lights and traffic signs
- Pedestrian crossings
- Bridges and elevation profiles (estimated from the OSM data)
- Geo-referencing and coordinates
