#!/usr/bin/env bash
# Download the raw inputs that are not in git. Safe to re-run: existing files are kept.
#   ./get_data.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw/ms_roads

# OpenStreetMap, Nepal (Geofabrik). Only "latest" is served, so labels will be newer than the original 2026-12-17 extract.
if [ ! -f data/raw/nepal-latest.osm.pbf ]; then
  curl -fL -o data/raw/nepal-latest.osm.pbf https://download.geofabrik.de/asia/nepal-latest.osm.pbf
  curl -fL -o data/raw/nepal-latest.osm.pbf.md5 https://download.geofabrik.de/asia/nepal-latest.osm.pbf.md5
  (cd data/raw && md5sum -c nepal-latest.osm.pbf.md5)
fi

# Microsoft ML Road Detections, Nepal (ODbL). Only needed for nepal_roads.unmapped.
if [ ! -f data/raw/ms_roads/NPL.parquet ]; then
  curl -fL -o data/raw/ms_roads/NPL.parquet \
    https://data.source.coop/nlebovits/microsoft-ml-road-detections/road-detections/by_country/country=NPL/NPL.parquet
fi
echo "raw data ready in data/raw/"
