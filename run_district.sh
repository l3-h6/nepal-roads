#!/usr/bin/env bash
# Run the whole pipeline for one district: segments -> Earth Engine download -> dating -> check script -> shapefile.
#   ./run_district.sh Bajhang
# Safe to re-run: segments are kept once made, and the download skips finished batches.
set -euo pipefail
cd "$(dirname "$0")"

DISTRICT="${1:?usage: ./run_district.sh <District> [gee_project]}"
PROJECT="${2:-${GEE_PROJECT:?pass the Earth Engine project as the 2nd argument or set GEE_PROJECT}}"
D="$(echo "$DISTRICT" | tr '[:upper:]' '[:lower:]')"

# Never rebuild segments once a download has started: new seg_ids would no longer match the saved batches.
if [ -f "data/interim/${D}_segments.gpkg" ]; then
  echo "== 1/5 segments: already made, keeping data/interim/${D}_segments.gpkg"
else
  echo "== 1/5 segments"
  uv run python -m nepal_roads.segments --district "$DISTRICT"
fi

echo "== 2/5 Earth Engine download (log: data/interim/extract_${D}.log)"
uv run python -u -m nepal_roads.extract --district "$DISTRICT" --project "$PROJECT" 2>&1 | tee -a "data/interim/extract_${D}.log"

echo "== 3/5 dating"
uv run python -m nepal_roads.dating --district "$DISTRICT"

echo "== 4/5 Code Editor check script"
uv run python -m nepal_roads.ee_check --district "$DISTRICT"

echo "== 5/5 shapefile"
uv run python -m nepal_roads.to_shp --district "$DISTRICT"

echo "Done. Send: data/out/${D}_shp/${D}_roads_shp.zip"
