"""Step 1: OSM roads of one district, cut into ~100 m segments.

uv run python -m nepal_roads.segments --district Kaski
"""
import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.ops import substring

RAW = Path("data/raw")
INTERIM = Path("data/interim")
# Foot trails are not vehicle roads; "track" is kept because many earthen roads in Nepal are tagged that way.
NOT_ROADS = ("footway", "path", "steps", "pedestrian", "bridleway", "cycleway", "corridor", "proposed", "construction")
UTM = 32644  # metres; used only to measure and cut lengths


def cut(line, length=100.0):
    n = max(1, round(line.length / length))
    return [substring(line, i * line.length / n, (i + 1) * line.length / n) for i in range(n)]


def district_polygon(district: str) -> gpd.GeoDataFrame:
    districts = gpd.read_file(RAW / "npl_districts.geojson")
    poly = districts[districts.shapeName.str.lower() == district.lower()]
    if poly.empty:
        raise SystemExit(f"Unknown district {district!r}. Options: {sorted(districts.shapeName)}")
    return poly.dissolve()  # some districts are split into more than one polygon


def segments_for(district: str, seg_len: float = 100.0) -> gpd.GeoDataFrame:
    poly = district_polygon(district)
    roads = gpd.read_file(
        RAW / "nepal-latest.osm.pbf", layer="lines", bbox=tuple(poly.total_bounds),
        where="highway IS NOT NULL", columns=["osm_id", "highway", "name"],
    )
    roads = roads[~roads.highway.isin(NOT_ROADS)]
    roads = gpd.clip(roads, poly).explode(index_parts=False)
    roads = roads[roads.geom_type == "LineString"].to_crs(UTM)

    segs = roads.drop(columns="geometry").assign(geometry=[cut(g, seg_len) for g in roads.geometry])
    segs = gpd.GeoDataFrame(segs.explode("geometry"), geometry="geometry", crs=UTM)
    segs = segs[segs.length > 20].reset_index(drop=True)
    segs["seg_id"] = segs.index
    segs["length_m"] = segs.length.round(1)
    return segs[["seg_id", "osm_id", "highway", "name", "length_m", "geometry"]].to_crs(4326)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--seg-len", type=float, default=100.0)
    a = ap.parse_args()
    segs = segments_for(a.district, a.seg_len)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out = INTERIM / f"{a.district.lower()}_segments.gpkg"
    segs.to_file(out)
    print(f"{len(segs)} segments, {segs.length_m.sum() / 1000:.0f} km -> {out}")
    print(segs.groupby("highway").length_m.sum().div(1000).round(1).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
