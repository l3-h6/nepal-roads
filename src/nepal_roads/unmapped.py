"""Roads Microsoft detected from Bing imagery that OpenStreetMap does not have, for one district.

uv run python -m nepal_roads.unmapped --district Bajhang   # -> data/out/bajhang_unmapped.gpkg

Needs data/raw/ms_roads/NPL.parquet (Microsoft ML Road Detections, ODbL):
https://data.source.coop/nlebovits/microsoft-ml-road-detections/road-detections/by_country/country=NPL/NPL.parquet
"""
import argparse

import geopandas as gpd
import pandas as pd

from nepal_roads.dating import OUT
from nepal_roads.segments import NOT_ROADS, RAW, UTM, district_polygon

# OSM lines that are trails, not roads. Proposed/under-construction roads count as roads here.
TRAILS = tuple(h for h in NOT_ROADS if h not in ("proposed", "construction"))


def unmapped(ms: gpd.GeoDataFrame, osm: gpd.GeoDataFrame, buffer: float = 20.0, min_len: float = 100.0):
    """Parts of the Microsoft lines farther than `buffer` m from OSM, as pieces of at least `min_len` m.

    Both inputs in a metre CRS. `osm` needs a `highway` column. Each piece is labelled
    no_osm (nothing in OSM nearby) or osm_path_only (only an OSM trail nearby, maybe since widened).
    """
    near_any = osm.buffer(buffer).union_all()
    near_road = osm[~osm.highway.isin(TRAILS)].buffer(buffer).union_all()
    out = []
    for label, mask in (("no_osm", near_any), ("not_osm_road", near_road)):
        pieces = ms.assign(geometry=ms.difference(mask)).explode(index_parts=False)
        # shortcut: drops leftovers under min_len (junction stubs, misalignment slivers); lower it if real short spurs matter.
        pieces = pieces[pieces.length >= min_len]
        out.append(pieces.assign(status=label))
    no_osm, not_road = out
    # A piece that is not near an OSM road but is near an OSM path: the part of not_road that no_osm does not cover.
    path_only = not_road.assign(geometry=not_road.difference(no_osm.buffer(1).union_all())).explode(index_parts=False)
    path_only = path_only[path_only.length >= min_len].assign(status="osm_path_only")
    res = pd.concat([no_osm, path_only], ignore_index=True)
    res["length_m"] = res.length.round(1)
    return gpd.GeoDataFrame(res, geometry="geometry", crs=ms.crs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--buffer", type=float, default=20.0, help="m; MS lines closer than this to OSM count as mapped")
    ap.add_argument("--min-len", type=float, default=100.0)
    a = ap.parse_args()
    d = a.district.lower()

    poly = district_polygon(a.district)
    box = tuple(poly.total_bounds)
    ms = gpd.read_parquet(RAW / "ms_roads" / "NPL.parquet", bbox=box, columns=["width_meters", "geometry"])
    ms = gpd.clip(ms.set_crs(4326, allow_override=True), poly).explode(index_parts=False)
    ms = ms[ms.geom_type == "LineString"].to_crs(UTM)
    # Compare against every OSM highway line, trails included, but buffer them out of the district edge too.
    osm = gpd.read_file(RAW / "nepal-latest.osm.pbf", layer="lines", bbox=box,
                        where="highway IS NOT NULL", columns=["highway"]).to_crs(UTM)

    res = unmapped(ms, osm, a.buffer, a.min_len)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{d}_unmapped.gpkg"
    res.to_crs(4326).to_file(out)

    osm_road_km = gpd.clip(osm[~osm.highway.isin(NOT_ROADS)], poly.to_crs(UTM)).length.sum() / 1000
    print(f"{a.district}: Microsoft {ms.length.sum() / 1000:.0f} km, OSM roads {osm_road_km:.0f} km (buffer {a.buffer:g} m)")
    print(res.groupby("status").length_m.agg(km=lambda s: round(s.sum() / 1000), pieces="count").to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
