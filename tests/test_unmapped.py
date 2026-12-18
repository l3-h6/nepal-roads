import geopandas as gpd
from shapely.geometry import LineString

from nepal_roads.unmapped import unmapped


def test_unmapped_splits_no_osm_and_path_only():
    ms = gpd.GeoDataFrame({"width_meters": [8.0, 8.0, 8.0]}, crs=32644, geometry=[
        LineString([(0, 0), (1000, 0)]),        # matches an OSM road -> dropped
        LineString([(0, 500), (1000, 500)]),    # only an OSM footway nearby -> osm_path_only
        LineString([(0, 900), (400, 900)]),     # nothing nearby -> no_osm
    ])
    osm = gpd.GeoDataFrame({"highway": ["track", "footway"]}, crs=32644, geometry=[
        LineString([(0, 5), (1000, 5)]),
        LineString([(0, 510), (1000, 510)]),
    ])
    res = unmapped(ms, osm, buffer=20, min_len=100)
    km = res.groupby("status").length_m.sum()
    assert set(km.index) == {"no_osm", "osm_path_only"}
    assert abs(km["no_osm"] - 400) < 1 and abs(km["osm_path_only"] - 1000) < 1
