from nepal_roads.to_shp import short


def test_short_names_fit_shapefile_and_stay_unique():
    cols = [f"{r}_{b}_{y}" for r in ("road", "ring") for b in ("bsi", "ndvi") for y in range(2016, 2026)]
    names = [short(c) for c in cols]
    assert short("road_bsi_2016") == "rbsi16" and short("ring_ndvi_2025") == "gndvi25"
    assert max(map(len, names)) <= 10 and len(set(names)) == len(names)
    assert short("status") == "status"
