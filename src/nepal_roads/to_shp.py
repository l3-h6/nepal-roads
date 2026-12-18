"""Step 4: export the dated roads as a zipped shapefile (column names cut to 10 characters, with a key).

uv run python -m nepal_roads.to_shp --district Kaski   # -> data/out/kaski_shp/kaski_roads_shp.zip
"""
import argparse
import re
import zipfile

import geopandas as gpd
import pandas as pd

from nepal_roads.dating import OUT
from nepal_roads.extract import YEARS


def short(col: str) -> str:
    # road_bsi_2016 -> rbsi16, ring_ndvi_2016 -> gndvi16 (r = road, g = ring)
    return re.sub(r"^(road|ring)_(bsi|ndvi)_20(\d\d)$", lambda m: ("r" if m[1] == "road" else "g") + m[2] + m[3], col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    d = ap.parse_args().district.lower()

    roads = gpd.read_file(OUT / f"{d}_roads.gpkg")
    for y in YEARS:  # road-minus-ring contrast, the number dating uses
        roads[f"c{y % 100}"] = roads[f"road_bsi_{y}"] - roads[f"ring_bsi_{y}"]
    cols = [c for c in roads.columns if c != "geometry"]
    key = pd.DataFrame({"short": [short(c) for c in cols], "original": cols})
    key.loc[key.short.str.fullmatch(r"c\d\d"), "original"] = "road_bsi - ring_bsi, 20" + key.short.str[1:]
    assert key.short.str.len().max() <= 10 and key.short.is_unique, "shapefile column names must be unique and <= 10 chars"

    folder = OUT / f"{d}_shp"
    folder.mkdir(parents=True, exist_ok=True)
    roads.rename(columns=short).to_file(folder / f"{d}_roads.shp")
    key.to_csv(folder / "field_key.csv", index=False)

    back = gpd.read_file(folder / f"{d}_roads.shp")
    assert len(back) == len(roads) and (back.status.values == roads.status.values).all(), "shapefile did not read back"

    zip_path = folder / f"{d}_roads_shp.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.glob(f"{d}_roads.*")) + [folder / "field_key.csv"]:
            z.write(f, f.name)
    print(f"{len(roads)} segments -> {zip_path}")


if __name__ == "__main__":
    main()
