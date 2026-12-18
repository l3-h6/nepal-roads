"""Deep-learning inputs: 512x512 px (5.12 km) GeoTIFF tiles of Sentinel-2 + elevation + slope, with OSM roads as labels.

uv run python -m nepal_roads.chips --district Kaski --project YOUR_GEE_PROJECT   # -> data/interim/chips/kaski/

Each tile has bands B2 B3 B4 B8 B11 B12 (reflectance), elev (m), slope (deg), label.
label: 0 no OSM road, 1 major (tertiary and up), 2 minor (unclassified/residential/service/...), 3 track,
255 ignore (outside the district, or no cloud-free Sentinel-2 pixel).
Resumable: finished tiles are skipped.
"""
import argparse
import io
from concurrent.futures import ThreadPoolExecutor

import ee
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

from nepal_roads.extract import INTERIM, s2_median
from nepal_roads.segments import NOT_ROADS, RAW, UTM, district_polygon

BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
INPUTS = BANDS + ["elev", "slope"]
TILE, PX = 512, 10.0
NODATA = -9999.0
MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary"}
IGNORE = 255
CHIPS = INTERIM / "chips"


def road_class(highway: str) -> int:
    h = highway.removesuffix("_link")
    return 1 if h in MAJOR else 3 if h == "track" else 2


def image(year: int, aoi: ee.Geometry) -> ee.Image:
    s2 = s2_median(year, aoi, BANDS)
    dem_ic = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem = dem_ic.mosaic().setDefaultProjection(dem_ic.first().projection()).rename("elev")
    slope = ee.Terrain.slope(dem).rename("slope")
    return s2.addBands(dem).addBands(slope).toFloat().unmask(NODATA)


def tile_grid(poly_utm) -> list[tuple[int, int, float, float]]:
    """(row, col, x0, y0) of every tile whose square touches the district."""
    x0, y0, x1, y1 = poly_utm.total_bounds
    size = TILE * PX
    out = []
    for r in range(int(np.ceil((y1 - y0) / size))):
        for c in range(int(np.ceil((x1 - x0) / size))):
            tx, ty = x0 + c * size, y1 - r * size  # top-left corner
            if poly_utm.intersects(box(tx, ty - size, tx + size, ty)).any():
                out.append((r, c, tx, ty))
    return out


def label_tile(roads_utm, poly_utm, transform, valid) -> np.ndarray:
    shape = (TILE, TILE)
    tx, ty = transform.c, transform.f
    roads_utm = roads_utm.cx[tx:tx + TILE * PX, ty - TILE * PX:ty]
    # Draw minor roads first so a major road wins where they overlap.
    roads = roads_utm.assign(k=roads_utm.highway.map(road_class)).sort_values("k", key=lambda k: k.map({2: 0, 3: 1, 1: 2}))
    lab = rasterize(zip(roads.geometry, roads.k), out_shape=shape, transform=transform, fill=0,
                    all_touched=True, dtype="uint8") if len(roads) else np.zeros(shape, "uint8")
    outside = geometry_mask(poly_utm.geometry, shape, transform)  # True outside the district
    lab[outside | ~valid] = IGNORE
    return lab


def fetch(img, r, c, tx, ty, roads, poly, out_dir):
    f = out_dir / f"tile_r{r:03d}_c{c:03d}.tif"
    if f.exists():
        return None
    grid = {"dimensions": {"width": TILE, "height": TILE}, "crsCode": f"EPSG:{UTM}",
            "affineTransform": {"scaleX": PX, "shearX": 0, "translateX": tx, "shearY": 0, "scaleY": -PX, "translateY": ty}}
    raw = ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": grid, "bandIds": INPUTS})
    with rasterio.MemoryFile(io.BytesIO(raw)) as m, m.open() as src:
        x = src.read().astype("float32")
    transform = from_origin(tx, ty, PX, PX)
    valid = (x[:len(BANDS)] > NODATA / 2).all(0)
    lab = label_tile(roads, poly, transform, valid)
    tmp = f.with_suffix(".tmp")
    with rasterio.open(tmp, "w", driver="GTiff", width=TILE, height=TILE, count=len(INPUTS) + 1, dtype="float32",
                       crs=f"EPSG:{UTM}", transform=transform, nodata=None) as dst:
        dst.write(np.concatenate([x, lab[None].astype("float32")]))
        dst.descriptions = tuple(INPUTS + ["label"])
    tmp.rename(f)  # a crash mid-write never leaves a half tile that the resume would skip
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--year", type=int, default=2025, help="Oct-Dec composite; closest to the 2026 OSM extract")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    ee.Initialize(project=a.project)
    poly = district_polygon(a.district)
    poly_utm = poly.to_crs(UTM)
    roads = gpd.read_file(RAW / "nepal-latest.osm.pbf", layer="lines", bbox=tuple(poly.total_bounds),
                          where="highway IS NOT NULL", columns=["highway"])
    roads = roads[~roads.highway.isin(NOT_ROADS)].to_crs(UTM)
    img = image(a.year, ee.Geometry.Rectangle(list(poly.total_bounds)))

    out_dir = CHIPS / a.district.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = tile_grid(poly_utm)
    print(f"{a.district}: {len(tiles)} tiles, {len(roads)} OSM road lines")
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(fetch, img, r, c, tx, ty, roads, poly_utm, out_dir) for r, c, tx, ty in tiles]
        for i, j in enumerate(jobs, 1):
            if (f := j.result()) is not None:
                print(f"{i}/{len(jobs)} {f.name}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
