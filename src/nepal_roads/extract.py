"""Step 2: yearly Sentinel-2 bare-soil index (BSI) and NDVI for each segment, on the road and in a 30-60 m ring.

uv run python -m nepal_roads.extract --district Kaski --project YOUR_GEE_PROJECT

Runs in batches straight from Earth Engine (no Drive export). Finished batches are skipped, so a re-run resumes.
"""
import argparse
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

INTERIM = Path("data/interim")
YEARS = list(range(2016, 2026))  # Sentinel-2 L1C over Nepal is usable from late 2016


def s2_median(year: int, aoi: ee.Geometry, bands=("B2", "B4", "B8", "B11")) -> ee.Image:
    # Oct-Dec: after the monsoon clouds, before most snow, avoids the spring forest-fire haze.
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(aoi)
          .filterDate(f"{year}-10-01", f"{year}-12-31").linkCollection(cs, ["cs_cdf"])
          .map(lambda i: i.updateMask(i.select("cs_cdf").gte(0.6))))
    return s2.select(list(bands)).median().divide(10000)


def composite(year: int, aoi: ee.Geometry) -> ee.Image:
    m = s2_median(year, aoi)
    bsi = m.expression("((s + r) - (n + b)) / ((s + r) + (n + b))",
                       {"s": m.select("B11"), "r": m.select("B4"), "n": m.select("B8"), "b": m.select("B2")})
    ndvi = m.normalizedDifference(["B8", "B4"])
    return bsi.rename(f"bsi_{year}").addBands(ndvi.rename(f"ndvi_{year}"))


def band_names(years=YEARS):
    return [b for y in years for b in (f"bsi_{y}", f"ndvi_{y}")]


def batch_stats(stack: ee.Image, segs: gpd.GeoDataFrame) -> pd.DataFrame:
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry(g.__geo_interface__), {"seg_id": int(s)}) for s, g in zip(segs.seg_id, segs.geometry)
    ])
    regions = {
        "road": fc.map(lambda f: f.buffer(10)),
        "ring": fc.map(lambda f: f.setGeometry(f.buffer(60).geometry().difference(f.buffer(30).geometry(), 1))),
    }
    cols = ["seg_id"] + band_names()
    out = []
    for tag, region in regions.items():
        t = stack.reduceRegions(region, ee.Reducer.mean(), scale=10, tileScale=4).select(cols, None, False)
        df = ee.data.computeFeatures({"expression": t, "fileFormat": "PANDAS_DATAFRAME"})
        df = df.reindex(columns=cols)  # a band that is all-masked comes back missing
        out.append(df.set_index("seg_id").add_prefix(f"{tag}_"))
    return pd.concat(out, axis=1).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    ap.add_argument("--batch", type=int, default=500)
    a = ap.parse_args()

    ee.Initialize(project=a.project)
    segs = gpd.read_file(INTERIM / f"{a.district.lower()}_segments.gpkg")
    aoi = ee.Geometry.Rectangle(list(segs.total_bounds))
    stack = ee.Image.cat([composite(y, aoi) for y in YEARS])

    out_dir = INTERIM / "gee" / a.district.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    n = (len(segs) + a.batch - 1) // a.batch
    for i in range(n):
        f = out_dir / f"batch_{i:04d}.csv"
        if f.exists():
            continue
        batch_stats(stack, segs.iloc[i * a.batch:(i + 1) * a.batch]).to_csv(f, index=False)
        print(f"batch {i + 1}/{n} -> {f}")
    print("done")


if __name__ == "__main__":
    main()
