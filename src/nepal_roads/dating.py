"""Step 3: label each segment new_<year> / existing_by_2016 / not_visible / no_data, plus a sample to check by eye.

uv run python -m nepal_roads.dating --district Kaski
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from nepal_roads.extract import YEARS

INTERIM = Path("data/interim")
OUT = Path("data/out")


def date_road(values, years=YEARS, min_jump=0.05):
    """Year of the largest step up in road-minus-ring bareness, or None if the step is under min_jump."""
    v = pd.Series(np.asarray(values, float)).interpolate(limit_direction="both").to_numpy()
    best_k, best_jump = None, 0.0
    for k in range(1, len(v)):
        jump = v[k:].mean() - v[:k].mean()
        if jump > best_jump:
            best_k, best_jump = k, jump
    return (years[best_k] if best_k is not None and best_jump >= min_jump else None), best_jump


def label(contrast: pd.DataFrame, min_jump=0.05, visible=0.02) -> pd.DataFrame:
    res = contrast.apply(lambda r: pd.Series(date_road(r, min_jump=min_jump), index=["year", "jump"]), axis=1)
    res["year"] = res.year.astype("Int64")
    res["status"] = np.select(
        [contrast.isna().all(axis=1), res.year.notna(), contrast.mean(axis=1) > visible],
        ["no_data", "new_" + res.year.astype(str), "existing_by_2016"],
        "not_visible",
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--min-jump", type=float, default=0.05)
    ap.add_argument("--visible", type=float, default=0.02)
    a = ap.parse_args()
    d = a.district.lower()

    segs = gpd.read_file(INTERIM / f"{d}_segments.gpkg")
    stats = pd.concat(map(pd.read_csv, sorted((INTERIM / "gee" / d).glob("batch_*.csv")))).set_index("seg_id")
    if len(stats) < len(segs):
        print(f"warning: only {len(stats)}/{len(segs)} segments extracted so far")
    contrast = pd.DataFrame({y: stats[f"road_bsi_{y}"] - stats[f"ring_bsi_{y}"] for y in YEARS})

    out = segs.merge(label(contrast, a.min_jump, a.visible), left_on="seg_id", right_index=True)
    out = out.merge(stats, left_on="seg_id", right_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_file(OUT / f"{d}_roads.gpkg")

    # Sample to check by eye: up to 20 per status; fill true_year in the CSV.
    sample = out.sample(frac=1, random_state=0).groupby("status").head(20)
    mid = sample.geometry.interpolate(0.5, normalized=True)  # a point on the road, unlike a centroid
    sample = sample.assign(lon=mid.x, lat=mid.y, true_year="", note="")
    sample[["seg_id", "osm_id", "highway", "status", "year", "jump", "lon", "lat", "true_year", "note"]].to_csv(
        OUT / f"{d}_validation_sample.csv", index=False)
    print(out.status.value_counts().to_string())


if __name__ == "__main__":
    main()
