# nepal-roads

Existing roads and newly built roads in Nepal, from OpenStreetMap and Sentinel-2 (2016–2025).

## How it works
1. Take the OSM roads of a district and cut them into ~100 m segments.
2. For each year, take an Oct–Dec Sentinel-2 composite. Measure bareness (BSI) on the road (10 m buffer) and in a 30–60 m ring around it.
3. A sudden, lasting jump in road-minus-ring bareness means the segment was built that year. No jump but visible means it existed by 2016.

## Set up on a new machine
```bash
git clone <this repo> nepal-roads && cd nepal-roads
uv sync                                  # Python 3.15 + deps; torch wheel is CUDA 13 (needs an NVIDIA driver that supports it)
./get_data.sh                            # OSM extract + Microsoft roads into data/raw/ (district boundaries are in git)
uv run earthengine authenticate          # once per machine
uv run pytest -q
```
Everything under `data/` except the district boundaries is git-ignored. To skip the Earth Engine download, copy `data/interim/chips/` (about 2.4 GB) from the old machine instead of re-running `chips`. A fresh OSM download is newer than the one the existing chips and segments were made from, so labels can differ slightly; copy `data/raw/nepal-latest.osm.pbf` too if you need the exact same labels.

## One-time setup
1. Sign up for Earth Engine at https://code.earthengine.google.com/register (noncommercial). Create or choose a Google Cloud project and register it for Earth Engine.
2. Run `uv sync`.
3. Run `uv run earthengine authenticate`.

Already downloaded into `data/raw/`:
- `nepal-latest.osm.pbf`: Geofabrik, 2026-12-17, checksum verified.
- `npl_districts.geojson`: geoBoundaries ADM2, 75 districts (2006 boundaries, coarse).

## Run (example: Kaski)
```bash
uv run python -m nepal_roads.segments --district Kaski                     # done: 19,857 segments, 1,929 km
uv run python -m nepal_roads.extract  --district Kaski --project YOUR_GEE_PROJECT   # resumable batches
uv run python -m nepal_roads.dating   --district Kaski                     # -> data/out/kaski_roads.gpkg
uv run pytest
```

Outputs:
- `data/out/<district>_roads.gpkg`: per segment, `status` (`new_<year>` / `existing_by_2016` / `not_visible` / `no_data`), `year`, `jump`, and the raw yearly values.
- `data/out/<district>_validation_sample.csv`: up to 20 segments per status. Fill in `true_year` by looking at the yearly imagery, then tune `--min-jump` and `--visible`.

## Deep learning (U-Net, OSM roads as labels)
```bash
uv run python -m nepal_roads.chips --district Kaski --project YOUR_GEE_PROJECT    # S2 Oct-Dec 2025 + DEM tiles + OSM labels
uv run python -m nepal_roads.train --districts kaski bajhang --cv district         # train on one district, test on the other
uv run python -m nepal_roads.train --districts kaski bajhang --cv blocks --k 5     # spatial-block cross-validation
uv run python -m nepal_roads.train --districts kaski --cv none                     # final model
uv run python -m nepal_roads.predict --model data/out/unet/none_kaski/model.pt --district bajhang
```
On Google Colab (free T4): open [colab/nepal_roads_unet.ipynb](https://colab.research.google.com/github/l3-h6/nepal-roads/blob/main/colab/nepal_roads_unet.ipynb) and Run all; it keeps tiles and results in Google Drive and resumes after a disconnect (`--resume`).

Results: `data/out/unet/<run>/metrics.csv` and `*_prob.tif` maps. See the docstring in `train.py` for what the metrics mean.

## Licence
Outputs derived from OSM fall under the ODbL ("© OpenStreetMap contributors", share-alike). Sentinel-2 data is free to use. Google Earth historical imagery may be used for viewing and checking only, not as training data.
