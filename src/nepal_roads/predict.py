"""Road probability map for a district from a model trained with --cv none.

uv run python -m nepal_roads.predict --model data/out/unet/none_kaski/model.pt --district bajhang
# -> data/out/unet/none_kaski/predict/bajhang_prob.tif, plus the scores against that district's OSM roads
"""
import argparse
from pathlib import Path

import torch

from nepal_roads.chips import CHIPS
from nepal_roads.train import UNet, predict_tiles, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--district", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location=dev)
    model = UNet(len(ck["inputs"]), ck["base"]).to(dev)
    model.load_state_dict(ck["state"])
    files = sorted((CHIPS / a.district.lower()).glob("tile_*.tif"))
    if not files:
        raise SystemExit(f"No chips for {a.district}: run nepal_roads.chips first")
    c = predict_tiles(model, files, ck["inputs"], a.model.parent / "predict", dev)
    print(scores(c), f"-> {a.model.parent / 'predict' / (a.district.lower() + '_prob.tif')}")


if __name__ == "__main__":
    main()
