import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from nepal_roads.chips import IGNORE, road_class  # noqa: E402
from nepal_roads.train import UNet, assign_folds, counts, loss_fn, scores  # noqa: E402


def test_road_class():
    assert [road_class(h) for h in ("primary_link", "tertiary", "unclassified", "track")] == [1, 1, 2, 3]


def test_relaxed_counts_tolerate_offset_and_ignore():
    lab = torch.zeros(1, 20, 20, dtype=torch.uint8)
    lab[0, 10, :] = 3                                 # a track along row 10
    lab[0, :, :5] = IGNORE                            # left edge outside the district
    prob = torch.zeros(1, 20, 20)
    prob[0, 12, :] = 0.9                              # predicted 2 px off: still a hit at tol=2
    prob[0, 0, 15] = 0.9                              # far from any road: a miss
    c = counts(prob, lab, tol=2)
    assert c["gt_track"] == 15 and c["hit_track"] == 15
    assert c["pred"] == 16 and c["pred_hit"] == 15    # predictions in the ignore area don't count
    s = scores(c)
    assert s["recall_track"] == 1.0 and s["precision"] == round(15 / 16, 4)
    assert counts(prob, lab, tol=1)["hit_track"] == 0


def test_folds_keep_blocks_together_and_districts_apart():
    t = pd.DataFrame({"district": ["a"] * 4 + ["b"] * 4, "row": [0, 0, 1, 2] * 2, "col": [0, 1, 1, 0] * 2})
    f = assign_folds(t, "blocks", k=2)
    assert f.iloc[0] == f.iloc[1] == f.iloc[2]       # rows 0-1, cols 0-1 are one 2x2 block
    assert set(f) == {0, 1}
    assert list(assign_folds(t, "district", 2)) == [0] * 4 + [1] * 4


def test_unet_shape_and_loss_runs():
    m = UNet(8, base=8)
    x = torch.randn(2, 8, 64, 64)
    lab = torch.from_numpy(np.random.randint(0, 2, (2, 64, 64)).astype("uint8"))
    lab[:, :4] = IGNORE
    out = m(x)
    assert out.shape == (2, 64, 64)
    loss_fn(out, lab).backward()


def test_cached_crops_match_disk_crops(tmp_path):
    import random
    import rasterio
    from nepal_roads.chips import INPUTS, TILE
    from nepal_roads.train import Crops
    a = np.random.rand(len(INPUTS) + 1, TILE, TILE).astype("float32")
    a[-1] = np.random.randint(0, 2, (TILE, TILE))  # every crop has roads, so no crop is rejected at random
    f = tmp_path / "tile_r000_c000.tif"
    with rasterio.open(f, "w", driver="GTiff", width=TILE, height=TILE, count=len(a), dtype="float32") as dst:
        dst.write(a)
    out = []
    for cache in (False, True):
        random.seed(1)
        out.append(Crops([f], INPUTS, 64, 3, cache)[0])
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
