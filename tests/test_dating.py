import numpy as np
import pandas as pd

from nepal_roads.dating import date_road, label


def test_step_is_dated():
    assert date_road([0, 0, 0, .1, .1, .1, .1, .1, .1, .1])[0] == 2019


def test_flat_is_not_dated():
    assert date_road([.1] * 10)[0] is None


def test_gap_is_filled():
    assert date_road([0, 0, 0, 0, 0, np.nan, .2, .2, .2, .2])[0] in (2021, 2022)


def test_statuses():
    c = pd.DataFrame([[0] * 3 + [.1] * 7, [.1] * 10, [0] * 10, [np.nan] * 10], columns=range(2016, 2026))
    assert label(c).status.tolist() == ["new_2019", "existing_by_2016", "not_visible", "no_data"]
