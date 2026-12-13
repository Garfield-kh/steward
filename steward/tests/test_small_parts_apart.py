"""Opt-in separation of small parts laid out in a row."""
import numpy as np

from steward.ego.estimator import _small_observations_apart


def _span(cx, cy, w=0.046, h=0.067):
    lo = np.array([cx - w / 2, cy - w / 2, 0.75])
    return np.array([lo, lo + [w, w, h]])


def test_screws_five_centimetres_apart_stay_two_with_the_flag(monkeypatch):
    a, b = _span(0.32, -0.80), _span(0.30, -0.75)
    monkeypatch.delenv("STEWARD_SMALL_PARTS_APART_FIX", raising=False)
    assert not _small_observations_apart(a, b)  # default: 4 mm gap is under the 2 cm allowance
    monkeypatch.setenv("STEWARD_SMALL_PARTS_APART_FIX", "1")
    assert _small_observations_apart(a, b)


def test_two_views_of_one_screw_still_merge_with_the_flag(monkeypatch):
    monkeypatch.setenv("STEWARD_SMALL_PARTS_APART_FIX", "1")
    assert not _small_observations_apart(_span(0.32, -0.80), _span(0.335, -0.79))
    big = np.array([[0.0, 0.0, 0.75], [0.2, 0.05, 0.8]])  # larger pieces keep the default policy
    assert not _small_observations_apart(big, _span(0.25, 0.02))
