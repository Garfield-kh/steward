"""Opt-in, STEWARD_RELEASE_SPAN_FIX=1: a released object does not keep the
span of the place it was picked from, so views of it where it was put down still join its track."""

from __future__ import annotations

import numpy as np


def _released(monkeypatch, flag: bool):
    from steward.assets.generators import steward_bot
    from steward.ego.estimator import EgoEstimator, Track, _small_observations_apart

    if flag:
        monkeypatch.setenv("STEWARD_RELEASE_SPAN_FIX", "1")
    else:
        monkeypatch.delenv("STEWARD_RELEASE_SPAN_FIX", raising=False)
    est = EgoEstimator(robot_model=steward_bot().to_dict())
    # Screw e:10 held over hole_2, its span still the box at its pick spot.
    est.tracks["e:10"] = Track(id="e:10", category_counts={"toy_screw": 40.0}, pos=np.array([-0.1075, -0.6009, 0.8047]),
                               var=np.full(3, 1e-4), yaw=0.0, yaw_var=1e-4, size=np.array([0.043, 0.037, 0.063]),
                               observations=261, first_seen=0.0, last_seen=0.0, existence=1.0, label="toy_screw",
                               held=True, span=np.array([[0.3161, -0.6964, 0.7757], [0.3804, -0.6339, 0.8186]]))
    est.held_id = "e:10"
    assert est.release_at("e:10", [-0.1168, -0.6021])
    seen_at_spot = np.array([[-0.131, -0.633, 0.786], [-0.090, -0.592, 0.840]])  # its view at the hole, t=31.8
    return est.tracks["e:10"], _small_observations_apart(est.tracks["e:10"].span, seen_at_spot)


def test_with_the_flag_the_released_screw_forgets_the_span_of_its_pick_spot(monkeypatch):
    track, apart = _released(monkeypatch, True)
    assert track.span is None and not apart


def test_without_the_flag_the_view_at_the_release_spot_is_called_another_piece(monkeypatch):
    track, apart = _released(monkeypatch, False)
    assert track.span is not None and apart
