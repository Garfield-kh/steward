"""Opt-in, STEWARD_STALE_FRAME_FIX=1: a frame another poll overtook is skipped,
not taken for a new episode that wipes the Ego state."""

from __future__ import annotations

from types import SimpleNamespace

from steward.ego.runtime import EgoRuntime


def _rt(stamp, episode=None):
    return SimpleNamespace(estimator=SimpleNamespace(stamp=stamp), _episode=episode)


def test_with_the_flag_an_overtaken_frame_is_stale(monkeypatch):
    monkeypatch.setenv("STEWARD_STALE_FRAME_FIX", "1")
    # The Ego state at t=88.07 received a SAM-segmented frame from t=87.9.
    assert EgoRuntime._stale_frame(_rt(88.07), {"stamp": 87.9})
    assert EgoRuntime._stale_frame(_rt(88.07, "ep-1"), {"stamp": 87.9, "episode": "ep-1"})


def test_a_new_episode_or_a_clock_set_far_back_is_not_stale(monkeypatch):
    monkeypatch.setenv("STEWARD_STALE_FRAME_FIX", "1")
    assert not EgoRuntime._stale_frame(_rt(88.07), {"stamp": 0.1})
    assert not EgoRuntime._stale_frame(_rt(88.07, "ep-1"), {"stamp": 87.9, "episode": "ep-2"})
    assert not EgoRuntime._stale_frame(_rt(88.07), {"stamp": 88.2})


def test_within_a_numbered_episode_a_frame_far_behind_is_still_stale(monkeypatch):
    monkeypatch.setenv("STEWARD_STALE_FRAME_FIX", "1")
    # A remote SAM poll fell more than 5 s behind; the sim numbers every load and reset.
    assert EgoRuntime._stale_frame(_rt(379.4, 3), {"stamp": 371.0, "episode": 3})
    assert not EgoRuntime._stale_frame(_rt(379.4, 3), {"stamp": 0.1, "episode": 4})
    assert not EgoRuntime._stale_frame(_rt(379.4), {"stamp": 371.0})  # no numbering: a clock set back


def test_without_the_flag_nothing_is_stale(monkeypatch):
    monkeypatch.delenv("STEWARD_STALE_FRAME_FIX", raising=False)
    assert not EgoRuntime._stale_frame(_rt(88.07), {"stamp": 87.9})
