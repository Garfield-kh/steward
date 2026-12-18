"""Offline checks for Universal Ego perception and manipulation."""

from __future__ import annotations

import dataclasses
import threading
from typing import Any

import numpy as np
import pytest

import steward.ego.universal_runtime as ur
from steward.ego.universal_runtime import UniversalEgoRuntime, _TrackedObject
from steward.net import HttpError


class _StubLink:
    """Minimal in-memory Robot Port link requiring no sockets."""

    def __init__(self, *, fixed_base: bool = False, holding: bool = False) -> None:
        self.fixed_base = fixed_base
        self.holding = holding
        self.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._t = 0.0

    def identity(self) -> dict[str, Any]:
        return {"body": "metaworld-sawyer" if self.fixed_base else "steward-bot", "fixedBase": self.fixed_base}

    def proprioception(self) -> dict[str, Any]:
        self._t += 0.05
        return {
            "stamp": self._t,
            "odometry": dict(self.odometry),
            "joints": {"lift": 0.55, "reach": 0.25, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0},
            "gripper": {"state": "closed" if self.holding else "open", "holding": self.holding},
        }

    def command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        return self.proprioception()


def _make_runtime(*, fixed_base: bool = False) -> UniversalEgoRuntime:
    link = _StubLink(fixed_base=fixed_base)
    rt = UniversalEgoRuntime(link, body=link.identity()["body"], identity=link.identity())
    rt.spec = dataclasses.replace(rt.spec, fixed_base=fixed_base)
    return rt


def _add_obj(
    rt: UniversalEgoRuntime,
    eid: str,
    category: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float] = (0.06, 0.06, 0.08),
    *,
    affordances: tuple[str, ...] = ("graspable",),
    color: str = "gray",
) -> _TrackedObject:
    c = np.asarray(center, dtype=float)
    s = np.asarray(size, dtype=float)
    obj = _TrackedObject(
        id=eid,
        category=category,
        categories={category: 0.95},
        prompts=[category],
        prompt_scores={category: 0.95},
        center=c,
        size=s,
        yaw=0.0,
        bottom_z=float(c[2] - s[2] / 2.0),
        top_z=float(c[2] + s[2] / 2.0),
        interior_z=None,
        rim_z=None,
        color=color,
        confidence=0.95,
        uncertainty_m=0.01,
        last_seen=0.0,
        affordances=list(affordances),
    )
    rt.objects[eid] = obj
    return obj



def test_live_observation_timeout_and_busy_use_existing_tracks(monkeypatch):
    rt = _make_runtime()
    _add_obj(rt, "e:mug", "mug", (0.45, 0.1, 0.85))
    entered, release = threading.Event(), threading.Event()

    def stalled_sensors():
        entered.set()
        assert release.wait(timeout=5)
        return {"stamp": 100.0}

    monkeypatch.setattr(rt.link, "sensors", stalled_sensors, raising=False)
    monkeypatch.setattr(ur, "_LIVE_OBSERVATION_BUDGET_S", 0.25)
    try:
        response = rt.observe({"prompts": ["mug"]})
        assert entered.is_set()
        assert response["perceptionStatus"] == "budgetExceeded"
        assert [o["id"] for o in response["objects"]] == ["e:mug"]
        assert rt.observe()["perceptionStatus"] == "busy"
    finally:
        release.set()
        rt.stop()
    assert not rt._live_worker.is_alive()
    assert rt.stamp != 100.0


def test_status_cache_isolates_responses_and_does_not_mix_jobs():
    rt = _make_runtime()
    route = "/skill/status"
    original = rt.read_status(route, "a", lambda: {"state": "running", "events": [1]})
    original["events"].clear()
    ready, release = threading.Event(), threading.Event()

    def hold_state():
        with rt._lock:
            ready.set()
            release.wait(timeout=5)

    thread = threading.Thread(target=hold_state)
    thread.start()
    try:
        assert ready.wait(timeout=2)
        response = rt.read_status(route, "a", lambda: pytest.fail("blocked read"))
        assert response == {"state": "running", "events": [1], "snapshotBusy": True}
        with pytest.raises(HttpError) as exc:
            rt.read_status(route, "b", lambda: pytest.fail("blocked read"))
        assert exc.value.status == 503
    finally:
        release.set()
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert rt.read_status(route, "a", lambda: {"state": "succeeded"}) == {"state": "succeeded"}
