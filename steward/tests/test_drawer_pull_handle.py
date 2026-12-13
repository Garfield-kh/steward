"""Opt-in pull record at the handle the gripper let go."""
import pytest

from steward.ego.skills import SkillExecutor

FLAG = "STEWARD_DRAWER_PULL_HANDLE_FIX"


def _executor():
    ex = object.__new__(SkillExecutor)
    ex._pulls = {}
    return ex


# A cabinet open: planned handle at x = 2.56, found 9 cm along the arm, pulled 0.28 m.
PLAN = {"drawer": "e:3", "axis": [-1.0, 0.0], "handle": [2.5635, 0.59, 0.66], "releasedAt": [2.19, 0.59]}


def test_off_the_pull_is_remembered_from_the_planned_handle(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    ex = _executor()
    ex._remember_pull(dict(PLAN), 0.28)
    assert ex.pull_of("e:3")["handle"][0] == pytest.approx(2.2835)


def test_on_the_pull_is_remembered_where_the_gripper_let_go(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    ex = _executor()
    ex._remember_pull(dict(PLAN), 0.28)
    pull = ex.pull_of("e:3")
    assert pull["handle"] == pytest.approx([2.19, 0.59, 0.66])
    assert pull["distance"] == pytest.approx(0.28)
