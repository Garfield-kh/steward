"""Offline checks for sampled triangle versus finger-pad intersections."""
import os
from pathlib import Path

import numpy as np
import pytest

from check_fold_contact import crossing_pairs, measure, pad_boxes, pad_contact, summarize


PAD = (np.zeros(3), np.array([.0075, .0015, .009]))
FACE = np.array([[0, 1, 2]])
CLOTH = np.array([[-.1, 0., -.1], [.1, 0., -.1], [0., 0., .1]])


def test_pad_inside_triangle_without_any_inside_vertices():
    # A rotated 15 x 18 mm section lies wholly within the triangle, 1 mm
    # below the nearest box face. Sampling only the three corners misses it.
    pose = np.array([[0., -1., 0., .3], [1., 0., 0., -.1], [0., 0., 1., .8], [0., 0., 0., 1.]])
    local = CLOTH + [0., .0005, 0.]
    world = local @ pose[:3, :3].T + pose[:3, 3]
    assert pad_contact(world, FACE, pose, PAD) == pytest.approx((1, 1., 270.))


def test_oblique_crossing_measures_surface_area_and_tangency_is_not_intrusion():
    oblique = CLOTH.copy()
    oblique[:, 1] = oblique[:, 0]/2
    assert pad_contact(oblique, FACE, np.eye(4), PAD) == pytest.approx((1, 1.5, 6*18*np.sqrt(1.25)))
    for y in (.0015, .002):
        assert pad_contact(CLOTH+[0, y, 0], FACE, np.eye(4), PAD) == (0, 0., 0.)


def test_crossings_exclude_touches_coplanar_overlaps_and_shared_vertices():
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    other = np.array([[.2, .2, -.3], [.2, .2, .3], [.3, .3, .3]])
    faces = np.arange(6).reshape(2, 3)
    points = np.vstack([base, other])
    assert crossing_pairs(points, faces) == 1
    assert crossing_pairs(points, faces[::-1]) == 1
    assert crossing_pairs(points, np.array([[0, 1, 2], [3, 4, 0]])) == 0
    assert crossing_pairs(np.vstack([base, other+[0., 0., .3]]), faces) == 0
    assert crossing_pairs(np.vstack([base, base]), faces) == 0


def test_finger_surface_checks_include_the_link_outside_the_pad_and_ignore_box_only_hits():
    class Rig:
        def fk(self, link, joints):
            transform = np.eye(4)
            transform[0, 3] = .2 if link == "R_link8" else .6
            return transform

    finger = np.array([[.04, -.002, 0.], [.04, .002, 0.], [.05, .002, 0.]])[None]
    cloth = np.array([[-.005, 0., -.005], [.005, 0., -.005], [0., 0., .005]])
    vertices = np.stack([cloth+[x, y, 0.] for x, y in ((.2, 0.), (.24, 0.), (.24, .002))])
    args = (vertices, FACE, np.zeros((3, 16)), Rig(), {7: PAD, 8: PAD})
    rows = measure(*args, fingers={7: finger, 8: finger})
    assert [r["pairs"] for r in rows] == [1, 0, 0]
    assert [r["finger_stl_pairs"] for r in rows] == [0, 1, 0]
    assert rows[1]["R_link8_stl_pairs"] == 1
    assert summarize(rows)["frames_crossing_fingers"] == summarize(rows)["finger_stl_pairs"] == 1
    assert "finger_stl_pairs" not in summarize(measure(*args))


@pytest.fixture
def cube_hull():
    from itertools import product
    from scipy.spatial import ConvexHull

    return ConvexHull(list(product((-.01, .01), repeat=3)))


def test_finger_hull_counts_buried_and_spanning_triangles_once_each(cube_hull):
    from check_fold_contact import finger_hull_pairs

    embedded = CLOTH*.04
    spanning = CLOTH + [0., .005, 0.]
    pose = np.array([[0., -1., 0., .3], [1., 0., 0., -.1], [0., 0., 1., .8], [0., 0., 0., 1.]])
    world = np.vstack([embedded, spanning]) @ pose[:3, :3].T + pose[:3, 3]
    faces = np.arange(6).reshape(2, 3)
    assert finger_hull_pairs(world, faces, pose, cube_hull) == 2


def test_finger_hull_rejects_tangency_and_overlapping_bounds_at_a_corner(cube_hull):
    from check_fold_contact import finger_hull_pairs

    # The triangle bounds overlap the cube on every axis. Its nearest
    # edge lies on x+z = 20 mm or entirely beyond the cube corner.
    for x in (.005, .006):
        points = np.array([[x, 0., .015], [.015, 0., x], [.015, 0., .015]])
        assert finger_hull_pairs(points, FACE, np.eye(4), cube_hull) == 0
    assert finger_hull_pairs(CLOTH+[0., .01, 0.], FACE, np.eye(4), cube_hull) == 0


def test_hull_totals_count_each_finger_and_preserve_optional_surface_fields(cube_hull):
    class Rig:
        def fk(self, link, joints):
            transform = np.eye(4)
            transform[1, 3] = joints[link.replace("link", "joint")]
            return transform

    # This patch is inside the solid hull but clear of both its shell and the pad.
    vertices = np.stack([CLOTH*.04 + [0., .004, 0.]]*3)
    joints = np.full((3, 16), .02)
    joints[0, 6] = 0.
    joints[:2, 15] = 0.
    args = (vertices, FACE, joints, Rig(), {7: PAD, 8: PAD})
    hulls = {7: cube_hull, 8: cube_hull}
    rows = measure(*args, hulls=hulls)
    assert [r["finger_hull_pairs"] for r in rows] == [2, 1, 0]
    assert [r["L_link7_hull_pairs"] for r in rows] == [1, 0, 0]
    assert [r["R_link8_hull_pairs"] for r in rows] == [1, 1, 0]
    report = summarize(rows)
    assert report["frames_inside_hulls"] == 2 and report["finger_hull_pairs"] == 3
    assert {"frames_crossing_fingers", "finger_stl_pairs"}.isdisjoint(report)
    shell = cube_hull.points[cube_hull.simplices]
    both = summarize(measure(*args, fingers={7: shell, 8: shell}, hulls=hulls))
    assert both["finger_hull_pairs"] == 3
    assert both["frames_inside"] == both["frames_crossing_fingers"] == both["finger_stl_pairs"] == 0
    plain = measure(*args)
    assert "finger_hull_pairs" not in plain[0] and "R_link8_hull_pairs" not in plain[0]
    assert {"frames_inside_hulls", "finger_hull_pairs"}.isdisjoint(summarize(plain))


def test_mixed_encoders_and_clear_frames_count_towards_the_mean():
    class Rig:
        def fk(self, link, joints):
            transform = np.eye(4)
            transform[1, 3] = joints[link.replace("link", "joint")]
            return transform

    joints = np.full((2, 16), .02)
    joints[0, 15] = 0.
    vertices = np.stack([CLOTH, CLOTH])
    boxes = {7: PAD, 8: PAD}
    rows = measure(vertices, FACE, joints, Rig(), boxes)
    assert rows[0]["R_link8_pairs"] == rows[0]["pairs"] == 1
    assert rows[1]["pairs"] == 0
    report = summarize(rows)
    assert report["frames_inside"] == 1 and report["peak_area_frame"] == 0
    assert report["mean_area_mm2"] == pytest.approx(135.)
    with pytest.raises(ValueError, match="indices"):
        measure(vertices, np.array([[-1, 1, 2]]), joints, Rig(), boxes)
    with pytest.raises(ValueError, match="joints"):
        measure(vertices, FACE, joints[:, :14], Rig(), boxes)


@pytest.mark.skipif(not os.getenv("ROBODOJO_ASSETS"), reason="requires X5 finger meshes")
def test_binary_mesh_bounds_match_the_distal_usd_colliders():
    from port import Rig

    boxes = pad_boxes(Path(os.environ["ROBODOJO_ASSETS"]))
    for index, y in ((7, -22.994417), (8, 22.994417)):
        center, half = boxes[index]
        np.testing.assert_allclose(center*1000, [63.5, y, -1.196808], atol=1.e-5)
        np.testing.assert_allclose(half*1000, [7.5, 1.5, 9.16396], atol=1.e-5)

    rig = Rig("robodojo-arx-x5")
    q = dict(rig.arm["home"])
    q["L_joint7"], q["L_joint8"] = .005, .014
    transform = rig.fk("L_link7", q)
    gap_axis = transform[:3, 1]
    centers = [rig.fk(f"L_link{i}", q) @ np.r_[boxes[i][0], 1.] for i in (7, 8)]
    gap = (centers[0][:3]-centers[1][:3]) @ gap_axis - sum(half[1] for _, half in boxes.values())
    # X5 finger mounts sit 24.896 and 24.900 mm from center. Each inner pad
    # surface extends 24.494417 mm back toward the other finger.
    nominal_mm = 24.896 + 24.900 - 2*24.494417
    assert gap*1000 == pytest.approx(5 + 14 + nominal_mm, abs=.01)
