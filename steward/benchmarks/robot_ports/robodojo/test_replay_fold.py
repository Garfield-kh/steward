"""Cohort and initial conditions for the public garment replay."""
import json

import numpy as np
import pytest

from replay_fold import (
    CHECKS, DEPTH_RECORDINGS, FIELDS, GREEN, MINT, RECORDINGS, STARS, STRIPES, fitted_layout, targets,
)


@pytest.mark.parametrize("recording", [STARS, CHECKS, GREEN, STRIPES, MINT])
def test_targets_verify_frame_alignment_before_replay(recording):
    states = np.arange(recording.states*14, dtype=float).reshape(recording.states, 14)
    h5 = {"additional_info/frequency": np.array(25)}
    for key, stream in zip(FIELDS, np.split(states, [6, 7, 13], axis=1), strict=True):
        h5["state/"+key+"s"] = stream
        h5["action/"+key+"s"] = np.roll(stream, -1, axis=0)
    np.testing.assert_array_equal(targets(h5, recording), states[1:])
    with pytest.raises(ValueError, match="aligned"):
        targets(h5, CHECKS if recording == STARS else STARS)
    h5["action/"+FIELDS[0]+"s"][4, 0] += 1
    with pytest.raises(ValueError, match="aligned"):
        targets(h5, recording)


def test_mint_uses_the_green_material_on_the_stars_template():
    digest = "4d9273543f66d1bc3aba09f15a8cb1d1015919c5383551ab90c0598125d514b6"
    assert RECORDINGS[digest] == DEPTH_RECORDINGS[digest] == MINT
    assert (MINT.episode, MINT.states) == ("0000004", 302)
    assert (MINT.template, MINT.shirt) == (STARS.template, STARS.shirt)
    assert MINT.material == GREEN.material
    assert MINT.orientation == pytest.approx((.98270074, .01712467, .00850636, .18421084))


def test_fitted_layout_does_not_edit_the_evaluation_template(tmp_path):
    template = tmp_path/"Eval_Layout/RoboDojo/arx_x5/0/fold_clothes_1.json"
    template.parent.mkdir(parents=True)
    item = dict(category_idx=4, default_pos=[0., 0., .2], visual={})
    baseline = dict(Garment=dict(Top_Long=[item]))
    template.write_text(json.dumps(baseline))
    fitted, = fitted_layout(tmp_path)["Garment"]["Top_Long"]
    assert fitted["default_pos"] == [.0093459, -.12748435, .2]
    assert json.loads(template.read_bytes()) == baseline
    item["category_idx"] = 9
    template.write_text(json.dumps(baseline))
    with pytest.raises(ValueError, match="Top_Long"):
        fitted_layout(tmp_path)


@pytest.mark.parametrize("recording,layout,shirt,xy,material", [
    (CHECKS, 0, 9, [-.0120134, -.1129045], "SolarPanel004"),
    (GREEN, 0, 9, [-.01587734, -.092662], "PaintedPlaster003"),
    (STRIPES, 0, 9, [.00758054, -.09755084], "ChristmasTreeOrnament003"),
    (MINT, 1, 4, [.01148240, -.11794104], "PaintedPlaster003"),
])
def test_shirts_keep_their_own_pose_and_material(tmp_path, recording, layout, shirt, xy, material):
    template = tmp_path/f"Eval_Layout/RoboDojo/arx_x5/0/fold_clothes_{layout}.json"
    template.parent.mkdir(parents=True)
    item = dict(category_idx=shirt, default_pos=[0., 0., .8441], visual={})
    template.write_text(json.dumps(dict(Garment=dict(Top_Long=[item]))))
    fitted, = fitted_layout(tmp_path, recording)["Garment"]["Top_Long"]
    assert fitted["default_pos"] == pytest.approx([*xy, .8441])
    assert np.linalg.norm(fitted["default_ori"]) == pytest.approx(1.)
    assert fitted["visual"]["visual_usd_path"].endswith(f"/{material}_1K_JPG.usd")
    assert json.loads(template.read_bytes())["Garment"]["Top_Long"] == [item]
