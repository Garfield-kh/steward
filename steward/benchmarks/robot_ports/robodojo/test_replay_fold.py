"""Cohort and initial conditions for the public garment replay."""
import json

import numpy as np
import pytest

from replay_fold import CHECKS, FIELDS, STARS, fitted_layout, targets


@pytest.mark.parametrize("recording", [STARS, CHECKS])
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


def test_checkered_shirt_uses_its_own_pose_material_and_original_template_height(tmp_path):
    template = tmp_path/"Eval_Layout/RoboDojo/arx_x5/0/fold_clothes_0.json"
    template.parent.mkdir(parents=True)
    item = dict(category_idx=9, default_pos=[0., 0., .8441], visual={})
    template.write_text(json.dumps(dict(Garment=dict(Top_Long=[item]))))
    fitted, = fitted_layout(tmp_path, CHECKS)["Garment"]["Top_Long"]
    assert fitted["default_pos"] == pytest.approx([-.0120134, -.1129045, .8441])
    assert np.linalg.norm(fitted["default_ori"]) == pytest.approx(1.)
    assert fitted["visual"]["visual_usd_path"].endswith("/SolarPanel004_1K_JPG.usd")
    assert json.loads(template.read_bytes())["Garment"]["Top_Long"] == [item]
