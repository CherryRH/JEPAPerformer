"""Physics, knuckle-connectivity, and Hanon repertoire tests for the 88-key piano."""

from __future__ import annotations

import mujoco
import numpy as np

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hanon import build_hanon_repertoire


def test_88key_rest_pose_and_dimensions() -> None:
    env = Piano88KeyEnv(control_hz=50.0)
    obs = env.reset()
    assert obs.shape == (77,)
    assert env.spec.act_dim == 16
    assert len(env.spec.channels) == 88

    rest = env.get_rest_action()
    for _ in range(30):
        res = env.step(rest)
        assert len(res.note_events) == 0
        assert float(np.max(res.key_depths)) < 0.05


def test_thumb_and_pinky_rotational_abduction_stays_connected_to_palm() -> None:
    """Verify thumb/pinky Z-hinge abduction splays tips laterally WITHOUT detaching knuckles from palm."""
    env = Piano88KeyEnv(control_hz=50.0)
    env.reset()

    palm_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "hand_mount")
    f0_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_0_prox")
    f4_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_4_prox")

    rest_dist_f0 = float(np.linalg.norm(env.data.xpos[f0_id] - env.data.xpos[palm_id]))
    rest_dist_f4 = float(np.linalg.norm(env.data.xpos[f4_id] - env.data.xpos[palm_id]))
    rest_tips = env.get_tip_positions().copy()

    # Command full outward abduction on both thumb (+0.40 rad) and pinky (-0.40 rad)
    act = env.get_rest_action()
    act[4] = 0.40
    act[5] = -0.40
    for _ in range(25):
        env.step(act)

    splayed_dist_f0 = float(np.linalg.norm(env.data.xpos[f0_id] - env.data.xpos[palm_id]))
    splayed_dist_f4 = float(np.linalg.norm(env.data.xpos[f4_id] - env.data.xpos[palm_id]))
    splayed_tips = env.get_tip_positions()

    # Knuckle origins must stay locked to palm (< 0.1 mm drift!)
    assert abs(splayed_dist_f0 - rest_dist_f0) < 1e-4, "Thumb knuckle detached from palm!"
    assert abs(splayed_dist_f4 - rest_dist_f4) < 1e-4, "Pinky knuckle detached from palm!"

    # Fingertips must genuinely splay outward (> 15 mm lateral spread each!)
    assert (rest_tips[0, 0] - splayed_tips[0, 0]) > 0.015, "Thumb failed to splay left"
    assert (splayed_tips[4, 0] - rest_tips[4, 0]) > 0.015, "Pinky failed to splay right"


def test_hanon_repertoire_structure() -> None:
    rep = build_hanon_repertoire(n_bars_asc=4)
    assert len(rep) == 20
    assert rep["hanon_01"].split == "train"
    assert rep["hanon_15"].split == "train"
    assert rep["hanon_16"].split == "zero-shot"
    assert rep["hanon_20"].split == "zero-shot"
    assert [n.name for n in rep["hanon_01"].notes[:8]] == ["C4", "E4", "F4", "G4", "A4", "G4", "F4", "E4"]
