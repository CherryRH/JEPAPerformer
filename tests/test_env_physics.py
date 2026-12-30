"""Physics, reachability, translation-equivariance, and strike-velocity tests for Piano88Bio22Env."""

from __future__ import annotations

import mujoco
import numpy as np

from src.env import Piano88Bio22Env, get_rest_normalized_action


def test_rest_normalized_action_matches_physical_hover() -> None:
    env = Piano88Bio22Env()
    env.reset()
    raw_rest = get_rest_normalized_action(env.cfg)
    assert raw_rest.shape == (22,)
    assert np.all((raw_rest >= -1.0) & (raw_rest <= 1.0))

    wx = float(env.get_wrist_qpos()[0])
    decoded = env.decode_normalized_action(raw_rest, cur_wrist_x=wx)
    phys_rest = env.get_rest_action()
    assert np.allclose(decoded[5:], phys_rest[5:], atol=1e-5)

    for _ in range(30):
        res = env.step_normalized(raw_rest)
        assert len(res.note_events) == 0
        assert float(np.max(res.key_depths)) < 0.05


def test_rest_pose_dimensions_and_zero_false_contacts() -> None:
    env = Piano88Bio22Env()
    obs = env.reset()
    assert obs.shape == (166,)
    assert env.act_dim == 22
    assert len(env.keys) == 88

    rest = env.get_rest_action()
    for _ in range(30):
        res = env.step(rest)
        assert len(res.note_events) == 0
        assert float(np.max(res.key_depths)) < 0.05


def test_translation_equivariant_observation_across_octaves() -> None:
    env = Piano88Bio22Env()
    obs_c3 = env.reset(initial_wrist_x=env.midi_to_key[48].x)
    obs_c5 = env.reset(initial_wrist_x=env.midi_to_key[72].x)
    assert np.allclose(obs_c3, obs_c5, atol=1e-4)


def test_snapshot_and_restore_determinism() -> None:
    env = Piano88Bio22Env()
    env.reset(seed=7)
    snap = env.snapshot()
    raw = np.zeros(env.act_dim, dtype=np.float32)
    raw[11] = 0.8  # flex index finger

    res1 = env.step_normalized(raw)
    env.restore(snap)
    res2 = env.step_normalized(raw)
    assert np.allclose(res1.obs, res2.obs, atol=1e-6)
    assert np.allclose(res1.key_depths, res2.key_depths, atol=1e-6)


def test_all_five_fingers_abduction_stays_connected_to_palm() -> None:
    env = Piano88Bio22Env()
    env.reset()

    palm_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "hand_mount")
    f0_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_0_meta")
    f2_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_2_prox")
    f4_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_4_prox")

    rest_d0 = float(np.linalg.norm(env.data.xpos[f0_id] - env.data.xpos[palm_id]))
    rest_d2 = float(np.linalg.norm(env.data.xpos[f2_id] - env.data.xpos[palm_id]))
    rest_d4 = float(np.linalg.norm(env.data.xpos[f4_id] - env.data.xpos[palm_id]))
    rest_tips = env.get_tip_positions().copy()

    act = env.get_rest_action()
    act[5] = 0.42
    act[13] = 0.25
    act[19] = -0.40
    for _ in range(25):
        env.step(act)

    assert abs(float(np.linalg.norm(env.data.xpos[f0_id] - env.data.xpos[palm_id])) - rest_d0) < 1e-4
    assert abs(float(np.linalg.norm(env.data.xpos[f2_id] - env.data.xpos[palm_id])) - rest_d2) < 1e-4
    assert abs(float(np.linalg.norm(env.data.xpos[f4_id] - env.data.xpos[palm_id])) - rest_d4) < 1e-4

    splayed = env.get_tip_positions()
    assert (rest_tips[0, 0] - splayed[0, 0]) > 0.015
    assert (rest_tips[2, 0] - splayed[2, 0]) > 0.010
    assert (splayed[4, 0] - rest_tips[4, 0]) > 0.015


def _align_finger_hover(env: Piano88Bio22Env, midi: int, fi: int, wy_norm: float, wz_norm: float) -> tuple[np.ndarray, float]:
    kdef = env.midi_to_key[midi]
    env.reset(initial_wrist_x=kdef.x)
    hover_raw = np.zeros(env.act_dim, dtype=np.float32)
    hover_raw[1] = wy_norm
    hover_raw[2] = wz_norm
    if fi == 0:
        hover_raw[6] = -0.35
        hover_raw[8] = -0.65
    else:
        base = 10 + 3 * (fi - 1)
        hover_raw[base + 1] = -0.70

    ctrl_h = env.decode_normalized_action(hover_raw, cur_wrist_x=kdef.x)
    env.data.qpos[env._wrist_qpos_adr[0]] = kdef.x
    env.data.qpos[env._wrist_qpos_adr[1]] = ctrl_h[1]
    env.data.qpos[env._wrist_qpos_adr[2]] = ctrl_h[2]
    for idx, adr in enumerate(env._finger_qpos_adr):
        env.data.qpos[adr] = ctrl_h[5 + idx]
    mujoco.mj_forward(env.model, env.data)

    lo_c, hi_c = env.cfg.hand.wrist_reset_clip
    target_wx = float(np.clip(kdef.x + (kdef.x - float(env.get_tip_positions()[fi, 0])), lo_c, hi_c))
    ctrl_h[0] = target_wx
    env.reset(initial_wrist_x=target_wx)
    env.data.qpos[env._wrist_qpos_adr[1]] = ctrl_h[1]
    env.data.qpos[env._wrist_qpos_adr[2]] = ctrl_h[2]
    for idx, adr in enumerate(env._finger_qpos_adr):
        env.data.qpos[adr] = ctrl_h[5 + idx]
    env.data.ctrl[:] = ctrl_h
    mujoco.mj_forward(env.model, env.data)
    for _ in range(10):
        env.step(ctrl_h)
    return hover_raw, target_wx


def test_all_five_fingers_reach_and_release_white_and_black_keys() -> None:
    """Physics regression: all 5 bio22 fingers must trigger & cleanly release both white & black keys."""
    from dataclasses import replace
    from src.env import load_env_config

    base_cfg = load_env_config()
    cfg_with_black = replace(base_cfg, keyboard=replace(base_cfg.keyboard, enable_black_keys=True))
    env = Piano88Bio22Env(cfg=cfg_with_black)
    test_keys = [(64, -0.48, 0.0), (66, 0.95, 0.50)]  # E4 white, F#4 black

    for midi, wy_norm, wz_norm in test_keys:
        k_idx = env.midi_to_key[midi].index
        for fi in range(5):
            hover_raw, target_wx = _align_finger_hover(env, midi, fi, wy_norm, wz_norm)

            strike_raw = hover_raw.copy()
            if fi == 0:
                strike_raw[6] = 1.0
                strike_raw[8] = 1.0
                strike_raw[9] = 0.25
            else:
                base = 10 + 3 * (fi - 1)
                strike_raw[base + 1] = 1.0
                strike_raw[base + 2] = 0.15

            ctrl_strike = env.decode_normalized_action(strike_raw, cur_wrist_x=target_wx)
            ctrl_rel = env.decode_normalized_action(hover_raw, cur_wrist_x=target_wx)

            got_on = False
            peak_depth = 0.0
            for _ in range(15):  # 300 ms
                res = env.step(ctrl_strike)
                peak_depth = max(peak_depth, float(res.key_depths[k_idx]))
                for ev in res.note_events:
                    if ev.type == "note_on" and ev.midi == midi:
                        got_on = True
                        assert ev.raw_peak_vel > 0.0
                        assert env.cfg.events.norm_vel_min <= ev.velocity <= env.cfg.events.norm_vel_max

            assert got_on, f"midi={midi} f{fi} failed to trigger note_on"
            assert peak_depth >= 0.90, f"midi={midi} f{fi} shallow peak_depth={peak_depth:.3f}"

            got_off = False
            for _ in range(15):
                res = env.step(ctrl_rel)
                if any(ev.type == "note_off" and ev.midi == midi for ev in res.note_events):
                    got_off = True
                    break
            assert got_off, f"midi={midi} f{fi} failed to release cleanly"


def test_strike_velocity_distinguishes_soft_vs_hard_keystroke() -> None:
    """Verify physical strike velocity sensing responds monotonically to gentle vs. fast finger strike."""
    env = Piano88Bio22Env()
    midi = 64  # E4
    fi = 2     # middle finger

    def _run_strike(ramp_steps: int) -> tuple[float, float]:
        hover_raw, target_wx = _align_finger_hover(env, midi, fi, wy_norm=-0.48, wz_norm=0.0)
        strike_raw = hover_raw.copy()
        base = 10 + 3 * (fi - 1)
        strike_raw[base + 1] = 1.0
        strike_raw[base + 2] = 0.15

        ctrl_h = env.decode_normalized_action(hover_raw, cur_wrist_x=target_wx)
        ctrl_s = env.decode_normalized_action(strike_raw, cur_wrist_x=target_wx)

        for step in range(ramp_steps + 15):
            alpha = min(1.0, (step + 1) / float(ramp_steps))
            ctrl = (1.0 - alpha) * ctrl_h + alpha * ctrl_s
            res = env.step(ctrl)
            for ev in res.note_events:
                if ev.type == "note_on" and ev.midi == midi:
                    return ev.raw_peak_vel, ev.velocity
        raise AssertionError(f"Failed to trigger note_on with ramp_steps={ramp_steps}")

    soft_raw, soft_norm = _run_strike(ramp_steps=12)
    hard_raw, hard_norm = _run_strike(ramp_steps=1)
    assert hard_raw > soft_raw * 1.5, f"Expected hard ({hard_raw:.2f}) >> soft ({soft_raw:.2f})"
    assert hard_norm > soft_norm + 0.15, f"Expected hard_norm ({hard_norm:.2f}) > soft_norm ({soft_norm:.2f})"


def test_white_keys_only_mode_hides_black_keys_from_scene() -> None:
    from dataclasses import replace
    from src.env import load_env_config

    env_full = Piano88Bio22Env()
    assert env_full.cfg.keyboard.enable_black_keys
    full_keys = [b for b in env_full.get_scene_descriptor()["bodies"] if b["key_index"] is not None]
    assert len(full_keys) == 88

    base_cfg = load_env_config()
    cfg_white = replace(base_cfg, keyboard=replace(base_cfg.keyboard, enable_black_keys=False))
    env_white = Piano88Bio22Env(cfg=cfg_white)
    white_keys = [b for b in env_white.get_scene_descriptor()["bodies"] if b["key_index"] is not None]
    assert len(white_keys) == 52
    assert all(not env_white.key_is_black[b["key_index"]] for b in white_keys)
