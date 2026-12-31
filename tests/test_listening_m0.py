"""Unit and physics regression tests for Listening-First M0 contracts, inter-finger contact, and reward."""

from __future__ import annotations

import numpy as np

from src.contracts import (
    HEARD_FEATURE_DIM,
    KeyStrokeCommand,
    NoteEvent,
    SoundEventRecord,
    StepResult,
    encode_heard_sound,
)
from src.env import Piano88Bio22Env, get_rest_normalized_action, load_env_config
from src.listening import (
    compute_listening_reward,
    compute_reach_potential,
    load_listening_reward_config,
)


def test_heard_sound_symmetry_equivariance_and_echo_decay() -> None:
    env = Piano88Bio22Env()
    cfg = env.cfg.heard_sound

    c4_idx = env.midi_to_key[60].index
    e4_idx = env.midi_to_key[64].index
    c5_idx = env.midi_to_key[72].index
    e5_idx = env.midi_to_key[76].index

    recs_4 = [
        SoundEventRecord(key_index=c4_idx, midi=60, onset_sec=0.20, velocity=0.75, release_sec=0.40),
        SoundEventRecord(key_index=e4_idx, midi=64, onset_sec=0.35, velocity=0.55, release_sec=None),
    ]
    recs_5 = [
        SoundEventRecord(key_index=c5_idx, midi=72, onset_sec=0.20, velocity=0.75, release_sec=0.40),
        SoundEventRecord(key_index=e5_idx, midi=76, onset_sec=0.35, velocity=0.55, release_sec=None),
    ]

    t_now = 0.50  # c4/c5 released 0.10s ago -> echo = 1 - 0.10/0.25 = 0.60; e4/e5 still ringing = 1.0
    h4 = encode_heard_sound(recs_4, t_now, float(env.key_x[c4_idx]), env.key_x, env.key_is_black, cfg)
    h5 = encode_heard_sound(recs_5, t_now, float(env.key_x[c5_idx]), env.key_x, env.key_is_black, cfg)

    assert h4.shape == (cfg.max_events, HEARD_FEATURE_DIM)
    assert np.allclose(h4, h5, atol=1e-5)
    # Ringing note (E) must sort before decaying echo (C)
    assert abs(float(h4[0, 5]) - 1.0) < 1e-5 and abs(float(h4[0, 3]) - 0.55) < 1e-5
    assert abs(float(h4[1, 5]) - 0.60) < 1e-5 and abs(float(h4[1, 3]) - 0.75) < 1e-5
    assert float(h4[2, 6]) == 0.0

    # After echo_decay_sec elapses, released note disappears while ringing note stays
    h4_late = encode_heard_sound(recs_4, 0.70, float(env.key_x[c4_idx]), env.key_x, env.key_is_black, cfg)
    assert float(h4_late[0, 6]) == 1.0 and abs(float(h4_late[0, 5]) - 1.0) < 1e-5
    assert float(h4_late[1, 6]) == 0.0


def test_env_tracks_heard_sound_records_and_snapshot_restore() -> None:
    env = Piano88Bio22Env()
    env.reset(initial_wrist_x=env.midi_to_key[64].x)
    assert np.all(env.encode_heard_sound() == 0.0)

    # Press middle finger down firmly to trigger a real physical note_on
    press = get_rest_normalized_action(env.cfg)
    press[14] = 0.95  # middle finger MCP flexion
    triggered = False
    for _ in range(30):
        res = env.step_normalized(press)
        if any(ev.type == "note_on" for ev in res.note_events):
            triggered = True
            break
    assert triggered

    snap = env.snapshot()
    heard_now = env.encode_heard_sound()
    assert float(heard_now[0, 6]) == 1.0
    assert float(heard_now[0, 5]) == 1.0
    assert float(heard_now[0, 3]) > 0.0

    # Release and let echo decay, then restore snapshot and confirm sound record restored identically
    rest = get_rest_normalized_action(env.cfg)
    for _ in range(40):
        env.step_normalized(rest)
    assert float(env.encode_heard_sound()[0, 6]) == 0.0

    env.restore(snap)
    assert np.allclose(env.encode_heard_sound(), heard_now, atol=1e-6)


def test_inter_finger_collision_prevents_crossing_and_preserves_chords() -> None:
    cfg = load_env_config("configs/env/piano88_bio22_listening.yaml")
    assert cfg.hand.enable_inter_finger_collision is True
    env = Piano88Bio22Env(cfg=cfg)
    env.reset()

    # 1. Rest pose stays completely clean with zero false contacts/forces
    rest = get_rest_normalized_action(cfg)
    for _ in range(25):
        res = env.step_normalized(rest)
        assert len(res.note_events) == 0
        assert float(np.max(res.finger_forces)) == 0.0

    # 2. Lift wrist well above black keys, then force index (f1) right (-abd) and middle (f2) left (+abd):
    #    physical contact must prevent crossing (sep_x > 0, 3D dist >= 2*r_tip) AND not pollute finger_forces
    lift = rest.copy()
    lift[2] = 1.0  # raise wrist cleanly above black key tops
    for _ in range(20):
        env.step_normalized(lift)

    pinch = lift.copy()
    pinch[10] = -1.0  # index max abduction right (+X)
    pinch[13] = 1.0   # middle max abduction left (-X)
    saw_inter_finger_contact = False
    min_dist_with_col = 9.9
    for _ in range(40):
        res = env.step_normalized(pinch)
        dist_12 = float(np.linalg.norm(res.tip_positions[2] - res.tip_positions[1]))
        min_dist_with_col = min(min_dist_with_col, dist_12)
        assert dist_12 >= 0.011, f"Fingertips penetrated despite physical contact: d={dist_12}"
        if res.info["n_contacts"] > 0:
            saw_inter_finger_contact = True
        assert float(np.max(res.finger_forces)) == 0.0, "Inter-finger contact leaked into key finger_forces"
    assert saw_inter_finger_contact, "Expected real physical inter-finger contact during max opposing abduction"
    sep_with_col = float(res.tip_positions[2, 0] - res.tip_positions[1, 0])

    # Verify ghost-finger baseline without inter-finger collision penetrates much further
    env_ghost = Piano88Bio22Env(cfg=load_env_config("configs/env/piano88_bio22.yaml"))
    env_ghost.reset()
    for _ in range(20):
        env_ghost.step_normalized(lift)
    min_dist_without_col = 9.9
    for _ in range(40):
        res_g = env_ghost.step_normalized(pinch)
        min_dist_without_col = min(min_dist_without_col, float(np.linalg.norm(res_g.tip_positions[2] - res_g.tip_positions[1])))
    sep_without_col = float(res_g.tip_positions[2, 0] - res_g.tip_positions[1, 0])
    assert sep_with_col > sep_without_col + 0.008, f"Expected collision separation gain: {sep_with_col} vs {sep_without_col}"
    assert min_dist_with_col > min_dist_without_col + 0.003, f"Expected 3D solid blocking: {min_dist_with_col} vs {min_dist_without_col}"

    # 3. Simultaneous 3-finger white chord (index + middle + ring) still presses cleanly without locking
    env.reset(initial_wrist_x=env.midi_to_key[64].x)
    chord = rest.copy()
    chord[11] = 0.90  # index flex
    chord[14] = 0.90  # middle flex
    chord[17] = 0.90  # ring flex
    onsets: set[int] = set()
    for _ in range(35):
        res = env.step_normalized(chord)
        for ev in res.note_events:
            if ev.type == "note_on":
                onsets.add(ev.key_index)
    assert len(onsets) >= 3, f"Expected >=3 simultaneous chord notes with inter-finger collision, got {len(onsets)}"


def test_listening_reward_three_principles_and_retrigger_penalty() -> None:
    env = Piano88Bio22Env()
    rw_cfg = load_listening_reward_config()
    rest_norm = get_rest_normalized_action(env.cfg)

    c4_idx = env.midi_to_key[60].index
    c4_x = float(env.key_x[c4_idx])
    cmd = KeyStrokeCommand(key_index=c4_idx, midi=60, onset_sec=0.50, duration_sec=0.40, target_velocity=0.70)
    cmds = [cmd]

    # Potential is identically 0 inside natural hand span, negative outside
    assert compute_reach_potential(c4_x + 0.03, cmds, 0.50, env.key_x, 0.60, rw_cfg) == 0.0
    phi_far = compute_reach_potential(c4_x + 0.15, cmds, 0.50, env.key_x, 0.60, rw_cfg)
    phi_near = compute_reach_potential(c4_x + 0.10, cmds, 0.50, env.key_x, 0.60, rw_cfg)
    assert phi_far < phi_near < 0.0

    def _dummy_step(t: float, wx: float, pressed_keys: list[int], events: list[NoteEvent]) -> StepResult:
        kp = np.zeros(88, dtype=np.float32)
        for k in pressed_keys:
            kp[k] = 1.0
        return StepResult(
            obs=np.zeros(env.obs_dim, dtype=np.float32),
            time=t,
            note_events=events,
            key_depths=kp.copy(),
            key_vels=np.zeros(88, dtype=np.float32),
            key_pressed=kp,
            finger_forces=np.zeros(5, dtype=np.float32),
            tip_positions=np.zeros((5, 3), dtype=np.float32),
            wrist_qpos=np.array([wx, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )

    matched: set[int] = set()
    # 1. Clean on-time strike with exact velocity at rest effort -> high positive onset + sustain, 0 bio penalty
    ev_good = NoteEvent("note_on", 60, "C4", c4_idx, 0.70, 4.0, 0.50)
    bd1 = compute_listening_reward(
        cmds, matched, _dummy_step(0.50, c4_x, [c4_idx], [ev_good]),
        c4_x, 0.48, env.key_x, 0.60, rest_norm, rest_norm, rest_norm, rw_cfg,
    )
    assert bd1.r_onset == rw_cfg.w_onset
    assert bd1.r_extra == 0.0
    assert bd1.r_sustain == rw_cfg.w_sustain_hit
    assert bd1.r_reach == 0.0
    assert bd1.r_bio == 0.0
    assert 0 in matched

    # 2. Duplicate retrigger on same key 40ms later -> 0 onset reward and -w_extra_onset penalty
    ev_retrig = NoteEvent("note_on", 60, "C4", c4_idx, 0.65, 3.8, 0.54)
    bd2 = compute_listening_reward(
        cmds, matched, _dummy_step(0.54, c4_x, [c4_idx], [ev_retrig]),
        c4_x, 0.52, env.key_x, 0.60, rest_norm, rest_norm, rest_norm, rw_cfg,
    )
    assert bd2.r_onset == 0.0
    assert bd2.r_extra == -rw_cfg.w_extra_onset

    # 3. Moving wrist closer from outside hand span produces strictly positive potential shaping
    bd3 = compute_listening_reward(
        cmds, set(), _dummy_step(0.42, c4_x + 0.10, [], []),
        c4_x + 0.15, 0.40, env.key_x, 0.60, rest_norm, rest_norm, rest_norm, rw_cfg,
    )
    assert bd3.r_reach > 0.0


def test_rest_normalized_action_decodes_exactly_to_physical_rest_pose() -> None:
    from src.env import decode_normalized_action, get_rest_action, get_rest_normalized_action, load_env_config

    cfg = load_env_config("configs/env/piano88_bio22_listening.yaml")
    rest_phys = get_rest_action(cfg, default_wrist_x=0.0)
    rest_norm = get_rest_normalized_action(cfg)
    decoded = decode_normalized_action(rest_norm, cur_wrist_x=0.0, rest_action=rest_phys, cfg=cfg)
    assert np.allclose(decoded, rest_phys, atol=1e-5), f"Mismatch: {decoded[:5]} vs {rest_phys[:5]}"
