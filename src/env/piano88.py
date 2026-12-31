"""MuJoCo 88-key concert piano + 22-DoF bio22 dexterous hand environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from src.contracts.types import (
    KeyStrokeCommand,
    NoteEvent,
    ObsLayout,
    SoundEventRecord,
    StepResult,
    encode_goal_horizon,
    encode_heard_sound,
)
from src.env.config import DEFAULT_ENV_CONFIG_PATH, EnvConfig, load_env_config
from src.env.scene import (
    FINGER_JOINT_NAMES,
    TIP_GEOM_NAMES,
    TIP_SITE_NAMES,
    WRIST_JOINT_NAMES,
    KeyDef,
    build_88_keys,
    build_piano88_mjcf,
    decode_normalized_action,
    get_rest_action,
)


class Piano88Bio22Env:
    """Config-driven 88-key piano simulation with physical strike-velocity sensing and bio22 hand."""

    def __init__(self, cfg: EnvConfig | None = None, config_path: str | Path = DEFAULT_ENV_CONFIG_PATH) -> None:
        self.cfg = cfg if cfg is not None else load_env_config(config_path)
        self.keys: list[KeyDef] = build_88_keys(self.cfg.keyboard)
        self.midi_to_key: dict[int, KeyDef] = {k.midi: k for k in self.keys}
        self.key_x = np.array([k.x for k in self.keys], dtype=np.float32)
        self.key_is_black = np.array([k.is_black for k in self.keys], dtype=bool)

        self._xml = build_piano88_mjcf(self.cfg, self.keys)
        self.model = mujoco.MjModel.from_xml_string(self._xml)
        self.data = mujoco.MjData(self.model)

        self.physics_dt = float(self.model.opt.timestep)
        self.n_substeps = max(1, int(round((1.0 / self.cfg.simulation.control_hz) / self.physics_dt)))
        self.control_dt = self.n_substeps * self.physics_dt
        self.control_hz = 1.0 / self.control_dt

        self._key_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_key_{k.index}") for k in self.keys]
        self._key_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._key_jids]
        self._key_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in self._key_jids]
        self._key_max_angles = np.array(
            [
                self.cfg.keyboard.black_key.max_angle_rad if k.is_black else self.cfg.keyboard.white_key.max_angle_rad
                for k in self.keys
            ],
            dtype=np.float32,
        )

        self._wrist_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in WRIST_JOINT_NAMES]
        self._wrist_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._wrist_jids]
        self._wrist_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in self._wrist_jids]

        self._finger_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in FINGER_JOINT_NAMES]
        self._finger_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._finger_jids]
        self._finger_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in self._finger_jids]

        self._tip_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in TIP_GEOM_NAMES]
        self._tip_site_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, n) for n in TIP_SITE_NAMES]
        self._tip_geom_to_finger = {gid: idx for idx, gid in enumerate(self._tip_geom_ids)}
        self._key_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g_key_{k.index}") for k in self.keys
        }

        self.act_dim = int(self.model.nu)
        self.action_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self.action_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self.obs_layout = ObsLayout.for_bio22(
            local_key_window=self.cfg.keyboard.local_key_window,
            act_dim=self.act_dim,
        )
        self.obs_dim = self.obs_layout.obs_dim

        self._default_wrist_x = float(self.midi_to_key[self.cfg.keyboard.default_wrist_midi].x)
        self._rest_action = get_rest_action(self.cfg, self._default_wrist_x)

        self._key_pressed = np.zeros(self.cfg.keyboard.n_keys, dtype=bool)
        self._key_peak_vel = np.zeros(self.cfg.keyboard.n_keys, dtype=np.float32)
        self._last_finger_forces = np.zeros(5, dtype=np.float32)
        self._last_ctrl = self._rest_action.copy()
        self._prev_tip_z = np.zeros(5, dtype=np.float32)
        self._last_tip_z_vel = np.zeros(5, dtype=np.float32)
        self._sound_records: list[SoundEventRecord] = []

        self._scene_descriptor = self._extract_scene_descriptor()
        self.reset()

    def get_rest_action(self) -> np.ndarray:
        return self._rest_action.copy()

    def decode_normalized_action(self, raw_act: np.ndarray, cur_wrist_x: float | None = None) -> np.ndarray:
        wx = float(self.get_wrist_qpos()[0]) if cur_wrist_x is None else float(cur_wrist_x)
        return decode_normalized_action(raw_act, wx, self._rest_action, self.cfg)

    def get_tip_positions(self) -> np.ndarray:
        return np.array([self.data.site_xpos[sid] for sid in self._tip_site_ids], dtype=np.float32)

    def get_wrist_qpos(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self._wrist_qpos_adr], dtype=np.float32)

    def get_wrist_qvel(self) -> np.ndarray:
        return np.array([self.data.qvel[a] for a in self._wrist_qvel_adr], dtype=np.float32)

    def get_key_depths(self) -> np.ndarray:
        angles = np.array([self.data.qpos[a] for a in self._key_qpos_adr], dtype=np.float32)
        return np.clip(angles / self._key_max_angles, 0.0, 1.0)

    def get_key_vels(self) -> np.ndarray:
        return np.array([self.data.qvel[a] for a in self._key_qvel_adr], dtype=np.float32)

    def encode_goal_horizon(
        self,
        commands: list[KeyStrokeCommand],
        current_time: float | None = None,
        wrist_x: float | None = None,
    ) -> np.ndarray:
        t = float(self.data.time) if current_time is None else float(current_time)
        wx = float(self.get_wrist_qpos()[0]) if wrist_x is None else float(wrist_x)
        return encode_goal_horizon(commands, t, wx, self.key_x, self.key_is_black, self.cfg.goal_horizon)

    def get_sound_records(self) -> list[SoundEventRecord]:
        return list(self._sound_records)

    def encode_heard_sound(
        self,
        current_time: float | None = None,
        wrist_x: float | None = None,
    ) -> np.ndarray:
        t = float(self.data.time) if current_time is None else float(current_time)
        wx = float(self.get_wrist_qpos()[0]) if wrist_x is None else float(wrist_x)
        return encode_heard_sound(self._sound_records, t, wx, self.key_x, self.key_is_black, self.cfg.heard_sound)

    def reset(self, seed: int | None = None, initial_wrist_x: float | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self._key_pressed[:] = False
        self._key_peak_vel[:] = 0.0
        self._last_finger_forces[:] = 0.0
        self._sound_records.clear()

        lo_clip, hi_clip = self.cfg.hand.wrist_reset_clip
        wx = self._default_wrist_x if initial_wrist_x is None else float(np.clip(initial_wrist_x, lo_clip, hi_clip))

        self.data.qpos[self._wrist_qpos_adr[0]] = wx
        for idx in range(1, 5):
            self.data.qpos[self._wrist_qpos_adr[idx]] = float(self._rest_action[idx])
        for idx, adr in enumerate(self._finger_qpos_adr):
            self.data.qpos[adr] = float(self._rest_action[5 + idx])

        if seed is not None:
            rng = np.random.default_rng(seed)
            if initial_wrist_x is None:
                jitter = self.cfg.hand.reset_wrist_jitter_m
                wx = float(np.clip(wx + rng.uniform(-jitter, jitter), lo_clip, hi_clip))
                self.data.qpos[self._wrist_qpos_adr[0]] = wx
            noise = self.cfg.hand.reset_finger_noise_rad
            for adr in self._finger_qpos_adr:
                self.data.qpos[adr] += float(rng.normal(0.0, noise))

        self.data.ctrl[:] = self._rest_action
        self.data.ctrl[0] = wx
        self._last_ctrl = self.data.ctrl.astype(np.float32).copy()
        mujoco.mj_forward(self.model, self.data)
        self._prev_tip_z = self.get_tip_positions()[:, 2].astype(np.float32).copy()
        self._last_tip_z_vel[:] = 0.0
        return self._get_obs()

    def step(self, action: np.ndarray) -> StepResult:
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (self.act_dim,):
            raise ValueError(f"Expected action shape ({self.act_dim},), got {act.shape}")
        act = np.clip(act, self.action_low, self.action_high)
        self.data.ctrl[:] = act
        self._last_ctrl = act.copy()

        note_events: list[NoteEvent] = []
        peak_forces = np.zeros(5, dtype=np.float32)

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            self._detect_substep_events(note_events)
            self._accumulate_contact_forces(peak_forces)

        self._update_sound_records(note_events, float(self.data.time))
        self._last_finger_forces = peak_forces
        tip_pos = self.get_tip_positions()
        cur_tip_z = tip_pos[:, 2].astype(np.float32)
        lo_vz, hi_vz = self.cfg.obs_norm.tip_z_vel_clip
        self._last_tip_z_vel = np.clip((cur_tip_z - self._prev_tip_z) / self.control_dt, lo_vz, hi_vz)
        self._prev_tip_z = cur_tip_z.copy()

        return StepResult(
            obs=self._get_obs(),
            time=float(self.data.time),
            note_events=note_events,
            key_depths=self.get_key_depths(),
            key_vels=self.get_key_vels(),
            key_pressed=self._key_pressed.astype(np.float32),
            finger_forces=peak_forces.copy(),
            tip_positions=tip_pos,
            wrist_qpos=self.get_wrist_qpos(),
            info={"n_contacts": int(self.data.ncon)},
        )

    def step_normalized(self, raw_act: np.ndarray) -> StepResult:
        ctrl = self.decode_normalized_action(raw_act)
        return self.step(ctrl)

    def snapshot(self) -> dict[str, Any]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "time": float(self.data.time),
            "key_pressed": self._key_pressed.copy(),
            "key_peak_vel": self._key_peak_vel.copy(),
            "last_finger_forces": self._last_finger_forces.copy(),
            "last_ctrl": self._last_ctrl.copy(),
            "prev_tip_z": self._prev_tip_z.copy(),
            "last_tip_z_vel": self._last_tip_z_vel.copy(),
            "sound_records": list(self._sound_records),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.data.qpos[:] = snap["qpos"]
        self.data.qvel[:] = snap["qvel"]
        self.data.ctrl[:] = snap["ctrl"]
        self.data.time = float(snap["time"])
        self._key_pressed[:] = snap["key_pressed"]
        self._key_peak_vel[:] = snap["key_peak_vel"]
        self._last_finger_forces[:] = snap["last_finger_forces"]
        self._last_ctrl[:] = snap["last_ctrl"]
        self._prev_tip_z[:] = snap["prev_tip_z"]
        self._last_tip_z_vel[:] = snap["last_tip_z_vel"]
        self._sound_records = list(snap.get("sound_records", ()))
        mujoco.mj_forward(self.model, self.data)

    def _calibrate_strike_velocity(self, raw_speed: float) -> float:
        ev = self.cfg.events
        span = max(ev.strike_vel_max_rad_s - ev.strike_vel_min_rad_s, 1e-6)
        frac = (raw_speed - ev.strike_vel_min_rad_s) / span
        norm = ev.norm_vel_min + (ev.norm_vel_max - ev.norm_vel_min) * frac
        return float(np.clip(norm, ev.norm_vel_min, ev.norm_vel_max))

    def _detect_substep_events(self, events_out: list[NoteEvent]) -> None:
        ev_cfg = self.cfg.events
        depths = self.get_key_depths()
        vels = self.get_key_vels()
        t = float(self.data.time)

        for i in range(self.cfg.keyboard.n_keys):
            depth = float(depths[i])
            if not self._key_pressed[i]:
                if depth <= ev_cfg.vel_reset_depth:
                    self._key_peak_vel[i] = 0.0
                    continue
                vel = float(vels[i])
                if depth > ev_cfg.vel_track_depth and vel > self._key_peak_vel[i]:
                    self._key_peak_vel[i] = vel
                if depth >= ev_cfg.note_on_depth:
                    self._key_pressed[i] = True
                    k = self.keys[i]
                    strike_speed = max(vel, float(self._key_peak_vel[i]))
                    norm_vel = self._calibrate_strike_velocity(strike_speed)
                    events_out.append(
                        NoteEvent(
                            type="note_on",
                            midi=k.midi,
                            name=k.name,
                            key_index=i,
                            velocity=norm_vel,
                            raw_peak_vel=strike_speed,
                            time=t,
                        )
                    )
                    self._key_peak_vel[i] = 0.0
            else:
                if depth <= ev_cfg.note_off_depth:
                    self._key_pressed[i] = False
                    k = self.keys[i]
                    events_out.append(
                        NoteEvent(
                            type="note_off",
                            midi=k.midi,
                            name=k.name,
                            key_index=i,
                            velocity=0.0,
                            raw_peak_vel=0.0,
                            time=t,
                        )
                    )

    def _update_sound_records(self, note_events: list[NoteEvent], now_sec: float) -> None:
        for ev in note_events:
            if ev.type == "note_on":
                # Close any lingering open record for the same key before appending the new strike
                for idx in range(len(self._sound_records) - 1, -1, -1):
                    rec = self._sound_records[idx]
                    if rec.key_index == ev.key_index and rec.release_sec is None:
                        self._sound_records[idx] = SoundEventRecord(
                            key_index=rec.key_index,
                            midi=rec.midi,
                            onset_sec=rec.onset_sec,
                            velocity=rec.velocity,
                            release_sec=ev.time,
                        )
                        break
                self._sound_records.append(
                    SoundEventRecord(
                        key_index=ev.key_index,
                        midi=ev.midi,
                        onset_sec=ev.time,
                        velocity=ev.velocity,
                        release_sec=None,
                    )
                )
            elif ev.type == "note_off":
                for idx in range(len(self._sound_records) - 1, -1, -1):
                    rec = self._sound_records[idx]
                    if rec.key_index == ev.key_index and rec.release_sec is None:
                        self._sound_records[idx] = SoundEventRecord(
                            key_index=rec.key_index,
                            midi=rec.midi,
                            onset_sec=rec.onset_sec,
                            velocity=rec.velocity,
                            release_sec=ev.time,
                        )
                        break

        echo_sec = self.cfg.heard_sound.echo_decay_sec
        self._sound_records = [
            rec
            for rec in self._sound_records
            if rec.release_sec is None or (now_sec - rec.release_sec) < echo_sec
        ]

    def _accumulate_contact_forces(self, peak_forces: np.ndarray) -> None:
        wrench = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            f1 = self._tip_geom_to_finger.get(g1)
            f2 = self._tip_geom_to_finger.get(g2)
            if f1 is not None and g2 in self._key_geom_ids:
                f_idx = f1
            elif f2 is not None and g1 in self._key_geom_ids:
                f_idx = f2
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, wrench)
            nf = float(abs(wrench[0]))
            if nf > peak_forces[f_idx]:
                peak_forces[f_idx] = nf

    def _get_obs(self) -> np.ndarray:
        on = self.cfg.obs_norm
        kb = self.cfg.keyboard
        wrist_q = self.get_wrist_qpos()
        wrist_v = self.get_wrist_qvel()
        finger_q = np.array([self.data.qpos[a] for a in self._finger_qpos_adr], dtype=np.float32)
        finger_v = np.array([self.data.qvel[a] for a in self._finger_qvel_adr], dtype=np.float32)

        tips = self.get_tip_positions()
        tip_heights = tips[:, 2] - on.tip_height_offset_m
        tip_x_rel = tips[:, 0] - wrist_q[0]
        tip_y_rel = tips[:, 1] - (self.cfg.hand.wrist_origin[1] + wrist_q[1])
        forces_norm = np.clip(self._last_finger_forces / on.force_scale_n, 0.0, 1.0)

        center_idx = int(np.argmin(np.abs(self.key_x - wrist_q[0])))
        wrist_q_equiv = wrist_q.copy()
        wrist_q_equiv[0] = float((wrist_q[0] - self.key_x[center_idx]) / kb.white_pitch_m)

        win = kb.local_key_window
        half = win // 2
        all_depths = self.get_key_depths()
        all_vels = self.get_key_vels()
        local_depths = np.zeros(win, dtype=np.float32)
        local_pressed = np.zeros(win, dtype=np.float32)
        local_vels = np.zeros(win, dtype=np.float32)
        local_key_x_rel = np.zeros(win, dtype=np.float32)
        local_key_is_black = np.zeros(win, dtype=np.float32)
        kv_lo, kv_hi = on.key_vel_clip
        x_scale = self.cfg.goal_horizon.key_rel_x_scale_m
        for j in range(win):
            ki = center_idx - half + j
            if 0 <= ki < kb.n_keys:
                local_depths[j] = all_depths[ki]
                local_pressed[j] = 1.0 if self._key_pressed[ki] else 0.0
                local_vels[j] = float(np.clip(all_vels[ki] / on.key_vel_scale_rad_s, kv_lo, kv_hi))
                local_key_x_rel[j] = float((self.key_x[ki] - wrist_q[0]) / x_scale)
                local_key_is_black[j] = 1.0 if self.key_is_black[ki] else 0.0

        span = np.maximum(self.action_high - self.action_low, 1e-4)
        prev_act_norm = np.clip(2.0 * (self._last_ctrl - self.action_low) / span - 1.0, -1.0, 1.0).astype(np.float32)
        prev_act_norm[0] = float(
            np.clip((self._last_ctrl[0] - wrist_q[0]) / self.cfg.action_decode.wrist_dx_scale, -1.0, 1.0)
        )

        return np.concatenate(
            [
                wrist_q_equiv, wrist_v, finger_q, finger_v,
                tip_heights, tip_x_rel, tip_y_rel, forces_norm,
                local_depths, local_pressed,
                prev_act_norm, local_vels, self._last_tip_z_vel,
                local_key_x_rel, local_key_is_black,
            ]
        ).astype(np.float32)

    def _extract_scene_descriptor(self) -> dict[str, Any]:
        geom_type_names = {
            int(mujoco.mjtGeom.mjGEOM_BOX): "box",
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        }
        bodies: list[dict[str, Any]] = []
        for bid in range(1, self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            geom_start = int(self.model.body_geomadr[bid])
            geom_num = int(self.model.body_geomnum[bid])
            geoms: list[dict[str, Any]] = []
            for gid in range(geom_start, geom_start + geom_num):
                gtype = geom_type_names.get(int(self.model.geom_type[gid]))
                if gtype is None:
                    continue
                gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                geoms.append(
                    {
                        "id": gid,
                        "name": gname,
                        "type": gtype,
                        "pos": [round(float(x), 5) for x in self.model.geom_pos[gid]],
                        "quat": [round(float(x), 5) for x in self.model.geom_quat[gid]],
                        "size": [round(float(x), 5) for x in self.model.geom_size[gid]],
                        "rgba": [round(float(x), 4) for x in self.model.geom_rgba[gid]],
                    }
                )
            if geoms:
                key_idx = None
                if bname.startswith("key_"):
                    try:
                        key_idx = int(bname.split("_")[1])
                    except ValueError:
                        key_idx = None
                if key_idx is not None and (not self.cfg.keyboard.enable_black_keys) and self.key_is_black[key_idx]:
                    continue
                bodies.append({"id": bid, "name": bname, "key_index": key_idx, "geoms": geoms})

        return {
            "instrument_id": "piano_88key",
            "hand_type": self.cfg.hand.hand_type,
            "bodies": bodies,
            "camera_presets": {
                "pianist": {"pos": [0.05, -0.52, 0.34], "target": [0.05, -0.02, 0.03]},
                "hero": {"pos": [0.42, -0.46, 0.34], "target": [0.05, -0.02, 0.03]},
                "side": {"pos": [-0.52, -0.16, 0.20], "target": [0.00, -0.04, 0.03]},
                "top": {"pos": [0.0, -0.06, 0.92], "target": [0.0, -0.02, 0.02]},
            },
        }

    def get_scene_descriptor(self) -> dict[str, Any]:
        return self._scene_descriptor

    def get_frame_state(self) -> dict[str, Any]:
        transforms: dict[str, list[float]] = {}
        for body in self._scene_descriptor["bodies"]:
            bid = body["id"]
            pos = self.data.xpos[bid]
            quat = self.data.xquat[bid]
            transforms[str(bid)] = [
                round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5),
                round(float(quat[0]), 5), round(float(quat[1]), 5), round(float(quat[2]), 5), round(float(quat[3]), 5),
            ]
        key_depths = self.get_key_depths()
        return {
            "time": round(float(self.data.time), 4),
            "transforms": transforms,
            "key_depths": [round(float(d), 4) for d in key_depths],
            "active_depths": [round(float(d), 4) for d in key_depths],
            "active_pressed": [bool(p) for p in self._key_pressed],
            "finger_forces": [round(float(f), 3) for f in self._last_finger_forces],
            "finger_joints": [round(float(self.data.qpos[a]), 4) for a in self._finger_qpos_adr],
            "wrist": [round(float(x), 4) for x in self.get_wrist_qpos()],
        }
