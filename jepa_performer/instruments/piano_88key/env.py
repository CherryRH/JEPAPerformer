"""MuJoCo environment for the 88-key concert piano (A0-C8) + pluggable dexterous hand.

Supports:
  - `hand_type="bio22"` (default): 22-DoF Shadow-isomorphic dexterous right hand (94D translation-equivariant obs)
      All 5 fingers have independent lateral abduction + 5-DoF thumb opposition + 5-DoF wrist!
  - `hand_type="shadow22"`: Reserved pluggable slot for MuJoCo Menagerie Shadow Hand (identical 22-DoF / 94D interface!)
  - `hand_type="legacy16"`: Original 16-DoF hand (77D obs, kept for backward compatibility)
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from jepa_performer.core.instrument import (
    BaseInstrumentEnv,
    InstrumentSpec,
    NoteChannel,
    NoteEvent,
    StepResult,
)
from jepa_performer.instruments.piano_88key.hands import (
    ACT_DIM_22,
    FINGER_JOINT_NAMES_22,
    OBS_DIM_22,
    TIP_GEOM_NAMES_22,
    TIP_SITE_NAMES_22,
    WRIST_JOINT_NAMES_22,
    WRIST_ORIGIN_22,
    decode_policy_action_22,
    get_rest_action_22,
)
from jepa_performer.instruments.piano_88key.scene_builder import (
    BLACK_KEY_MAX_ANGLE,
    FINGER88_DEFS,
    KEY88_DEFS,
    MIDI_TO_KEY88,
    WHITE_KEY_MAX_ANGLE,
    WHITE_PITCH,
    build_piano_88_mjcf,
)

NOTE_ON_DEPTH = 0.56
NOTE_OFF_DEPTH = 0.34
LOCAL_KEY_WINDOW = 15  # 15 keys centered around current wrist_x (-7 .. +7 semitones)


class Piano88KeyEnv(BaseInstrumentEnv):
    """Full 88-key MuJoCo piano with pluggable dexterous hand (`bio22` default, `shadow22` compatible)."""

    def __init__(self, control_hz: float = 50.0, hand_type: str = "bio22") -> None:
        self.hand_type = hand_type
        self._is_22dof = hand_type in {"bio22", "shadow22"}
        self._xml = build_piano_88_mjcf(hand_type=hand_type)
        self.model = mujoco.MjModel.from_xml_string(self._xml)
        self.data = mujoco.MjData(self.model)

        self._physics_dt = float(self.model.opt.timestep)
        self._control_hz = float(control_hz)
        self._n_substeps = max(1, int(round((1.0 / self._control_hz) / self._physics_dt)))
        self._control_dt = self._n_substeps * self._physics_dt
        self._control_hz = 1.0 / self._control_dt

        self._key_joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_key_{k.index}") for k in KEY88_DEFS]
        self._key_qpos_adr = [int(self.model.jnt_qposadr[jid]) for jid in self._key_joint_ids]
        self._key_qvel_adr = [int(self.model.jnt_dofadr[jid]) for jid in self._key_joint_ids]
        self._key_max_angles = np.array(
            [BLACK_KEY_MAX_ANGLE if k.is_black else WHITE_KEY_MAX_ANGLE for k in KEY88_DEFS],
            dtype=np.float32,
        )
        self._key_x = np.array([k.x for k in KEY88_DEFS], dtype=np.float32)

        self._default_wrist_x = float(MIDI_TO_KEY88[64].x)  # E4 center of C4-G4

        if self._is_22dof:
            self._wrist_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in WRIST_JOINT_NAMES_22]
            self._wrist_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._wrist_jids]
            self._wrist_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in self._wrist_jids]

            self._finger_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in FINGER_JOINT_NAMES_22]
            self._finger_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._finger_jids]
            self._finger_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in self._finger_jids]
            self._abd_qpos_adr: list[int] = []
            self._abd_qvel_adr: list[int] = []

            self._tip_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in TIP_GEOM_NAMES_22]
            self._tip_site_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, n) for n in TIP_SITE_NAMES_22]
            self._rest_action = get_rest_action_22(self._default_wrist_x)
            obs_dim = OBS_DIM_22
        else:
            self._wrist_jids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in ("j_wrist_x", "j_wrist_y", "j_wrist_z", "j_wrist_roll")
            ]
            self._wrist_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._wrist_jids]
            self._wrist_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in self._wrist_jids]

            abd_jids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_f0_abd"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_f4_abd"),
            ]
            self._abd_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in abd_jids]
            self._abd_qvel_adr = [int(self.model.jnt_dofadr[j]) for j in abd_jids]

            self._finger_qpos_adr = []
            self._finger_qvel_adr = []
            self._tip_geom_ids = []
            self._tip_site_ids = []
            for f in FINGER88_DEFS:
                j_mcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_f{f.index}_mcp")
                j_pip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_f{f.index}_pip")
                self._finger_qpos_adr.extend([int(self.model.jnt_qposadr[j_mcp]), int(self.model.jnt_qposadr[j_pip])])
                self._finger_qvel_adr.extend([int(self.model.jnt_dofadr[j_mcp]), int(self.model.jnt_dofadr[j_pip])])
                self._tip_geom_ids.append(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g_f{f.index}_tip"))
                self._tip_site_ids.append(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"s_f{f.index}_tip"))

            self._rest_action = np.array(
                [self._default_wrist_x, 0.0, 0.0, 0.0, 0.0, 0.0]
                + [val for f in FINGER88_DEFS for val in (f.rest_mcp, f.rest_pip)],
                dtype=np.float32,
            )
            obs_dim = 77

        self._tip_geom_to_finger = {gid: idx for idx, gid in enumerate(self._tip_geom_ids)}
        self._action_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self._action_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)

        self._key_pressed = np.zeros(88, dtype=bool)
        self._key_peak_vel = np.zeros(88, dtype=np.float32)
        self._last_finger_forces = np.zeros(5, dtype=np.float32)
        self._last_ctrl = self._rest_action.copy()
        self._prev_tip_z = np.zeros(5, dtype=np.float32)
        self._last_tip_z_vel = np.zeros(5, dtype=np.float32)

        channels = [
            NoteChannel(index=k.index, midi=k.midi, name=k.name, is_active=True, is_black=k.is_black)
            for k in KEY88_DEFS
        ]

        dof_label = f"{int(self.model.nu)}-DoF ({hand_type})"
        self._spec = InstrumentSpec(
            id="piano_88key",
            name=f"88-Key Concert Piano (A0–C8 · {dof_label})",
            category="keyboard",
            description=f"全尺寸 88 键音乐会钢琴（A0–C8）+ {dof_label} 灵巧右手 · 可微潜空间想象 INTACT-Zero 具身研究平台",
            control_hz=round(self._control_hz, 2),
            physics_dt=self._physics_dt,
            obs_dim=obs_dim,
            act_dim=int(self.model.nu),
            channels=channels,
            active_channels=channels,
            action_low=self._action_low.tolist(),
            action_high=self._action_high.tolist(),
            default_bpm=92.0,
        )

        self._scene_descriptor = self._extract_scene_descriptor()
        self.reset()

    @property
    def spec(self) -> InstrumentSpec:
        return self._spec

    def get_rest_action(self) -> np.ndarray:
        return self._rest_action.copy()

    def decode_normalized_action(self, raw_act: np.ndarray, cur_wrist_x: float) -> np.ndarray:
        """Map [-1, 1]^act_dim policy output to physical joint targets for the active hand backend."""
        if self._is_22dof:
            return decode_policy_action_22(raw_act, cur_wrist_x, self._rest_action)
        from jepa_performer.jepa.train_rl_88 import decode_policy_action
        return decode_policy_action(raw_act, cur_wrist_x, self._rest_action)

    def get_tip_positions(self) -> np.ndarray:
        """Return (5, 3) world XYZ positions of the 5 fingertips."""
        return np.array([self.data.site_xpos[sid] for sid in self._tip_site_ids], dtype=np.float32)

    def get_wrist_qpos(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self._wrist_qpos_adr], dtype=np.float32)

    def get_wrist_qvel(self) -> np.ndarray:
        return np.array([self.data.qvel[a] for a in self._wrist_qvel_adr], dtype=np.float32)

    def reset(self, seed: int | None = None, initial_wrist_x: float | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self._key_pressed[:] = False
        self._key_peak_vel[:] = 0.0
        self._last_finger_forces[:] = 0.0

        wx = self._default_wrist_x if initial_wrist_x is None else float(np.clip(initial_wrist_x, -0.58, 0.58))
        if self._is_22dof:
            self.data.qpos[self._wrist_qpos_adr[0]] = wx
            for idx in range(1, 5):
                self.data.qpos[self._wrist_qpos_adr[idx]] = float(self._rest_action[idx])
            for idx, adr in enumerate(self._finger_qpos_adr):
                self.data.qpos[adr] = float(self._rest_action[5 + idx])
        else:
            self.data.qpos[self._wrist_qpos_adr[0]] = wx
            self.data.qpos[self._wrist_qpos_adr[1]] = 0.0
            self.data.qpos[self._wrist_qpos_adr[2]] = 0.0
            self.data.qpos[self._wrist_qpos_adr[3]] = 0.0
            self.data.qpos[self._abd_qpos_adr[0]] = 0.0
            self.data.qpos[self._abd_qpos_adr[1]] = 0.0
            for f in FINGER88_DEFS:
                self.data.qpos[self._finger_qpos_adr[2 * f.index]] = f.rest_mcp
                self.data.qpos[self._finger_qpos_adr[2 * f.index + 1]] = f.rest_pip

        if seed is not None:
            rng = np.random.default_rng(seed)
            if initial_wrist_x is None:
                wx = float(np.clip(wx + rng.uniform(-0.04, 0.04), -0.58, 0.58))
                self.data.qpos[self._wrist_qpos_adr[0]] = wx
            for adr in self._finger_qpos_adr:
                self.data.qpos[adr] += float(rng.normal(0.0, 0.008))

        self.data.ctrl[:] = self._rest_action
        self.data.ctrl[0] = wx
        self._last_ctrl = self.data.ctrl.astype(np.float32).copy()
        mujoco.mj_forward(self.model, self.data)
        self._prev_tip_z = self.get_tip_positions()[:, 2].astype(np.float32).copy()
        self._last_tip_z_vel[:] = 0.0
        return self._get_obs()

    def step(self, action: np.ndarray) -> StepResult:
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (self.model.nu,):
            raise ValueError(f"Expected action shape ({self.model.nu},), got {act.shape}")
        act = np.clip(act, self._action_low, self._action_high)
        self.data.ctrl[:] = act
        self._last_ctrl = act.copy()

        note_events: list[NoteEvent] = []
        peak_forces = np.zeros(5, dtype=np.float32)

        for _ in range(self._n_substeps):
            mujoco.mj_step(self.model, self.data)
            self._detect_substep_events(note_events)
            self._accumulate_contact_forces(peak_forces)

        self._last_finger_forces = peak_forces
        cur_tip_z = self.get_tip_positions()[:, 2].astype(np.float32)
        self._last_tip_z_vel = np.clip((cur_tip_z - self._prev_tip_z) / self._control_dt, -2.0, 2.0)
        self._prev_tip_z = cur_tip_z.copy()
        key_depths = self._get_key_depths()
        pressed = self._key_pressed.astype(np.float32)

        return StepResult(
            obs=self._get_obs(),
            time=float(self.data.time),
            note_events=note_events,
            key_depths=key_depths,
            active_key_depths=key_depths,
            active_pressed=pressed,
            finger_forces=peak_forces.copy(),
            info={"n_contacts": int(self.data.ncon)},
        )

    def _get_key_depths(self) -> np.ndarray:
        angles = np.array([self.data.qpos[a] for a in self._key_qpos_adr], dtype=np.float32)
        return np.clip(angles / self._key_max_angles, 0.0, 1.0)

    def _get_key_vels(self) -> np.ndarray:
        return np.array([self.data.qvel[a] for a in self._key_qvel_adr], dtype=np.float32)

    def _detect_substep_events(self, events_out: list[NoteEvent]) -> None:
        depths = self._get_key_depths()
        vels = self._get_key_vels()
        t = float(self.data.time)
        for i in range(88):
            depth = float(depths[i])
            if not self._key_pressed[i]:
                if depth <= 0.05:
                    self._key_peak_vel[i] = 0.0
                    continue
                vel = float(vels[i])
                if depth > 0.08 and vel > self._key_peak_vel[i]:
                    self._key_peak_vel[i] = vel
                if depth >= NOTE_ON_DEPTH:
                    self._key_pressed[i] = True
                    k = KEY88_DEFS[i]
                    strike_speed = max(vel, float(self._key_peak_vel[i]))
                    norm_vel = float(np.clip(0.20 + 0.80 * ((strike_speed - 1.6) / 4.8), 0.20, 1.0))
                    events_out.append(
                        NoteEvent(
                            type="note_on", midi=k.midi, name=k.name,
                            key_index=i, active_index=i, velocity=norm_vel, time=t,
                        )
                    )
                    self._key_peak_vel[i] = 0.0
            else:
                if depth <= NOTE_OFF_DEPTH:
                    self._key_pressed[i] = False
                    k = KEY88_DEFS[i]
                    events_out.append(
                        NoteEvent(
                            type="note_off", midi=k.midi, name=k.name,
                            key_index=i, active_index=i, velocity=0.0, time=t,
                        )
                    )

    def _accumulate_contact_forces(self, peak_forces: np.ndarray) -> None:
        wrench = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            f_idx = self._tip_geom_to_finger.get(int(c.geom1))
            if f_idx is None:
                f_idx = self._tip_geom_to_finger.get(int(c.geom2))
            if f_idx is not None:
                mujoco.mj_contactForce(self.model, self.data, ci, wrench)
                nf = float(abs(wrench[0]))
                if nf > peak_forces[f_idx]:
                    peak_forces[f_idx] = nf

    def _get_obs(self) -> np.ndarray:
        wrist_q = self.get_wrist_qpos()
        wrist_v = self.get_wrist_qvel()
        finger_q = np.array([self.data.qpos[a] for a in self._finger_qpos_adr], dtype=np.float32)
        finger_v = np.array([self.data.qvel[a] for a in self._finger_qvel_adr], dtype=np.float32)

        tips = self.get_tip_positions()
        tip_heights = tips[:, 2] - 0.020
        tip_x_rel = tips[:, 0] - wrist_q[0]
        forces_norm = np.clip(self._last_finger_forces / 3.0, 0.0, 1.0)

        center_idx = int(np.argmin(np.abs(self._key_x - wrist_q[0])))
        wrist_q_equiv = wrist_q.copy()
        wrist_q_equiv[0] = float((wrist_q[0] - self._key_x[center_idx]) / WHITE_PITCH)

        all_depths = self._get_key_depths()
        local_depths = np.zeros(LOCAL_KEY_WINDOW, dtype=np.float32)
        local_pressed = np.zeros(LOCAL_KEY_WINDOW, dtype=np.float32)
        half = LOCAL_KEY_WINDOW // 2
        for j in range(LOCAL_KEY_WINDOW):
            ki = center_idx - half + j
            if 0 <= ki < 88:
                local_depths[j] = all_depths[ki]
                local_pressed[j] = 1.0 if self._key_pressed[ki] else 0.0

        if self._is_22dof:
            tip_y_rel = tips[:, 1] - (WRIST_ORIGIN_22[1] + wrist_q[1])
            # E3 (P0-3): prev normalized ctrl target (22D), local key angular velocity (15D), tip z vel (5D)
            span = np.maximum(self._action_high - self._action_low, 1e-4)
            prev_act_norm = np.clip(2.0 * (self._last_ctrl - self._action_low) / span - 1.0, -1.0, 1.0).astype(np.float32)
            prev_act_norm[0] = float(np.clip((self._last_ctrl[0] - wrist_q[0]) / 0.022, -1.0, 1.0))

            all_vels = self._get_key_vels()
            local_vels = np.zeros(LOCAL_KEY_WINDOW, dtype=np.float32)
            for j in range(LOCAL_KEY_WINDOW):
                ki = center_idx - half + j
                if 0 <= ki < 88:
                    local_vels[j] = float(np.clip(all_vels[ki] / 6.0, -1.5, 1.5))

            return np.concatenate(
                [
                    wrist_q_equiv, wrist_v, finger_q, finger_v,
                    tip_heights, tip_x_rel, tip_y_rel, forces_norm,
                    local_depths, local_pressed,
                    prev_act_norm, local_vels, self._last_tip_z_vel,
                ]
            ).astype(np.float32)

        abd_q = np.array([self.data.qpos[a] for a in self._abd_qpos_adr], dtype=np.float32)
        abd_v = np.array([self.data.qvel[a] for a in self._abd_qvel_adr], dtype=np.float32)
        return np.concatenate(
            [wrist_q_equiv, wrist_v, abd_q, abd_v, finger_q, finger_v, tip_heights, tip_x_rel, forces_norm, local_depths, local_pressed]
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
                bodies.append({"id": bid, "name": bname, "key_index": key_idx, "geoms": geoms})

        return {
            "instrument_id": self._spec.id,
            "hand_type": self.hand_type,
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
        key_depths = self._get_key_depths()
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
