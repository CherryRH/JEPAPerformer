"""FastAPI + WebSocket server streaming live MuJoCo bio22 inference on random keyboard primitives."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.contracts import KeyStrokeCommand, NoteEvent
from src.controller.config import PolicyArchConfig, load_controller_config
from src.controller.critic import CriticConfig, TwinQLatentCritic
from src.controller.mpc import LatentMPCPlanner, MPCConfig
from src.controller.policy import GoalConditionedTokenController
from src.data.primitives import PRIMITIVE_CATEGORIES, PrimitiveEpisode, load_primitives_config, sample_primitive_episode
from src.env import Piano88Bio22Env, load_env_config
from src.world_model.config import load_world_model_config
from src.world_model.models import build_world_model

DEFAULT_WORKBENCH_CONFIG_PATH = Path("configs/workbench/default.yaml")


@dataclass(frozen=True)
class WorkbenchConfig:
    env_config_path: str
    primitives_config_path: str
    controller_config_path: str
    controller_checkpoint_path: str
    checkpoints_root: str
    web_dist_dir: str
    default_category: str
    episode_duration_sec: float
    base_seed: int
    stream_hz: float
    onset_tol_sec: float
    host: str
    port: int


def load_workbench_config(path: str | Path = DEFAULT_WORKBENCH_CONFIG_PATH) -> WorkbenchConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    rt = raw["runtime"]
    return WorkbenchConfig(
        env_config_path=str(raw["env_config_path"]),
        primitives_config_path=str(raw["primitives_config_path"]),
        controller_config_path=str(raw["controller_config_path"]),
        controller_checkpoint_path=str(raw["controller_checkpoint_path"]),
        checkpoints_root=str(raw["checkpoints_root"]),
        web_dist_dir=str(raw["web_dist_dir"]),
        default_category=str(rt["default_category"]),
        episode_duration_sec=float(rt["episode_duration_sec"]),
        base_seed=int(rt["base_seed"]),
        stream_hz=float(rt["stream_hz"]),
        onset_tol_sec=float(rt["onset_tol_sec"]),
        host=str(rt["host"]),
        port=int(rt["port"]),
    )


class LiveControllerRunner:
    """CPU inference wrapper for Stage B GoalConditionedTokenController checkpoints."""

    def __init__(self, env: Piano88Bio22Env, ctrl_cfg_path: str, ckpt_path: str | Path) -> None:
        self.env = env
        self.ctrl_cfg_path = ctrl_cfg_path
        self.ckpt_path: str | None = None
        self.exp_name: str = "unloaded"
        self.wm: torch.nn.Module | None = None
        self.policy: GoalConditionedTokenController | None = None
        self.critic: TwinQLatentCritic | None = None
        self.planner: LatentMPCPlanner | None = None
        self.obs_mean: np.ndarray | None = None
        self.obs_std: np.ndarray | None = None
        self.hidden: torch.Tensor | None = None
        self.prev_act: torch.Tensor | None = None
        self.last_latency_ms: float = 0.0
        self.load_checkpoint(ckpt_path)

    def reset_state(self) -> None:
        if self.policy is not None:
            self.hidden = self.policy.init_hidden(1, torch.device("cpu"))
        else:
            self.hidden = None
        self.prev_act = None

    def load_checkpoint(self, ckpt_path: str | Path) -> bool:
        p = Path(ckpt_path)
        if not p.exists():
            self.ckpt_path = None
            self.exp_name = "no_checkpoint"
            self.wm = None
            self.policy = None
            self.critic = None
            self.planner = None
            self.hidden = None
            self.prev_act = None
            return False

        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        wm_cfg = load_world_model_config(ckpt["wm_config_path"])
        if "policy_cfg" in ckpt:
            pol_cfg = PolicyArchConfig(**ckpt["policy_cfg"])
        else:
            pol_cfg = load_controller_config(self.ctrl_cfg_path).policy

        wm = build_world_model(
            wm_cfg.model,
            layout=self.env.obs_layout,
            act_dim=self.env.act_dim,
            local_keys=self.env.cfg.keyboard.local_key_window,
        )
        wm.load_state_dict(ckpt["wm_state_dict"])
        wm.eval()

        policy = GoalConditionedTokenController(pol_cfg, wm_cfg.model.d_token)
        policy.load_state_dict(ckpt["policy_state_dict"])
        policy.eval()

        critic: TwinQLatentCritic | None = None
        planner: LatentMPCPlanner | None = None
        if "critic_state_dict" in ckpt and "critic_cfg" in ckpt:
            crit_cfg = CriticConfig(**ckpt["critic_cfg"])
            critic = TwinQLatentCritic(wm_cfg.model.d_token, pol_cfg.goal_dim, self.env.act_dim, crit_cfg)
            critic.load_state_dict(ckpt["critic_state_dict"])
            critic.eval()
            mpc_cfg = MPCConfig(**ckpt["mpc_cfg"]) if "mpc_cfg" in ckpt else MPCConfig()
            planner = LatentMPCPlanner(wm, policy, critic, mpc_cfg, self.env.cfg.goal_horizon.key_rel_x_scale_m)

        self.wm = wm
        self.policy = policy
        self.critic = critic
        self.planner = planner
        self.obs_mean = ckpt["obs_mean"].astype(np.float32)
        self.obs_std = ckpt["obs_std"].astype(np.float32)
        self.ckpt_path = str(p).replace("\\", "/")
        self.exp_name = str(ckpt.get("exp_name", p.parent.name))
        self.reset_state()
        return True

    @torch.no_grad()
    def act(self, obs: np.ndarray, goal_horizon: np.ndarray) -> np.ndarray:
        if self.wm is None or self.policy is None or self.obs_mean is None or self.obs_std is None:
            return np.zeros(self.env.act_dim, dtype=np.float32)
        t0 = time.perf_counter()
        on = torch.from_numpy(((obs - self.obs_mean) / self.obs_std).astype(np.float32)).unsqueeze(0)
        gt = torch.from_numpy(goal_horizon.astype(np.float32)).unsqueeze(0)
        z = self.wm.encode(on)
        tx_n = (
            torch.from_numpy(
                (obs[self.env.obs_layout.tip_x_rel] / self.env.cfg.goal_horizon.key_rel_x_scale_m).astype(np.float32)
            ).unsqueeze(0)
            if self.policy.use_pairwise_geom
            else None
        )
        hs_t = (
            torch.from_numpy(self.env.encode_heard_sound()).unsqueeze(0)
            if self.policy.use_heard_sound
            else None
        )
        if self.planner is not None and self.planner.cfg.enabled:
            act_t, self.hidden = self.planner.plan_step(z, gt, self.hidden, tx_n, self.prev_act)
        else:
            act_t, self.hidden = self.policy.forward_with_state(z, gt, self.hidden, tip_x_norm=tx_n, heard_sound=hs_t)
        self.prev_act = act_t
        raw_act = act_t.squeeze(0).numpy()
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return raw_act


class WorkbenchSession:
    """Stateful MuJoCo + random-primitive inference session backing the 3D Web Workbench."""

    def __init__(self, cfg: WorkbenchConfig) -> None:
        self.cfg = cfg
        self.env = Piano88Bio22Env(cfg=load_env_config(cfg.env_config_path))
        self.prim_cfg = load_primitives_config(cfg.primitives_config_path)
        self.runner = LiveControllerRunner(self.env, cfg.controller_config_path, cfg.controller_checkpoint_path)

        self.running: bool = False
        self.mode: str = "controller"  # "controller" | "idle"
        self.category: str = cfg.default_category
        self.auto_resample: bool = True
        self.seed_counter: int = cfg.base_seed

        self.episode: PrimitiveEpisode | None = None
        self.obs: np.ndarray = np.zeros(self.env.obs_dim, dtype=np.float32)
        self._matched_cmds: set[int] = set()
        self._extra_onsets: int = 0
        self._vel_errs: list[float] = []
        self._tp: int = 0
        self._fp: int = 0
        self._fn: int = 0

        self.resample_episode()

    def discover_checkpoints(self) -> list[dict[str, str]]:
        root = Path(self.cfg.checkpoints_root)
        if not root.exists():
            return []
        found: list[dict[str, str]] = []
        for p in sorted(root.glob("*/controller.pt")):
            found.append({"name": p.parent.name, "path": str(p).replace("\\", "/")})
        return found

    def resample_episode(self, category: str | None = None) -> dict[str, Any]:
        if category is not None and category in PRIMITIVE_CATEGORIES:
            self.category = category
        self.seed_counter += 1
        rng = np.random.default_rng(self.seed_counter)
        self.episode = sample_primitive_episode(
            self.env,
            self.prim_cfg,
            rng,
            category=self.category,
            duration_sec=self.cfg.episode_duration_sec,
        )
        return self.reset_current_episode()

    def reset_current_episode(self) -> dict[str, Any]:
        assert self.episode is not None
        self.obs = self.env.reset(initial_wrist_x=self.episode.initial_wrist_x)
        self.runner.reset_state()
        self._matched_cmds.clear()
        self._extra_onsets = 0
        self._vel_errs.clear()
        self._tp = 0
        self._fp = 0
        self._fn = 0
        return self.serialize_episode()

    def serialize_episode(self) -> dict[str, Any]:
        assert self.episode is not None
        notes = []
        midis = [c.midi for c in self.episode.commands] or [60, 72]
        for c in self.episode.commands:
            k = self.env.keys[c.key_index]
            notes.append(
                {
                    "pitch_idx": c.key_index,
                    "midi": c.midi,
                    "name": k.name,
                    "start_beat": c.onset_sec,
                    "duration_beats": c.duration_sec,
                    "velocity": c.target_velocity,
                }
            )
        return {
            "id": f"{self.episode.category}_{self.seed_counter}",
            "category": self.episode.category,
            "seed": self.seed_counter,
            "n_keys": self.env.cfg.keyboard.n_keys,
            "min_midi": min(midis),
            "max_midi": max(midis),
            "duration_sec": self.episode.duration_sec,
            "bpm": 60.0,
            "notes": notes,
        }

    def get_init_payload(self) -> dict[str, Any]:
        channels = [
            {"index": k.index, "midi": k.midi, "name": k.name, "is_black": k.is_black}
            for k in self.env.keys
        ]
        return {
            "type": "init",
            "spec": {
                "id": "piano_88key",
                "control_hz": round(self.env.control_hz, 1),
                "obs_dim": self.env.obs_dim,
                "act_dim": self.env.act_dim,
                "active_channels": channels,
            },
            "scene": self.env.get_scene_descriptor(),
            "categories": list(PRIMITIVE_CATEGORIES),
            "category": self.category,
            "checkpoints": self.discover_checkpoints(),
            "active_checkpoint": {
                "name": self.runner.exp_name,
                "path": self.runner.ckpt_path,
            },
            "episode": self.serialize_episode(),
            "mode": self.mode,
            "running": self.running,
            "auto_resample": self.auto_resample,
        }

    def step_frame(self) -> dict[str, Any]:
        assert self.episode is not None
        resampled = False
        if float(self.env.data.time) >= self.episode.duration_sec:
            if self.auto_resample:
                self.resample_episode()
                resampled = True
            else:
                self.reset_current_episode()

        goal = self.env.encode_goal_horizon(self.episode.commands)
        if self.mode == "controller":
            raw_act = self.runner.act(self.obs, goal)
            res = self.env.step_normalized(raw_act)
        else:
            res = self.env.step(self.env.get_rest_action())
        self.obs = res.obs

        # Online metrics update
        t_now = res.time
        target_active = np.zeros(self.env.cfg.keyboard.n_keys, dtype=bool)
        for cmd in self.episode.commands:
            if cmd.onset_sec <= t_now <= cmd.onset_sec + cmd.duration_sec:
                target_active[cmd.key_index] = True
        pred_active = res.key_pressed > 0.5
        self._tp += int(np.sum(pred_active & target_active))
        self._fp += int(np.sum(pred_active & (~target_active)))
        self._fn += int(np.sum((~pred_active) & target_active))

        events_payload = []
        for ev in res.note_events:
            events_payload.append(
                {
                    "type": ev.type,
                    "midi": ev.midi,
                    "name": ev.name,
                    "key_index": ev.key_index,
                    "velocity": round(ev.velocity, 3),
                    "raw_peak_vel": round(ev.raw_peak_vel, 2),
                    "time": round(ev.time, 3),
                }
            )
            if ev.type == "note_on":
                hit_idx = None
                for idx, cmd in enumerate(self.episode.commands):
                    if idx in self._matched_cmds or cmd.key_index != ev.key_index:
                        continue
                    if abs(ev.time - cmd.onset_sec) <= self.cfg.onset_tol_sec:
                        hit_idx = idx
                        break
                if hit_idx is not None:
                    self._matched_cmds.add(hit_idx)
                    self._vel_errs.append(abs(ev.velocity - self.episode.commands[hit_idx].target_velocity))
                else:
                    self._extra_onsets += 1

        denom = 2 * self._tp + self._fp + self._fn
        frame_f1 = (2.0 * self._tp / float(denom)) if denom > 0 else 0.0
        tips_x = res.tip_positions[:, 0]
        min_sep_mm = float(np.min(np.diff(tips_x)) * 1000.0)

        frame = self.env.get_frame_state()
        frame.update(
            {
                "type": "frame",
                "running": self.running,
                "mode": self.mode,
                "bpm": 60.0,
                "note_events": events_payload,
                "target_active": [bool(x) for x in target_active],
                "resampled": resampled,
                "episode": self.serialize_episode() if resampled else None,
                "metrics": {
                    "frame_f1": round(frame_f1, 3),
                    "matched_onsets": len(self._matched_cmds),
                    "total_onsets": len(self.episode.commands),
                    "extra_onsets": self._extra_onsets,
                    "vel_mae": round(float(np.mean(self._vel_errs)), 3) if self._vel_errs else 0.0,
                    "min_tip_sep_mm": round(min_sep_mm, 1),
                    "latency_ms": self.runner.last_latency_ms,
                },
            }
        )
        return frame


def create_app(config_path: str | Path = DEFAULT_WORKBENCH_CONFIG_PATH) -> FastAPI:
    cfg = load_workbench_config(config_path)
    session = WorkbenchSession(cfg)
    app = FastAPI(title="JEPAPerformer 3D Embodied Workbench")

    @app.get("/api/state")
    async def api_state() -> JSONResponse:
        return JSONResponse(session.get_init_payload())

    @app.post("/api/checkpoint")
    async def api_checkpoint(payload: dict[str, Any]) -> JSONResponse:
        path = str(payload.get("path", ""))
        ok = session.runner.load_checkpoint(path)
        return JSONResponse(
            {
                "ok": ok,
                "active_checkpoint": {
                    "name": session.runner.exp_name,
                    "path": session.runner.ckpt_path,
                },
            }
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_text(json.dumps(session.get_init_payload()))
        dt_sleep = 1.0 / max(1.0, cfg.stream_hz)

        async def _recv_loop() -> None:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                cmd = msg.get("cmd")
                if cmd == "play":
                    session.running = True
                elif cmd == "pause":
                    session.running = False
                elif cmd == "reset":
                    ep = session.reset_current_episode()
                    await ws.send_text(json.dumps({"type": "episode", "episode": ep, "frame": session.env.get_frame_state()}))
                elif cmd == "resample":
                    ep = session.resample_episode(msg.get("category"))
                    await ws.send_text(json.dumps({"type": "episode", "episode": ep, "frame": session.env.get_frame_state()}))
                elif cmd == "set_category":
                    ep = session.resample_episode(msg.get("category"))
                    await ws.send_text(json.dumps({"type": "episode", "episode": ep, "frame": session.env.get_frame_state()}))
                elif cmd == "set_mode":
                    mode = str(msg.get("mode", "controller"))
                    if mode in {"controller", "idle"}:
                        session.mode = mode
                elif cmd == "set_auto_resample":
                    session.auto_resample = bool(msg.get("value", True))
                elif cmd == "set_checkpoint":
                    ok = session.runner.load_checkpoint(str(msg.get("path", "")))
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "checkpoint",
                                "ok": ok,
                                "active_checkpoint": {
                                    "name": session.runner.exp_name,
                                    "path": session.runner.ckpt_path,
                                },
                            }
                        )
                    )

        recv_task = asyncio.create_task(_recv_loop())
        try:
            while True:
                if session.running:
                    frame = session.step_frame()
                    await ws.send_text(json.dumps(frame))
                await asyncio.sleep(dt_sleep)
        except WebSocketDisconnect:
            pass
        finally:
            recv_task.cancel()

    dist_dir = Path(cfg.web_dist_dir)
    if dist_dir.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(str(dist_dir / "index.html"))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the 3D Embodied Keyboard Workbench server.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_WORKBENCH_CONFIG_PATH))
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    cfg = load_workbench_config(args.config)
    app = create_app(args.config)
    uvicorn.run(app, host=args.host or cfg.host, port=args.port or cfg.port)


if __name__ == "__main__":
    main()
