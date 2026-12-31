"""FastAPI + WebSocket server streaming live MuJoCo bio22 inference on complete songs and random primitives."""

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

from eval.song_eval import load_song_eval_config
from src.controller.config import PolicyArchConfig, load_controller_config
from src.controller.critic import CriticConfig, TwinQLatentCritic
from src.controller.mpc import LatentMPCPlanner, MPCConfig
from src.controller.policy import GoalConditionedTokenController
from src.data.midi_corpus import DualHandCorpus, load_midi_corpus_config
from src.data.primitives import PRIMITIVE_CATEGORIES, PrimitiveEpisode, load_primitives_config, sample_primitive_episode
from src.env import Piano88Bio22Env, get_rest_normalized_action, load_env_config
from src.listening import ListeningRewardConfig, compute_listening_reward, load_listening_reward_config
from src.world_model.config import load_world_model_config
from src.world_model.models import build_world_model

DEFAULT_WORKBENCH_CONFIG_PATH = Path("configs/workbench/default.yaml")


@dataclass(frozen=True)
class WorkbenchConfig:
    env_config_path: str
    primitives_config_path: str
    corpus_config_path: str
    song_eval_config_path: str
    listening_reward_config_path: str
    controller_config_path: str
    controller_checkpoint_path: str
    checkpoints_root: str
    web_dist_dir: str
    default_source: str
    default_song_id: str
    song_max_duration_sec: float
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
        corpus_config_path=str(raw.get("corpus_config_path", "")),
        song_eval_config_path=str(raw.get("song_eval_config_path", "")),
        listening_reward_config_path=str(raw.get("listening_reward_config_path", "")),
        controller_config_path=str(raw["controller_config_path"]),
        controller_checkpoint_path=str(raw["controller_checkpoint_path"]),
        checkpoints_root=str(raw["checkpoints_root"]),
        web_dist_dir=str(raw["web_dist_dir"]),
        default_source=str(rt.get("default_source", "primitive")),
        default_song_id=str(rt.get("default_song_id", "")),
        song_max_duration_sec=float(rt.get("song_max_duration_sec", 30.0)),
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
    """Stateful MuJoCo + complete-song / random-primitive inference session backing the 3D Web Workbench."""

    def __init__(self, cfg: WorkbenchConfig) -> None:
        self.cfg = cfg
        self.env_cfg = load_env_config(cfg.env_config_path)
        self.env = Piano88Bio22Env(cfg=self.env_cfg)
        self.prim_cfg = load_primitives_config(cfg.primitives_config_path)
        self.rest_act_norm = get_rest_normalized_action(self.env_cfg)
        self.listen_rw_cfg: ListeningRewardConfig | None = (
            load_listening_reward_config(cfg.listening_reward_config_path)
            if cfg.listening_reward_config_path and Path(cfg.listening_reward_config_path).exists()
            else None
        )

        self.corpus: DualHandCorpus | None = None
        self.song_catalog: list[dict[str, Any]] = []
        self._finger_x_weight: float = 1.0
        self._finger_z_weight: float = 0.5
        self._init_song_catalog()

        self.runner = LiveControllerRunner(self.env, cfg.controller_config_path, cfg.controller_checkpoint_path)

        self.running: bool = False
        self.mode: str = "controller"  # "controller" | "idle"
        self.source: str = cfg.default_source if (cfg.default_source == "song" and self.song_catalog) else "primitive"
        self.category: str = cfg.default_category
        self.song_id: str = self._pick_initial_song_id(cfg.default_song_id)
        self.auto_resample: bool = True
        self.seed_counter: int = cfg.base_seed

        self.episode: PrimitiveEpisode | None = None
        self.episode_title: str = ""
        self.obs: np.ndarray = np.zeros(self.env.obs_dim, dtype=np.float32)
        self._prev_raw_act: np.ndarray = self.rest_act_norm.copy()
        self._matched_cmds: set[int] = set()
        self._extra_onsets: int = 0
        self._vel_errs: list[float] = []
        self._tp: int = 0
        self._fp: int = 0
        self._fn: int = 0
        self._finger_counts: list[int] = [0, 0, 0, 0, 0]
        self._cum_listen_reward: float = 0.0

        if self.source == "song" and self.song_id:
            self.load_song(self.song_id)
        else:
            self.resample_episode()

    def _init_song_catalog(self) -> None:
        if not self.cfg.corpus_config_path or not Path(self.cfg.corpus_config_path).exists():
            return
        try:
            corpus_cfg = load_midi_corpus_config(self.cfg.corpus_config_path)
            self.corpus = DualHandCorpus(corpus_cfg)
        except Exception:
            self.corpus = None
            return

        featured_ids: list[str] = []
        if self.cfg.song_eval_config_path and Path(self.cfg.song_eval_config_path).exists():
            se_cfg = load_song_eval_config(self.cfg.song_eval_config_path)
            featured_ids = [sp.piece_id for sp in se_cfg.pieces]
            self._finger_x_weight = se_cfg.finger_assign_x_weight
            self._finger_z_weight = se_cfg.finger_assign_z_weight
        featured_set = set(featured_ids)

        seen: set[str] = set()
        entries: list[dict[str, Any]] = []

        def _add_piece(pid: str, featured: bool) -> None:
            if pid in seen or self.corpus is None or pid not in self.corpus.pieces_by_id:
                return
            p = self.corpus.pieces_by_id[pid]
            if p.get("rh", {}).get("note_count", 0) < 6:
                return
            seen.add(pid)
            entries.append(
                {
                    "id": pid,
                    "collection": p["collection"],
                    "composer": p.get("composer", ""),
                    "title": p.get("title", pid),
                    "split": p.get("split", "eval"),
                    "featured": featured,
                    "duration_sec": round(float(p.get("total_duration_sec", 0.0)), 1),
                    "rh_notes": int(p.get("rh", {}).get("note_count", 0)),
                    "lh_notes": int(p.get("lh", {}).get("note_count", 0)),
                    "pure_white": int(p.get("rh", {}).get("black_count", 0)) == 0,
                }
            )

        for pid in featured_ids:
            _add_piece(pid, featured=True)
        for p in self.corpus.list_pieces(split="eval"):
            if p["piece_id"] in featured_set:
                continue
            if int(p.get("rh", {}).get("black_count", 0)) == 0:
                _add_piece(p["piece_id"], featured=False)

        self.song_catalog = entries

    def _pick_initial_song_id(self, preferred: str) -> str:
        ids = {s["id"] for s in self.song_catalog}
        if preferred in ids:
            return preferred
        return self.song_catalog[0]["id"] if self.song_catalog else ""

    def discover_checkpoints(self) -> list[dict[str, str]]:
        root = Path(self.cfg.checkpoints_root)
        if not root.exists():
            return []
        found: list[dict[str, str]] = []
        for p in sorted(root.glob("*/controller.pt")):
            found.append({"name": p.parent.name, "path": str(p).replace("\\", "/")})
        return found

    def load_song(self, piece_id: str | None = None) -> dict[str, Any]:
        if self.corpus is None or not self.song_catalog:
            return self.resample_episode()
        target_id = piece_id if (piece_id and piece_id in self.corpus.pieces_by_id) else self.song_id
        if not target_id:
            target_id = self.song_catalog[0]["id"]
        self.source = "song"
        self.song_id = target_id
        meta = self.corpus.pieces_by_id[target_id]
        self.episode = self.corpus.build_song_episode(
            self.env,
            target_id,
            max_duration_sec=self.cfg.song_max_duration_sec,
        )
        self.episode_title = f"{meta.get('composer', '')} · {meta.get('title', target_id)}".strip(" ·")
        return self.reset_current_episode()

    def next_random_song(self) -> dict[str, Any]:
        if not self.song_catalog:
            return self.resample_episode()
        self.seed_counter += 1
        rng = np.random.default_rng(self.seed_counter)
        candidates = [s["id"] for s in self.song_catalog if s["id"] != self.song_id] or [self.song_catalog[0]["id"]]
        pick = str(candidates[int(rng.integers(0, len(candidates)))])
        return self.load_song(pick)

    def resample_episode(self, category: str | None = None) -> dict[str, Any]:
        if category is not None and category in PRIMITIVE_CATEGORIES:
            self.category = category
        self.source = "primitive"
        self.seed_counter += 1
        rng = np.random.default_rng(self.seed_counter)
        self.episode = sample_primitive_episode(
            self.env,
            self.prim_cfg,
            rng,
            category=self.category,
            duration_sec=self.cfg.episode_duration_sec,
        )
        self.episode_title = f"{self.category} · seed {self.seed_counter}"
        return self.reset_current_episode()

    def reset_current_episode(self) -> dict[str, Any]:
        assert self.episode is not None
        self.obs = self.env.reset(initial_wrist_x=self.episode.initial_wrist_x)
        self.runner.reset_state()
        self._prev_raw_act = self.rest_act_norm.copy()
        self._matched_cmds.clear()
        self._extra_onsets = 0
        self._vel_errs.clear()
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._finger_counts = [0, 0, 0, 0, 0]
        self._cum_listen_reward = 0.0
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
            "source": self.source,
            "song_id": self.song_id if self.source == "song" else "",
            "title": self.episode_title or self.episode.category,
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
            "source": self.source,
            "songs": self.song_catalog,
            "song_id": self.song_id,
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
                if self.source == "song":
                    self.next_random_song()
                else:
                    self.resample_episode()
                resampled = True
            else:
                self.reset_current_episode()

        t_prev = float(self.env.data.time)
        wx_prev = float(self.env.get_wrist_qpos()[0])
        goal = self.env.encode_goal_horizon(self.episode.commands)
        if self.mode == "controller":
            raw_act = self.runner.act(self.obs, goal)
            res = self.env.step_normalized(raw_act)
        else:
            raw_act = self.rest_act_norm.copy()
            res = self.env.step(self.env.get_rest_action())
        self.obs = res.obs

        # Listening reward live breakdown (uses a copy of matched_cmds so eval accounting stays independent)
        listen_payload: dict[str, float] = {
            "total": 0.0,
            "r_sound": 0.0,
            "f_reach": 0.0,
            "r_bio": 0.0,
            "cum_total": round(self._cum_listen_reward, 2),
        }
        if self.listen_rw_cfg is not None:
            bd = compute_listening_reward(
                self.episode.commands,
                set(self._matched_cmds),
                res,
                prev_wrist_x=wx_prev,
                prev_time_sec=t_prev,
                key_x=self.env.key_x,
                lookahead_sec=self.env_cfg.goal_horizon.lookahead_sec,
                raw_act=raw_act,
                prev_raw_act=self._prev_raw_act,
                rest_act_norm=self.rest_act_norm,
                cfg=self.listen_rw_cfg,
            )
            self._cum_listen_reward += float(bd.total)
            listen_payload = {
                "total": round(float(bd.total), 3),
                "r_sound": round(float(bd.r_sound), 3),
                "f_reach": round(float(bd.r_reach), 3),
                "r_bio": round(float(bd.r_bio), 3),
                "cum_total": round(self._cum_listen_reward, 2),
            }
        self._prev_raw_act = raw_act.copy()

        # Online metrics update
        t_now = res.time
        target_active = np.zeros(self.env.cfg.keyboard.n_keys, dtype=bool)
        target_notes_now: list[dict[str, Any]] = []
        seen_t_keys: set[int] = set()
        for cmd in self.episode.commands:
            if cmd.onset_sec <= t_now <= cmd.onset_sec + cmd.duration_sec:
                target_active[cmd.key_index] = True
                if cmd.key_index not in seen_t_keys:
                    seen_t_keys.add(cmd.key_index)
                    k = self.env.keys[cmd.key_index]
                    target_notes_now.append(
                        {
                            "key_index": cmd.key_index,
                            "name": k.name,
                            "velocity": round(float(cmd.target_velocity), 2),
                            "matched_now": bool(res.key_pressed[cmd.key_index] > 0.5),
                        }
                    )
        pred_active = res.key_pressed > 0.5
        self._tp += int(np.sum(pred_active & target_active))
        self._fp += int(np.sum(pred_active & (~target_active)))
        self._fn += int(np.sum((~pred_active) & target_active))

        # Active & echoing physical heard sounds for Target-vs-Heard UI comparison
        heard_notes_now: list[dict[str, Any]] = []
        for idx_k in np.where(pred_active)[0]:
            k = self.env.keys[int(idx_k)]
            heard_notes_now.append(
                {
                    "key_index": int(idx_k),
                    "name": k.name,
                    "on_target": bool(target_active[int(idx_k)]),
                    "depth": round(float(res.key_depths[int(idx_k)]), 2),
                }
            )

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
                dx = np.abs(res.tip_positions[:, 0] - float(self.env.key_x[ev.key_index]))
                z_above = np.maximum(0.0, res.tip_positions[:, 2])
                f_idx = int(np.argmin(self._finger_x_weight * dx + self._finger_z_weight * z_above))
                self._finger_counts[f_idx] += 1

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
        tot_strikes = sum(self._finger_counts)
        finger_shares = [round(c / float(tot_strikes), 3) if tot_strikes > 0 else 0.0 for c in self._finger_counts]

        frame = self.env.get_frame_state()
        frame.update(
            {
                "type": "frame",
                "running": self.running,
                "mode": self.mode,
                "source": self.source,
                "bpm": 60.0,
                "note_events": events_payload,
                "target_active": [bool(x) for x in target_active],
                "target_notes_now": target_notes_now,
                "heard_notes_now": heard_notes_now,
                "listening_reward": listen_payload,
                "finger_shares": finger_shares,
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

    @app.get("/api/songs")
    async def api_songs() -> JSONResponse:
        return JSONResponse({"songs": session.song_catalog, "active_song_id": session.song_id})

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
                    if session.source == "song":
                        ep = session.next_random_song()
                    else:
                        ep = session.resample_episode(msg.get("category"))
                    await ws.send_text(json.dumps({"type": "episode", "episode": ep, "frame": session.env.get_frame_state()}))
                elif cmd == "set_source":
                    src = str(msg.get("source", "primitive"))
                    if src == "song" and session.song_catalog:
                        ep = session.load_song(msg.get("song_id") or session.song_id)
                    else:
                        ep = session.resample_episode(msg.get("category") or session.category)
                    await ws.send_text(json.dumps({"type": "episode", "episode": ep, "frame": session.env.get_frame_state()}))
                elif cmd == "set_song":
                    ep = session.load_song(str(msg.get("song_id", "")))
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
