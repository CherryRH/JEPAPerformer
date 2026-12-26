"""Phase 2 (Route A): Zero-Expert Energy-Minimizing RL Emergence on 88-Key Hanon Piano.

ZERO DP planner! ZERO human fingering rules! ZERO expert demonstrations!
  - Uses the self-supervised pretrained JEPA Encoder E_theta(s_t) -> z_t (128D)
    concatenated with translation-equivariant egocentric Hanon score lookahead (64D).
  - Optimizes a pure physical + energy-minimization reward via vectorized PPO:
      R_t = note_hit_reward - wrong_key_penalty + finger_agnostic_proximity
            - lambda_wrist * ||v_wrist_x||^2 - lambda_smooth * ||da||^2
  - Trained on Hanon No. 1-15 (random octaves across 88 keys), strictly holding out
    Hanon No. 16-20 for Zero-Shot emergence evaluation!
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hanon import (
    C_MAJOR_WHITE_MIDIS,
    PerformanceTracker88,
    Piece88,
    build_hanon_exercise,
)
from jepa_performer.instruments.piano_88key.scene_builder import FINGER88_DEFS, MIDI_TO_KEY88, WHITE_PITCH
from jepa_performer.jepa.model import ResidualMLP, StateEncoder
from jepa_performer.jepa.pretrain_88 import PianoJEPA88WMConfig


@dataclass
class JEPARL88Config:
    obs_dim: int = 77
    score_dim: int = 64  # 8 steps x 8 egocentric features
    act_dim: int = 16
    latent_dim: int = 128
    hidden_dim: int = 256
    horizon_steps: int = 8
    score_dt: float = 0.08


class JEPARLPianoPolicy(nn.Module):
    """Actor-Critic built on top of the pretrained SADL JEPA StateEncoder."""

    def __init__(self, cfg: JEPARL88Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = StateEncoder(cfg.obs_dim, cfg.latent_dim, cfg.hidden_dim)

        self.score_net = nn.Sequential(
            nn.Linear(cfg.score_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )

        in_dim = cfg.latent_dim + 128
        self.actor_body = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            ResidualMLP(cfg.hidden_dim, dropout=0.0),
            ResidualMLP(cfg.hidden_dim, dropout=0.0),
        )
        self.actor_mean = nn.Linear(cfg.hidden_dim, cfg.act_dim)
        # Initialize action mean near zero (neutral rest pose + zero wrist velocity)
        nn.init.zeros_(self.actor_mean.weight)
        nn.init.zeros_(self.actor_mean.bias)
        self.actor_logstd = nn.Parameter(torch.full((cfg.act_dim,), -0.8))

        self.critic = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            ResidualMLP(cfg.hidden_dim, dropout=0.0),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def load_jepa_encoder(self, wm_ckpt_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
        ckpt = torch.load(wm_ckpt_path, map_location="cpu", weights_only=False)
        wm_state = ckpt["model_state"]
        enc_state = {k.replace("encoder.", ""): v for k, v in wm_state.items() if k.startswith("encoder.")}
        self.encoder.load_state_dict(enc_state)
        return ckpt["obs_mean"].astype(np.float32), ckpt["obs_std"].astype(np.float32)

    def _features(self, obs_norm: torch.Tensor, score_feat: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs_norm)
        s = self.score_net(score_feat)
        return torch.cat([z, s], dim=-1)

    def get_value(self, obs_norm: torch.Tensor, score_feat: torch.Tensor) -> torch.Tensor:
        return self.critic(self._features(obs_norm, score_feat)).squeeze(-1)

    def get_action_and_value(
        self,
        obs_norm: torch.Tensor,
        score_feat: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._features(obs_norm, score_feat)
        mean = torch.tanh(self.actor_mean(self.actor_body(feat)))
        std = torch.exp(self.actor_logstd.clamp(-2.5, 0.2)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(feat).squeeze(-1)
        return action, log_prob, entropy, value

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def decode_policy_action(raw_act: np.ndarray, cur_wrist_x: float, rest_action: np.ndarray) -> np.ndarray:
    """Map normalized policy action [-1, 1]^16 -> physical 16-DoF MuJoCo joint targets.

    Using velocity-delta for wrist_x makes energy minimization completely natural across all 88 keys!
    """
    a = np.clip(raw_act, -1.0, 1.0)
    ctrl = rest_action.copy()
    # 0: wrist_x smooth delta (up to +/- 22 mm per 20ms step -> ~1.1 m/s max glide)
    ctrl[0] = float(np.clip(cur_wrist_x + a[0] * 0.022, -0.60, 0.60))
    # 1: wrist_y (black-key reach)
    ctrl[1] = float(np.clip(0.015 + a[1] * 0.032, -0.012, 0.056))
    # 2: wrist_z (lift / breath)
    ctrl[2] = float(np.clip(0.008 + a[2] * 0.020, -0.012, 0.032))
    # 3: wrist_roll
    ctrl[3] = float(a[3] * 0.18)
    # 4, 5: thumb & pinky rotational knuckle abduction (radians)
    ctrl[4] = float(np.clip(0.135 + a[4] * 0.285, -0.15, 0.42))
    ctrl[5] = float(np.clip(-0.135 + a[5] * 0.285, -0.42, 0.15))
    # 6..15: 5 fingers MCP & PIP centered between hover and strike
    for i, f in enumerate(FINGER88_DEFS):
        mcp_mid = 0.5 * (f.rest_mcp + f.strike_mcp)
        mcp_span = 0.5 * (f.strike_mcp - f.rest_mcp) + 0.14
        ctrl[6 + 2 * i] = float(np.clip(mcp_mid + a[6 + 2 * i] * mcp_span, -0.25, 0.94))
        ctrl[6 + 2 * i + 1] = float(np.clip(f.rest_pip + a[6 + 2 * i + 1] * 0.30, 0.25, 1.25))
    return ctrl


class HanonEmergenceEnv:
    """Single MuJoCo worker wrapping Piano88KeyEnv with finger-agnostic energy-minimizing reward."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.env = Piano88KeyEnv(control_hz=50.0)
        self.rest_action = self.env.get_rest_action()
        self.piece: Piece88 = build_hanon_exercise(1, n_bars_asc=3)
        self.bpm: float = 84.0
        self.prev_raw_act = np.zeros(16, dtype=np.float32)
        self.tracker = PerformanceTracker88(self.piece, self.bpm)
        self.max_steps = 280
        self.step_count = 0

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        # Sample a random Hanon No. 1-15 exercise at a random octave on the 88-key piano!
        num = int(self.rng.integers(1, 16))
        start_w = int(self.rng.integers(14, 34))  # Covers G2 through F5 across the 88-key keyboard!
        self.bpm = float(self.rng.uniform(76.0, 96.0))
        self.piece = build_hanon_exercise(num, n_bars_asc=2, start_white_idx=start_w, note_beats=0.5, bpm=self.bpm)

        # Start hand over the opening note's approximate neighborhood (no exact finger specified!)
        first_x = self.piece.notes[0].x
        init_wx = float(np.clip(first_x + self.rng.uniform(-0.04, 0.04), -0.56, 0.56))
        obs = self.env.reset(seed=int(self.rng.integers(0, 1_000_000)), initial_wrist_x=init_wx)
        self.prev_raw_act[:] = 0.0
        self.tracker.reset(self.piece, self.bpm)
        self.max_steps = int(self.piece.duration_seconds(self.bpm) * 50.0) + 10
        self.step_count = 0
        return obs, self._score_feat()

    def _score_feat(self) -> np.ndarray:
        tips = self.env.get_tip_positions()
        wx = float(self.env.get_wrist_qpos()[0])
        return self.piece.get_egocentric_score_features(
            float(self.env.data.time), self.bpm, wx, tips[:, 0], horizon_steps=8, dt=0.08
        )

    def step(self, raw_act: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, bool, dict[str, Any]]:
        cur_wx = float(self.env.get_wrist_qpos()[0])
        ctrl = decode_policy_action(raw_act, cur_wx, self.rest_action)
        res = self.env.step(ctrl)
        self.step_count += 1

        wrist_q = self.env.get_wrist_qpos()
        wrist_v = self.env.get_wrist_qvel()
        tips = self.env.get_tip_positions()

        target_mask, active_notes = self.piece.sample_target_state(res.time, bpm=self.bpm)
        pressed = res.active_pressed
        depths = res.key_depths

        # 1. Pure Music Reward (NO fingering labels!)
        if active_notes:
            tgt_idx = active_notes[0].key_idx
            tgt_depth = float(depths[tgt_idx])
            tgt_hit = 1.0 if pressed[tgt_idx] > 0.5 else 0.0
            wrong_presses = float(np.sum(pressed) - tgt_hit)

            # Dense finger-agnostic guiding potential: reward WHICHEVER finger is closest!
            kx = active_notes[0].x
            ky = -0.025 if active_notes[0].is_black else -0.048
            kz = 0.022 if active_notes[0].is_black else 0.012
            dists = np.sqrt((tips[:, 0] - kx) ** 2 + 0.45 * (tips[:, 1] - ky) ** 2 + 0.35 * (tips[:, 2] - kz) ** 2)
            d_min = float(np.min(dists))
            r_prox = 0.9 * float(np.exp(-((d_min / 0.032) ** 2)))
            r_key = 1.6 * tgt_hit + 0.7 * tgt_depth - 1.1 * wrong_presses
        else:
            # Release cleanly during rests / articulation gaps
            wrong_presses = float(np.sum(pressed))
            r_prox = 0.15
            r_key = -0.8 * wrong_presses

        # 2. Pure Physical Energy Minimization (Catalyst for 把位 & Multi-Finger Emergence!)
        # Penalizing wrist lateral velocity encourages anchoring in a 把位 and using all 5 fingers!
        e_wrist = 0.65 * float(wrist_v[0] ** 2) + 0.12 * float(wrist_v[1] ** 2 + wrist_v[2] ** 2)
        e_smooth = 0.06 * float(np.mean((raw_act - self.prev_raw_act) ** 2))
        self.prev_raw_act = raw_act.astype(np.float32).copy()

        reward = float(r_key + r_prox - e_wrist - e_smooth)
        self.tracker.update(res.time, pressed, res.note_events, wrist_x=float(wrist_q[0]), finger_forces=res.finger_forces)

        done = self.step_count >= self.max_steps
        info: dict[str, Any] = {}
        if done:
            info["summary"] = self.tracker.summary()
            obs, sfeat = self.reset()
            return obs, sfeat, reward, done, info

        return res.obs, self._score_feat(), reward, done, info


def _worker_loop(pipe: Any, seed: int) -> None:
    env = HanonEmergenceEnv(seed=seed)
    while True:
        cmd, payload = pipe.recv()
        if cmd == "reset":
            pipe.send(env.reset())
        elif cmd == "step":
            pipe.send(env.step(payload))
        elif cmd == "close":
            pipe.close()
            break


class VecHanonEnv:
    def __init__(self, num_envs: int = 8, base_seed: int = 100) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, base_seed + i), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for p in self.pipes:
            p.send(("reset", None))
        outs = [p.recv() for p in self.pipes]
        return np.stack([o[0] for o in outs]), np.stack([o[1] for o in outs])

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        outs = [p.recv() for p in self.pipes]
        obs = np.stack([o[0] for o in outs])
        sf = np.stack([o[1] for o in outs])
        rew = np.array([o[2] for o in outs], dtype=np.float32)
        done = np.array([o[3] for o in outs], dtype=np.float32)
        infos = [o[4] for o in outs]
        return obs, sf, rew, done, infos

    def close(self) -> None:
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=2.0)


def train_rl_emergence(
    wm_ckpt: Path | str = "checkpoints/piano_88key_jepa_wm.pt",
    out_dir: Path | str = "checkpoints",
    num_envs: int = 8,
    rollout_steps: int = 256,
    total_updates: int = 220,
    lr: float = 3.0e-4,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = JEPARL88Config()
    policy = JEPARLPianoPolicy(cfg).to(device)
    obs_mean, obs_std = policy.load_jepa_encoder(wm_ckpt)
    obs_mean_t = torch.from_numpy(obs_mean).to(device)
    obs_std_t = torch.from_numpy(obs_std).to(device)

    n_params = policy.count_parameters()
    total_env_steps = num_envs * rollout_steps * total_updates
    print(
        f"Phase 2 (Route A): Zero-Expert Energy-Minimizing PPO on {device} | "
        f"params={n_params/1e6:.2f}M | envs={num_envs} | total_steps={total_env_steps:,}"
    )

    # Lower LR on pretrained JEPA encoder so it adapts gently without losing physical representations
    enc_params = list(policy.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in policy.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.Adam(
        [{"params": enc_params, "lr": lr * 0.25}, {"params": head_params, "lr": lr}],
        eps=1e-5,
    )

    vec_env = VecHanonEnv(num_envs=num_envs, base_seed=seed + 100)
    obs_np, sf_np = vec_env.reset()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "piano_88key_jepa_rl.pt"
    hist_path = out_path / "training_history_88key.json"

    # Rollout buffers
    B_obs = torch.zeros((rollout_steps, num_envs, cfg.obs_dim), device=device)
    B_sf = torch.zeros((rollout_steps, num_envs, cfg.score_dim), device=device)
    B_act = torch.zeros((rollout_steps, num_envs, cfg.act_dim), device=device)
    B_logp = torch.zeros((rollout_steps, num_envs), device=device)
    B_rew = torch.zeros((rollout_steps, num_envs), device=device)
    B_done = torch.zeros((rollout_steps, num_envs), device=device)
    B_val = torch.zeros((rollout_steps, num_envs), device=device)

    history: list[dict] = []
    recent_f1: list[float] = []
    recent_fingers: list[int] = []
    recent_wrist_mm: list[float] = []

    t0 = time.perf_counter()
    gamma, gae_lambda = 0.99, 0.95
    clip_coef, ent_coef, vf_coef = 0.2, 0.004, 0.5
    minibatch_size = 512
    ppo_epochs = 6

    try:
        for update in range(1, total_updates + 1):
            frac = 1.0 - (update - 1.0) / total_updates
            optimizer.param_groups[0]["lr"] = lr * 0.25 * max(0.15, frac)
            optimizer.param_groups[1]["lr"] = lr * max(0.15, frac)

            policy.eval()
            for step in range(rollout_steps):
                obs_t = (torch.from_numpy(obs_np).to(device) - obs_mean_t) / obs_std_t
                sf_t = torch.from_numpy(sf_np).to(device)
                B_obs[step] = obs_t
                B_sf[step] = sf_t

                with torch.no_grad():
                    act_t, logp_t, _, val_t = policy.get_action_and_value(obs_t, sf_t)
                B_act[step] = act_t
                B_logp[step] = logp_t
                B_val[step] = val_t

                obs_np, sf_np, rew_np, done_np, infos = vec_env.step(act_t.cpu().numpy())
                B_rew[step] = torch.from_numpy(rew_np).to(device)
                B_done[step] = torch.from_numpy(done_np).to(device)

                for info in infos:
                    if "summary" in info:
                        s = info["summary"]
                        recent_f1.append(s["frame_f1"])
                        recent_fingers.append(len(s["fingers_used"]))
                        recent_wrist_mm.append(s["wrist_mm_per_note"])

            # GAE advantage calculation
            with torch.no_grad():
                next_obs_t = (torch.from_numpy(obs_np).to(device) - obs_mean_t) / obs_std_t
                next_sf_t = torch.from_numpy(sf_np).to(device)
                next_val = policy.get_value(next_obs_t, next_sf_t)
                adv = torch.zeros_like(B_rew)
                last_gae = torch.zeros(num_envs, device=device)
                for t in reversed(range(rollout_steps)):
                    nonterminal = 1.0 - B_done[t]
                    next_v = next_val if t == rollout_steps - 1 else B_val[t + 1]
                    delta = B_rew[t] + gamma * next_v * nonterminal - B_val[t]
                    last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
                    adv[t] = last_gae
                returns = adv + B_val

            # Flatten batch & run PPO updates
            flat_obs = B_obs.reshape(-1, cfg.obs_dim)
            flat_sf = B_sf.reshape(-1, cfg.score_dim)
            flat_act = B_act.reshape(-1, cfg.act_dim)
            flat_logp = B_logp.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = returns.reshape(-1)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

            policy.train()
            batch_n = flat_obs.shape[0]
            inds = np.arange(batch_n)
            for _ in range(ppo_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_n, minibatch_size):
                    mb = inds[start : start + minibatch_size]
                    _, new_logp, ent, new_val = policy.get_action_and_value(flat_obs[mb], flat_sf[mb], flat_act[mb])
                    ratio = torch.exp(new_logp - flat_logp[mb])
                    pg1 = -flat_adv[mb] * ratio
                    pg2 = -flat_adv[mb] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * ((new_val - flat_ret[mb]) ** 2).mean()
                    loss = pg_loss - ent_coef * ent.mean() + vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.8)
                    optimizer.step()

            if update == 1 or update % 15 == 0 or update == total_updates:
                env_steps = update * num_envs * rollout_steps
                m_f1 = float(np.mean(recent_f1[-24:])) if recent_f1 else 0.0
                m_fing = float(np.mean(recent_fingers[-24:])) if recent_fingers else 0.0
                m_wmm = float(np.mean(recent_wrist_mm[-24:])) if recent_wrist_mm else 0.0
                m_rew = float(B_rew.mean().item())
                elapsed = time.perf_counter() - t0
                row = {
                    "update": update,
                    "env_steps": env_steps,
                    "mean_reward": round(m_rew, 3),
                    "ep_f1": round(m_f1, 4),
                    "avg_fingers_used": round(m_fing, 2),
                    "wrist_mm_per_note": round(m_wmm, 1),
                    "elapsed_sec": round(elapsed, 1),
                }
                history.append(row)
                print(
                    f"Upd {update:03d}/{total_updates} ({env_steps:7,d} steps, {elapsed:5.0f}s) | "
                    f"rew={m_rew:+.2f} | F1={m_f1:.3f} | fingers={m_fing:.2f}/5 | wrist={m_wmm:5.1f} mm/note"
                )
    finally:
        vec_env.close()

    elapsed = time.perf_counter() - t0
    torch.save(
        {
            "arch": "piano_jepa_88_rl",
            "cfg": cfg.__dict__,
            "model_state": policy.state_dict(),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "n_params": n_params,
            "train_seconds": round(elapsed, 2),
        },
        ckpt_path,
    )
    hist_path.write_text(
        json.dumps(
            {
                "arch": "piano_jepa_88_rl",
                "device": str(device),
                "n_params": n_params,
                "total_env_steps": total_env_steps,
                "train_seconds": round(elapsed, 2),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved emergent 88-key JEPA-RL policy -> {ckpt_path} in {elapsed:.1f}s")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--updates", type=int, default=220)
    args = parser.parse_args()
    train_rl_emergence(num_envs=args.num_envs, total_updates=args.updates)
