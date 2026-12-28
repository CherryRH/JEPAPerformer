"""Phase 2 (Route A · Unified JEPA-RL): Zero-Expert Energy-Minimizing RL Emergence on 88-Key Hanon Piano.

ZERO DP planner! ZERO human fingering rules! ZERO expert demonstrations!
  - Keeps the ENTIRE pretrained JEPA World Model alive during RL:
      * StateEncoder E_theta(77D -> 128D) + EMA target_encoder
      * Projector P_phi + online SADL anti-collapse loss (prevents latent collapse under RL)
      * LatentPredictor F_psi (Roll-JEPA) trained online on live on-policy Hanon trajectories
        AND queried for 1-step passive physical drift imagination (delta_z_drift) in the policy!
      * RunningMeanStd online observation normalization initialized from Phase 1 babbling stats
  - Multi-scale translation-equivariant egocentric score lookahead (68D) with 20ms near-term
    timing resolution, explicit onset anticipation, remaining duration, and target velocity.
  - Pure physical + onset/release + energy-minimization reward via vectorized PPO.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hanon import (
    P2_SCORE_DIM,
    PerformanceTracker88,
    Piece88,
    build_hanon_exercise,
    sample_p2_training_piece,
)
from jepa_performer.instruments.piano_88key.scene_builder import FINGER88_DEFS, WHITE_PITCH
from jepa_performer.jepa.losses import latent_prediction_loss, sadl_anti_collapse_loss
from jepa_performer.jepa.model import LatentPredictor, Projector, ResidualMLP, StateEncoder


@dataclass
class JEPARL88Config:
    obs_dim: int = 77
    score_dim: int = P2_SCORE_DIM  # 6 multi-scale x 20D polyphonic semitone window + 8 timing/chord cues = 128D
    act_dim: int = 16
    latent_dim: int = 128
    hidden_dim: int = 256
    proj_dim: int = 128
    local_keys: int = 15
    wm_horizon: int = 4  # 4 steps @ 50Hz = 80ms online Roll-JEPA rollout
    use_wm_imagination: bool = True


class RunningMeanStd:
    """Online Welford running mean/std initialized from Phase 1 pretraining statistics."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, init_count: float = 30000.0) -> None:
        self.mean = mean.astype(np.float64).copy()
        self.var = np.maximum(std.astype(np.float64), 1e-4) ** 2
        self.count = float(init_count)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_count = x.shape[0]
        if batch_count == 0:
            return
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-8)
        self.count = tot_count

    @property
    def mean32(self) -> np.ndarray:
        return self.mean.astype(np.float32)

    @property
    def std32(self) -> np.ndarray:
        return np.maximum(np.sqrt(self.var), 1e-4).astype(np.float32)


class JEPARLPianoPolicy(nn.Module):
    """Unified JEPA World-Model + Actor-Critic policy with online SADL & Roll-JEPA."""

    def __init__(self, cfg: JEPARL88Config) -> None:
        super().__init__()
        self.cfg = cfg

        # Core JEPA World Model components (kept alive & trained online during RL!)
        self.encoder = StateEncoder(cfg.obs_dim, cfg.latent_dim, cfg.hidden_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.projector = Projector(cfg.latent_dim, cfg.proj_dim)
        self.predictor = LatentPredictor(cfg.latent_dim, cfg.act_dim, cfg.hidden_dim)
        self.local_key_probe = nn.Linear(cfg.latent_dim, cfg.local_keys)

        self.score_net = nn.Sequential(
            nn.Linear(cfg.score_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        in_dim = cfg.latent_dim * (2 if cfg.use_wm_imagination else 1) + 128
        self.actor_body = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            ResidualMLP(cfg.hidden_dim, dropout=0.0),
            ResidualMLP(cfg.hidden_dim, dropout=0.0),
        )
        self.actor_mean = nn.Linear(cfg.hidden_dim, cfg.act_dim)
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

    def load_jepa_world_model(
        self, wm_ckpt_path: Path | str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load full pretrained JEPA world model (encoder, target_encoder, projector, predictor, probe)."""
        ckpt = torch.load(wm_ckpt_path, map_location="cpu", weights_only=False)
        wm_state = ckpt["model_state"]
        missing, _ = self.load_state_dict(wm_state, strict=False)
        wm_prefixes = ("encoder.", "target_encoder.", "projector.", "predictor.", "local_key_probe.")
        missing_wm = [k for k in missing if k.startswith(wm_prefixes)]
        if missing_wm:
            raise RuntimeError(f"Missing world model weights in {wm_ckpt_path}: {missing_wm}")

        obs_mean = ckpt["obs_mean"].astype(np.float32)
        obs_std = ckpt["obs_std"].astype(np.float32)
        act_mean = ckpt.get("act_mean", np.zeros(self.cfg.act_dim, dtype=np.float32)).astype(np.float32)
        act_std = ckpt.get("act_std", np.ones(self.cfg.act_dim, dtype=np.float32)).astype(np.float32)
        return obs_mean, obs_std, act_mean, act_std

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.995) -> None:
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def _features(self, obs_norm: torch.Tensor, score_feat: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs_norm)
        s = self.score_net(score_feat)
        if self.cfg.use_wm_imagination:
            # 1-step passive physical drift prediction from Roll-JEPA world model (no RL grad into predictor)
            with torch.no_grad():
                zero_act = torch.zeros((z.shape[0], self.cfg.act_dim), device=z.device, dtype=z.dtype)
                z_drift = self.predictor.step(z.detach(), zero_act) - z.detach()
            return torch.cat([z, z_drift, s], dim=-1)
        return torch.cat([z, s], dim=-1)

    def compute_online_jepa_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        local_pressed: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Online Roll-JEPA + SADL + contact probe auxiliary objective on live PPO rollouts."""
        B, Hp1, _ = obs_seq.shape
        H = Hp1 - 1
        z_0 = self.encoder(obs_seq[:, 0, :])
        u_0 = self.projector(z_0)
        with torch.no_grad():
            z_tgt = self.target_encoder(obs_seq[:, 1:, :].reshape(B * H, -1)).reshape(B, H, self.cfg.latent_dim)

        loss_sadl, stats = sadl_anti_collapse_loss(z_0, u_0)
        z_pred = self.predictor.rollout(z_0, act_seq)
        loss_pred = latent_prediction_loss(z_pred, z_tgt)
        loss_probe = F.binary_cross_entropy_with_logits(self.local_key_probe(z_0), local_pressed)

        total = loss_pred + 0.35 * loss_sadl + 0.20 * loss_probe
        stats["wm_pred"] = float(loss_pred.item())
        stats["wm_probe"] = float(loss_probe.item())
        return total, stats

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

    Neutral abduction is centered at 0.0 rad so zero-action corresponds to a relaxed 5-finger span.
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
    # 4, 5: thumb & pinky rotational knuckle abduction centered at neutral 0.0 rad
    ctrl[4] = float(np.clip(a[4] * 0.42, -0.15, 0.42))
    ctrl[5] = float(np.clip(a[5] * 0.42, -0.42, 0.15))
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
        self.env = Piano88KeyEnv(control_hz=50.0, hand_type="legacy16")
        self.rest_action = self.env.get_rest_action()
        self.piece: Piece88 = build_hanon_exercise(1, n_bars_asc=3)
        self.bpm: float = 84.0
        self.prev_raw_act = np.zeros(16, dtype=np.float32)
        self.tracker = PerformanceTracker88(self.piece, self.bpm)
        self.max_steps = 280
        self.step_count = 0
        self._matched_reward_notes: set[int] = set()

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        # Sample diverse P2 episode: 12-key transposed Hanon, polyphonic chords, or black-key runs
        self.piece, self.bpm = sample_p2_training_piece(self.rng)

        # Place hand naturally over the opening notes' span (centered for chords, thumb-aligned for single notes)
        first_beat = self.piece.notes[0].start_beat
        first_notes = [n for n in self.piece.notes if abs(n.start_beat - first_beat) < 1e-4]
        if len(first_notes) >= 2:
            anchor_x = float(np.mean([n.x for n in first_notes]))
        else:
            anchor_x = float(first_notes[0].x + 2.0 * WHITE_PITCH)
        init_wx = float(np.clip(anchor_x + self.rng.uniform(-0.025, 0.025), -0.56, 0.56))
        obs = self.env.reset(seed=int(self.rng.integers(0, 1_000_000)), initial_wrist_x=init_wx)
        self.prev_raw_act[:] = 0.0
        self.tracker.reset(self.piece, self.bpm)
        self._matched_reward_notes.clear()
        self.max_steps = int(self.piece.duration_seconds(self.bpm) * 50.0) + 10
        self.step_count = 0
        return obs, self._score_feat()

    def _score_feat(self) -> np.ndarray:
        tips = self.env.get_tip_positions()
        wx = float(self.env.get_wrist_qpos()[0])
        return self.piece.get_egocentric_score_features(float(self.env.data.time), self.bpm, wx, tips[:, 0])

    def step(
        self, raw_act: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, dict[str, Any]]:
        cur_wx = float(self.env.get_wrist_qpos()[0])
        ctrl = decode_policy_action(raw_act, cur_wx, self.rest_action)
        act_equiv = ctrl.copy()
        act_equiv[0] = float(ctrl[0] - cur_wx)  # Translation-equivariant wrist delta for Roll-JEPA

        res = self.env.step(ctrl)
        self.step_count += 1

        wrist_q = self.env.get_wrist_qpos()
        wrist_v = self.env.get_wrist_qvel()
        tips = self.env.get_tip_positions()

        _, active_notes = self.piece.sample_target_state(res.time, bpm=self.bpm)
        pressed = res.active_pressed
        depths = res.key_depths

        # 1. Polyphonic Pure Music Reward (ZERO fingering labels!)
        if active_notes:
            # Deduplicate active target keys
            unique_notes: dict[int, Any] = {}
            for n in active_notes:
                unique_notes[n.key_idx] = n
            tgt_list = list(unique_notes.values())
            n_tgt = len(tgt_list)

            hits = sum(1.0 for n in tgt_list if pressed[n.key_idx] > 0.5)
            sum_depth = float(sum(depths[n.key_idx] for n in tgt_list))
            wrong_presses = max(0.0, float(np.sum(pressed) - hits))

            # Polyphonic finger-agnostic proximity: assign each target key to its closest UNASSIGNED fingertip!
            # Kept moderate (0.45) so hovering can NEVER beat actually pressing chord keys.
            used_fingers: set[int] = set()
            prox_terms: list[float] = []
            for n in tgt_list:
                kx = n.x
                ky = -0.018 if n.is_black else -0.048
                kz = 0.024 if n.is_black else 0.012
                dists = np.sqrt((tips[:, 0] - kx) ** 2 + 0.55 * (tips[:, 1] - ky) ** 2 + 0.35 * (tips[:, 2] - kz) ** 2)
                best_f = -1
                best_d = 1e9
                for fi in range(5):
                    if fi not in used_fingers and float(dists[fi]) < best_d:
                        best_d = float(dists[fi])
                        best_f = fi
                if best_f >= 0:
                    used_fingers.add(best_f)
                    prox_terms.append(float(np.exp(-((best_d / 0.034) ** 2))))
            r_prox = 0.45 * float(np.mean(prox_terms)) if prox_terms else 0.0

            chord_bonus = 0.65 if (n_tgt >= 2 and hits == n_tgt and wrong_presses == 0.0) else 0.0
            # Per-note hit & depth reward (NOT diluted by 1/n_tgt!) so 2-3 note chords are strongly net-positive
            r_key = 1.45 * hits + 0.45 * sum_depth + chord_bonus - 1.25 * wrong_presses
        else:
            # Release cleanly during rests / articulation gaps
            wrong_presses = float(np.sum(pressed))
            r_prox = 0.15 if wrong_presses == 0.0 else 0.0
            r_key = -1.15 * wrong_presses

        # 2. Explicit Onset Timing Bonus & Spurious Strike Penalty (works for simultaneous chord onsets!)
        r_onset = 0.0
        sec_per_beat = 60.0 / self.bpm
        for ev in res.note_events:
            if ev.type != "note_on":
                continue
            best_idx = None
            best_err = 0.12
            for idx, note in enumerate(self.piece.notes):
                if idx in self._matched_reward_notes or note.midi != ev.midi:
                    continue
                err = abs(ev.time - note.start_beat * sec_per_beat)
                if err < best_err:
                    best_err = err
                    best_idx = idx
            if best_idx is not None:
                self._matched_reward_notes.add(best_idx)
                r_onset += 1.35 * float(np.exp(-best_err / 0.035))
            else:
                r_onset -= 0.85

        # 3. Pure Physical Energy Minimization (gentler on wrist_y for agile black-key reach)
        e_wrist = 0.65 * float(wrist_v[0] ** 2) + 0.08 * float(wrist_v[1] ** 2) + 0.10 * float(wrist_v[2] ** 2)
        e_smooth = 0.05 * float(np.mean((raw_act - self.prev_raw_act) ** 2))
        self.prev_raw_act = raw_act.astype(np.float32).copy()

        reward = float(r_key + r_prox + r_onset - e_wrist - e_smooth)
        self.tracker.update(res.time, pressed, res.note_events, wrist_x=float(wrist_q[0]), finger_forces=res.finger_forces)

        done = self.step_count >= self.max_steps
        info: dict[str, Any] = {}
        if done:
            info["summary"] = self.tracker.summary()
            obs, sfeat = self.reset()
            return obs, sfeat, act_equiv, reward, done, info

        return res.obs, self._score_feat(), act_equiv, reward, done, info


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
    def __init__(self, num_envs: int = 12, base_seed: int = 100) -> None:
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

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        outs = [p.recv() for p in self.pipes]
        obs = np.stack([o[0] for o in outs])
        sf = np.stack([o[1] for o in outs])
        act_eq = np.stack([o[2] for o in outs])
        rew = np.array([o[3] for o in outs], dtype=np.float32)
        done = np.array([o[4] for o in outs], dtype=np.float32)
        infos = [o[5] for o in outs]
        return obs, sf, act_eq, rew, done, infos

    def close(self) -> None:
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=2.0)


def _extract_wm_windows(
    obs_buf: torch.Tensor,
    act_eq_buf: torch.Tensor,
    done_buf: torch.Tensor,
    lp_buf: torch.Tensor,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Extract contiguous (H+1)-step windows from the PPO rollout buffer without crossing episode resets."""
    T, N, _ = obs_buf.shape
    obs_seqs, act_seqs, lps = [], [], []
    for t in range(T - horizon):
        # Valid if no done occurred in steps t .. t + horizon - 1
        d_slice = done_buf[t : t + horizon]  # (H, N)
        valid = (d_slice.sum(dim=0) == 0.0)
        if not bool(valid.any()):
            continue
        obs_seqs.append(obs_buf[t : t + horizon + 1, valid].transpose(0, 1))
        act_seqs.append(act_eq_buf[t : t + horizon, valid].transpose(0, 1))
        lps.append(lp_buf[t, valid])
    if not obs_seqs:
        return None
    return torch.cat(obs_seqs, dim=0), torch.cat(act_seqs, dim=0), torch.cat(lps, dim=0)


def train_rl_emergence(
    wm_ckpt: Path | str = "checkpoints/piano_88key_jepa_wm.pt",
    out_dir: Path | str = "checkpoints",
    num_envs: int = 12,
    rollout_steps: int = 256,
    total_updates: int = 400,
    lr: float = 3.0e-4,
    wm_aux_coef: float = 0.25,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Avoid thread contention with MuJoCo worker processes
        torch.set_num_threads(min(6, max(2, (mp.cpu_count() or 8) // 2)))

    cfg = JEPARL88Config()
    policy = JEPARLPianoPolicy(cfg).to(device)
    init_obs_mean, init_obs_std, act_mean, act_std = policy.load_jepa_world_model(wm_ckpt)

    obs_rms = RunningMeanStd(init_obs_mean, init_obs_std, init_count=30000.0)
    act_mean_t = torch.from_numpy(act_mean).to(device)
    act_std_t = torch.from_numpy(act_std).to(device)

    n_params = policy.count_parameters()
    total_env_steps = num_envs * rollout_steps * total_updates
    print(
        f"Phase 2 (Unified JEPA-RL): Online SADL + Roll-JEPA + Energy-Minimizing PPO on {device} | "
        f"params={n_params/1e6:.2f}M | envs={num_envs} | total_steps={total_env_steps:,}"
    )

    enc_params = list(policy.encoder.parameters())
    wm_params = (
        list(policy.projector.parameters())
        + list(policy.predictor.parameters())
        + list(policy.local_key_probe.parameters())
    )
    special_ids = {id(p) for p in enc_params + wm_params}
    head_params = [p for p in policy.parameters() if id(p) not in special_ids and p.requires_grad]

    optimizer = torch.optim.Adam(
        [
            {"params": enc_params, "lr": lr * 0.35},
            {"params": wm_params, "lr": lr * 0.60},
            {"params": head_params, "lr": lr},
        ],
        eps=1e-5,
    )

    vec_env = VecHanonEnv(num_envs=num_envs, base_seed=seed + 100)
    obs_np, sf_np = vec_env.reset()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "piano_88key_jepa_rl.pt"
    hist_path = out_path / "training_history_88key.json"

    B_obs = torch.zeros((rollout_steps, num_envs, cfg.obs_dim), device=device)
    B_lp = torch.zeros((rollout_steps, num_envs, cfg.local_keys), device=device)
    B_sf = torch.zeros((rollout_steps, num_envs, cfg.score_dim), device=device)
    B_act = torch.zeros((rollout_steps, num_envs, cfg.act_dim), device=device)
    B_act_eq = torch.zeros((rollout_steps, num_envs, cfg.act_dim), device=device)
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
            scale = max(0.15, frac)
            optimizer.param_groups[0]["lr"] = lr * 0.35 * scale
            optimizer.param_groups[1]["lr"] = lr * 0.60 * scale
            optimizer.param_groups[2]["lr"] = lr * scale

            obs_mean_t = torch.from_numpy(obs_rms.mean32).to(device)
            obs_std_t = torch.from_numpy(obs_rms.std32).to(device)

            raw_obs_batch = np.empty((rollout_steps, num_envs, cfg.obs_dim), dtype=np.float32)

            policy.eval()
            for step in range(rollout_steps):
                raw_obs_batch[step] = obs_np
                obs_t = (torch.from_numpy(obs_np).to(device) - obs_mean_t) / obs_std_t
                sf_t = torch.from_numpy(sf_np).to(device)
                B_obs[step] = obs_t
                B_lp[step] = torch.from_numpy(obs_np[:, -cfg.local_keys :]).to(device)
                B_sf[step] = sf_t

                with torch.no_grad():
                    act_t, logp_t, _, val_t = policy.get_action_and_value(obs_t, sf_t)
                B_act[step] = act_t
                B_logp[step] = logp_t
                B_val[step] = val_t

                obs_np, sf_np, act_eq_np, rew_np, done_np, infos = vec_env.step(act_t.cpu().numpy())
                B_act_eq[step] = (torch.from_numpy(act_eq_np).to(device) - act_mean_t) / act_std_t
                B_rew[step] = torch.from_numpy(rew_np).to(device)
                B_done[step] = torch.from_numpy(done_np).to(device)

                for info in infos:
                    if "summary" in info:
                        s = info["summary"]
                        recent_f1.append(s["frame_f1"])
                        recent_fingers.append(len(s["fingers_used"]))
                        recent_wrist_mm.append(s["wrist_mm_per_note"])

            # Smoothly update RunningMeanStd with live on-policy observations
            obs_rms.update(raw_obs_batch.reshape(-1, cfg.obs_dim))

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

            flat_obs = B_obs.reshape(-1, cfg.obs_dim)
            flat_sf = B_sf.reshape(-1, cfg.score_dim)
            flat_act = B_act.reshape(-1, cfg.act_dim)
            flat_logp = B_logp.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = returns.reshape(-1)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

            # Extract contiguous windows for online Roll-JEPA + SADL auxiliary updates
            wm_windows = _extract_wm_windows(B_obs, B_act_eq, B_done, B_lp, cfg.wm_horizon)

            policy.train()
            batch_n = flat_obs.shape[0]
            inds = np.arange(batch_n)
            wm_pred_val, erank_val = 0.0, 0.0

            for epoch_i in range(ppo_epochs):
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

                # Online JEPA world-model + SADL step (2 passes per rollout)
                if wm_windows is not None and epoch_i < 2 and wm_aux_coef > 0.0:
                    w_obs, w_act, w_lp = wm_windows
                    n_w = w_obs.shape[0]
                    perm = torch.randperm(n_w, device=device)[: min(n_w, 512)]
                    wm_loss, wm_stats = policy.compute_online_jepa_loss(w_obs[perm], w_act[perm], w_lp[perm])
                    optimizer.zero_grad()
                    (wm_aux_coef * wm_loss).backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 1.5)
                    optimizer.step()
                    policy.update_target_encoder(0.995)
                    wm_pred_val = wm_stats["wm_pred"]
                    erank_val = wm_stats["erank"]

            if update == 1 or update % 20 == 0 or update == total_updates:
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
                    "wm_pred": round(wm_pred_val, 4),
                    "erank": round(erank_val, 1),
                    "elapsed_sec": round(elapsed, 1),
                }
                history.append(row)
                print(
                    f"Upd {update:03d}/{total_updates} ({env_steps:7,d} steps, {elapsed:5.0f}s) | "
                    f"rew={m_rew:+.2f} | F1={m_f1:.3f} | fing={m_fing:.2f}/5 | "
                    f"wrist={m_wmm:5.1f}mm | wm={wm_pred_val:.4f} | erank={erank_val:4.1f}"
                )
    finally:
        vec_env.close()

    elapsed = time.perf_counter() - t0
    torch.save(
        {
            "arch": "piano_jepa_88_rl",
            "cfg": cfg.__dict__,
            "model_state": policy.state_dict(),
            "obs_mean": obs_rms.mean32,
            "obs_std": obs_rms.std32,
            "act_mean": act_mean,
            "act_std": act_std,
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
    print(f"Saved unified 88-key JEPA-RL policy -> {ckpt_path} in {elapsed:.1f}s")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm-ckpt", type=str, default="checkpoints/piano_88key_jepa_wm.pt")
    parser.add_argument("--num-envs", type=int, default=12)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--wm-aux-coef", type=float, default=0.25)
    args = parser.parse_args()
    train_rl_emergence(
        wm_ckpt=args.wm_ckpt,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        wm_aux_coef=args.wm_aux_coef,
    )
