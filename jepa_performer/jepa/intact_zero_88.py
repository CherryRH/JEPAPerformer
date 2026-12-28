"""Route 2 (v4): XPU-Accelerated, Multiprocessing, 22-DoF Shadow-Isomorphic INTACT-Zero on 88-Key Piano.

Key upgrades:
  - Unified 22-DoF Shadow-Isomorphic Hand (`bio22` default, `shadow22` drop-in compatible):
      All 5 fingers have independent lateral abduction + 5-DoF thumb opposition + 5-DoF wrist (94D obs, 22D act).
  - Automatic Accelerator Detection: `cuda -> xpu (Intel Arc GPU) -> cpu`
  - Persistent Multiprocessing MuJoCo Rollout Pool (8-12 CPU workers in parallel -> 5-8x faster data collection!)
  - Pure JEPA + SADL + Roll-JEPA + Physical Inverse Dynamics + First-Order Differentiable Latent Imagination
    on 100% Procedural Piano Curriculum (Legato -> Broken Chords -> Block Chords -> Arpeggios).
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
from torch.utils.data import DataLoader, TensorDataset

from jepa_performer.instruments.piano_88key.curriculum import sample_curriculum_piece
from jepa_performer.instruments.piano_88key.env import LOCAL_KEY_WINDOW, Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hands import (
    ACT_DIM_22,
    OBS_DIM_22,
    SLICE_LOCAL_DEPTHS,
    SLICE_TIP_X_REL,
    SLICE_WRIST_VEL,
    decode_policy_action_22,
)
from jepa_performer.instruments.piano_88key.hanon import (
    KEY88_XS,
    P2_SCORE_DIM,
    PerformanceTracker88,
    Piece88,
    ScoreNote88,
)
from jepa_performer.instruments.piano_88key.scene_builder import WHITE_PITCH
from jepa_performer.jepa.losses import latent_prediction_loss, sadl_anti_collapse_loss
from jepa_performer.jepa.model import (
    IsomorphicIntentToAction,
    LatentPredictor,
    Projector,
    ResidualMLP,
    StateEncoder,
)


def select_best_device() -> torch.device:
    """Automatically select the fastest available accelerator: CUDA -> Intel XPU -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


@dataclass
class INTACTZero88Config:
    hand_type: str = "bio22"
    obs_dim: int = OBS_DIM_22   # 136D translation-equivariant Markov state (shared by bio22 & shadow22)
    score_dim: int = P2_SCORE_DIM  # 218D polyphonic, black-key, fingertip-aligned score
    act_dim: int = ACT_DIM_22   # 22D Shadow-isomorphic action space
    latent_dim: int = 128
    hidden_dim: int = 256
    proj_dim: int = 128
    local_keys: int = LOCAL_KEY_WINDOW  # 15
    pred_horizon: int = 8  # 8 steps @ 50Hz = 160ms Roll-JEPA & Latent Imagination horizon
    encoder_arch: str = "mlp"  # "mlp" (E3) | "token" (E4a) | "token_v2" (E4b part-isolated + anti-collision)
    d_tok: int = 64
    n_heads: int = 4


class ScoreIntentEncoder88(nn.Module):
    """Maps (current latent z_t, 218D egocentric polyphonic score R_t) -> latent intent delta_z_goal."""

    def __init__(self, score_dim: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.score_proj = nn.Sequential(
            nn.Linear(score_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            ResidualMLP(hidden_dim, dropout=0.0),
            ResidualMLP(hidden_dim, dropout=0.0),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, score_feat: torch.Tensor) -> torch.Tensor:
        s = self.score_proj(score_feat)
        return self.net(torch.cat([z_t, s], dim=-1))


class _PreLNCrossAttnBlock(nn.Module):
    """Lightweight Pre-LN Multi-Head Cross/Self-Attention + SiLU FFN block."""

    def __init__(self, d_tok: int, n_heads: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_tok)
        self.norm_kv = nn.LayerNorm(d_tok)
        self.attn = nn.MultiheadAttention(d_tok, n_heads, dropout=0.0, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_tok)
        self.ffn = nn.Sequential(
            nn.Linear(d_tok, d_tok * ffn_mult),
            nn.SiLU(),
            nn.Linear(d_tok * ffn_mult, d_tok),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor | None = None) -> torch.Tensor:
        qn = self.norm_q(q)
        if kv is None:
            out, _ = self.attn(qn, qn, qn, need_weights=False)
        else:
            kvn = self.norm_kv(kv)
            out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + out
        q = q + self.ffn(self.norm_ffn(q))
        return q


class TokenStateEncoder88(nn.Module):
    """E4a: Structured Token Cross-Attention StateEncoder for 136D Markov `bio22` observations.

    Decomposes flat obs into:
      - 1 Wrist Token   (15D: q_equiv, v, prev_act_wrist)
      - 5 Finger Tokens (20D each: q[5], v[5], prev_act[5], tip_h, tip_x_rel, tip_y_rel, force, tip_z_vel)
      - 15 Local Key Tokens (5D each: rel_pos, wrist_x_local, depth, pressed, vel)
    Runs Cross-Attn (part -> key) -> Self-Attn (part <-> part) -> Cross-Attn (part -> key)
    and projects the 6 part tokens to the shared 128D JEPA latent z_t.
    """

    def __init__(self, obs_dim: int, latent_dim: int, local_keys: int = 15, d_tok: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        assert obs_dim == OBS_DIM_22, f"TokenStateEncoder88 expects obs_dim={OBS_DIM_22}, got {obs_dim}"
        self.local_keys = local_keys
        self.d_tok = d_tok

        self.wrist_proj = nn.Sequential(nn.Linear(15, d_tok), nn.LayerNorm(d_tok), nn.SiLU())
        self.finger_proj = nn.Sequential(nn.Linear(20, d_tok), nn.LayerNorm(d_tok), nn.SiLU())
        self.key_proj = nn.Sequential(nn.Linear(5, d_tok), nn.LayerNorm(d_tok), nn.SiLU())

        self.part_emb = nn.Parameter(torch.randn(1, 6, d_tok) * 0.02)
        self.key_emb = nn.Parameter(torch.randn(1, local_keys, d_tok) * 0.02)

        rel_pos = torch.linspace(-1.0, 1.0, local_keys).view(1, local_keys, 1)
        self.register_buffer("rel_pos", rel_pos, persistent=False)

        self.cross1 = _PreLNCrossAttnBlock(d_tok, n_heads)
        self.self1 = _PreLNCrossAttnBlock(d_tok, n_heads)
        self.cross2 = _PreLNCrossAttnBlock(d_tok, n_heads)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(6 * d_tok),
            nn.Linear(6 * d_tok, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        orig_shape = obs.shape[:-1]
        x = obs.reshape(-1, obs.shape[-1])
        B = x.shape[0]

        # 1. Wrist token (15D)
        w_feat = torch.cat([x[:, 0:5], x[:, 5:10], x[:, 94:99]], dim=-1)
        w_tok = self.wrist_proj(w_feat).unsqueeze(1)  # (B, 1, d_tok)

        # 2. Five finger tokens (B, 5, 20)
        pad2 = x.new_zeros((B, 2))
        f_list = []
        # Thumb (5 DoF)
        f0 = torch.cat([
            x[:, 10:15], x[:, 27:32], x[:, 99:104],
            x[:, 44:45], x[:, 49:50], x[:, 54:55], x[:, 59:60], x[:, 131:132],
        ], dim=-1)
        f_list.append(f0)
        # Index, Middle, Ring, Pinky (3 DoF each, zero-padded to 5)
        for k in range(4):
            fi = k + 1
            fk = torch.cat([
                x[:, 15 + 3 * k:18 + 3 * k], pad2,
                x[:, 32 + 3 * k:35 + 3 * k], pad2,
                x[:, 104 + 3 * k:107 + 3 * k], pad2,
                x[:, 44 + fi:45 + fi], x[:, 49 + fi:50 + fi],
                x[:, 54 + fi:55 + fi], x[:, 59 + fi:60 + fi],
                x[:, 131 + fi:132 + fi],
            ], dim=-1)
            f_list.append(fk)
        f_feat = torch.stack(f_list, dim=1)  # (B, 5, 20)
        f_tok = self.finger_proj(f_feat)     # (B, 5, d_tok)

        wf_tok = torch.cat([w_tok, f_tok], dim=1) + self.part_emb  # (B, 6, d_tok)

        # 3. 15 local key tokens (B, 15, 5): [rel_pos, wrist_x_local, depth, pressed, vel]
        K = self.local_keys
        rel = self.rel_pos.expand(B, K, 1)
        wx_loc = x[:, 0:1].unsqueeze(1).expand(B, K, 1)
        depths = x[:, 64:64 + K].unsqueeze(-1)
        pressed = x[:, 79:79 + K].unsqueeze(-1)
        vels = x[:, 116:116 + K].unsqueeze(-1)
        k_feat = torch.cat([rel, wx_loc, depths, pressed, vels], dim=-1)
        k_tok = self.key_proj(k_feat) + self.key_emb  # (B, 15, d_tok)

        wf_tok = self.cross1(wf_tok, k_tok)
        wf_tok = self.self1(wf_tok)
        wf_tok = self.cross2(wf_tok, k_tok)

        z = self.out_proj(wf_tok.reshape(B, 6 * self.d_tok))
        return z.reshape(*orig_shape, -1)


class TokenScoreIntentEncoder88(nn.Module):
    """E4a: Cross-Attention ScoreIntentEncoder mapping (z_t, 218D score) -> delta_z_goal (128D).

    Decomposes 218D score into:
      - 15 Score Key Tokens    (6D each: activation across 6 lookahead horizons)
      - 5 Score Finger Tokens  (18D each: (under, dx, is_black) across 6 horizons)
      - 1 Global Timing Token  (38D: 6×5 overflow/chord cues + 8 global timing cues)
    Part queries derived from z_t cross-attend to all 21 score tokens, then self-attend
    for chord/hand-shift coordination before outputting delta_z_goal (128D).
    """

    def __init__(
        self,
        score_dim: int,
        latent_dim: int,
        hidden_dim: int,
        local_keys: int = 15,
        d_tok: int = 64,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        assert score_dim == P2_SCORE_DIM, f"TokenScoreIntentEncoder88 expects score_dim={P2_SCORE_DIM}, got {score_dim}"
        self.local_keys = local_keys
        self.d_tok = d_tok

        self.q_proj = nn.Sequential(nn.Linear(latent_dim, 6 * d_tok), nn.LayerNorm(6 * d_tok), nn.SiLU())
        self.part_emb = nn.Parameter(torch.randn(1, 6, d_tok) * 0.02)

        self.sk_proj = nn.Sequential(nn.Linear(6, d_tok), nn.LayerNorm(d_tok), nn.SiLU())
        self.sf_proj = nn.Sequential(nn.Linear(18, d_tok), nn.LayerNorm(d_tok), nn.SiLU())
        self.sg_proj = nn.Sequential(nn.Linear(38, d_tok), nn.LayerNorm(d_tok), nn.SiLU())

        self.sk_emb = nn.Parameter(torch.randn(1, local_keys, d_tok) * 0.02)
        self.sf_emb = nn.Parameter(torch.randn(1, 5, d_tok) * 0.02)
        self.sg_emb = nn.Parameter(torch.randn(1, 1, d_tok) * 0.02)

        self.cross1 = _PreLNCrossAttnBlock(d_tok, n_heads)
        self.self1 = _PreLNCrossAttnBlock(d_tok, n_heads)
        self.cross2 = _PreLNCrossAttnBlock(d_tok, n_heads)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(6 * d_tok),
            nn.Linear(6 * d_tok, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, score_feat: torch.Tensor) -> torch.Tensor:
        B = z_t.shape[0]
        steps = score_feat[:, :210].view(B, 6, 35)
        timing = score_feat[:, 210:]  # (B, 8)

        # 15 score key tokens (B, 15, 6)
        sk_feat = steps[:, :, :self.local_keys].transpose(1, 2).contiguous()
        sk_tok = self.sk_proj(sk_feat) + self.sk_emb

        # 5 score finger tokens (B, 5, 18)
        sf_feat = steps[:, :, 20:35].view(B, 6, 5, 3).permute(0, 2, 1, 3).contiguous().view(B, 5, 18)
        sf_tok = self.sf_proj(sf_feat) + self.sf_emb

        # 1 global timing/chord token (B, 1, 38)
        sg_feat = torch.cat([steps[:, :, 15:20].reshape(B, 30), timing], dim=-1).unsqueeze(1)
        sg_tok = self.sg_proj(sg_feat) + self.sg_emb

        ctx = torch.cat([sk_tok, sf_tok, sg_tok], dim=1)  # (B, 21, d_tok)
        q = self.q_proj(z_t).view(B, 6, self.d_tok) + self.part_emb

        q = self.cross1(q, ctx)
        q = self.self1(q)
        q = self.cross2(q, ctx)

        return self.out_proj(q.reshape(B, 6 * self.d_tok))


class PartIsolatedIntentToAction88(nn.Module):
    """E4b: Part-isolated isomorphic intent-to-action head (I_eta) for 22-DoF `bio22` / `shadow22`.

    Uses a shared latent trunk on (z_t, delta_z) then routes into 6 isolated per-part heads:
      - Wrist (5 DoF)
      - Thumb (5 DoF)
      - Index, Middle, Ring, Pinky (3 DoF each, separate output heads to prevent finger crosstalk)
    """

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int, d_part: int = 64) -> None:
        super().__init__()
        assert act_dim == ACT_DIM_22, f"PartIsolatedIntentToAction88 expects act_dim={ACT_DIM_22}, got {act_dim}"
        self.d_part = d_part
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            ResidualMLP(hidden_dim, dropout=0.0),
        )
        self.part_split = nn.Sequential(
            nn.Linear(hidden_dim, 6 * d_part),
            nn.LayerNorm(6 * d_part),
            nn.SiLU(),
        )
        self.wrist_head = nn.Sequential(nn.Linear(d_part, d_part), nn.SiLU(), nn.Linear(d_part, 5))
        self.thumb_head = nn.Sequential(nn.Linear(d_part, d_part), nn.SiLU(), nn.Linear(d_part, 5))
        self.finger_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_part, d_part), nn.SiLU(), nn.Linear(d_part, 3))
            for _ in range(4)
        ])

    def forward(self, z_t: torch.Tensor, delta_z: torch.Tensor) -> torch.Tensor:
        h = self.trunk(torch.cat([z_t, delta_z], dim=-1))
        parts = self.part_split(h).view(*h.shape[:-1], 6, self.d_part)
        w = self.wrist_head(parts[..., 0, :])
        f0 = self.thumb_head(parts[..., 1, :])
        fs = [self.finger_heads[k](parts[..., 2 + k, :]) for k in range(4)]
        return torch.cat([w, f0, *fs], dim=-1)


class PianoINTACTZero88(nn.Module):
    """Unified 88-Key INTACT-Zero model: SADL + Roll-JEPA + Latent Probes + Isomorphic Intent-to-Action."""

    def __init__(self, cfg: INTACTZero88Config) -> None:
        super().__init__()
        self.cfg = cfg
        is_token = cfg.encoder_arch in {"token", "token_v2"}

        # 1. JEPA World Model
        if is_token:
            self.encoder: nn.Module = TokenStateEncoder88(
                cfg.obs_dim, cfg.latent_dim, cfg.local_keys, cfg.d_tok, cfg.n_heads
            )
        else:
            self.encoder = StateEncoder(cfg.obs_dim, cfg.latent_dim, cfg.hidden_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.projector = Projector(cfg.latent_dim, cfg.proj_dim)
        self.predictor = LatentPredictor(cfg.latent_dim, cfg.act_dim, cfg.hidden_dim)

        # 2. Self-Supervised Physical Readout Probes (differentiable imagination readout!)
        self.key_depth_probe = nn.Sequential(
            nn.LayerNorm(cfg.latent_dim),
            nn.Linear(cfg.latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, cfg.local_keys),
        )
        self.wrist_vel_probe = nn.Linear(cfg.latent_dim, 3)  # vx, vy, vz
        self.tip_x_probe = nn.Linear(cfg.latent_dim, 5)      # 5 fingertip X offsets relative to wrist_x

        # 3. INTACT Isomorphic Intent-to-Action (shared by inverse dynamics & search-free score policy!)
        if is_token:
            self.score_intent: nn.Module = TokenScoreIntentEncoder88(
                cfg.score_dim, cfg.latent_dim, cfg.hidden_dim, cfg.local_keys, cfg.d_tok, cfg.n_heads
            )
        else:
            self.score_intent = ScoreIntentEncoder88(cfg.score_dim, cfg.latent_dim, cfg.hidden_dim)
        if cfg.encoder_arch == "token_v2":
            self.intent_to_action: nn.Module = PartIsolatedIntentToAction88(
                cfg.latent_dim, cfg.act_dim, cfg.hidden_dim
            )
        else:
            self.intent_to_action = IsomorphicIntentToAction(cfg.latent_dim, cfg.act_dim, cfg.hidden_dim)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.99) -> None:
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def act_from_latent(self, z_t: torch.Tensor, score_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable INTACT control from latent z_t -> (raw_act in [-1, 1]^act_dim, delta_z_goal)."""
        goal_intent = self.score_intent(z_t, score_feat)
        raw_act = torch.tanh(self.intent_to_action(z_t, goal_intent))
        return raw_act, goal_intent

    def act_search_free(self, obs_norm: torch.Tensor, score_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass (< 0.8 ms CPU) search-free INTACT control -> raw action in [-1, 1]^act_dim."""
        z_t = self.encoder(obs_norm)
        return self.act_from_latent(z_t, score_feat)

    def predict_probes(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode (local_15_key_depths [0..1], wrist_vel_3d, tip_x_rel_5d) from latent z."""
        depths = torch.sigmoid(self.key_depth_probe(z))
        wvel = self.wrist_vel_probe(z)
        tip_x = self.tip_x_probe(z)
        return depths, wvel, tip_x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _extract_probe_targets(obs_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract self-supervised physical probe targets directly from raw obs (supports 94D bio22/shadow22 & 77D legacy)."""
    if obs_raw.shape[-1] == OBS_DIM_22:
        local_depths = obs_raw[..., SLICE_LOCAL_DEPTHS].astype(np.float32)
        wrist_vel = obs_raw[..., SLICE_WRIST_VEL].astype(np.float32)
        tip_x_rel = obs_raw[..., SLICE_TIP_X_REL].astype(np.float32)
        return local_depths, wrist_vel, tip_x_rel
    # Legacy 77D fallback
    return (
        obs_raw[..., 47:62].astype(np.float32),
        obs_raw[..., 4:7].astype(np.float32),
        obs_raw[..., 37:42].astype(np.float32),
    )


def _babble_worker(args: tuple[int, int, str, int]) -> dict[str, np.ndarray]:
    """Single CPU worker for parallel self-supervised motor babbling in 22-DoF normalized action space."""
    n_episodes, steps_per_ep, hand_type, seed = args
    rng = np.random.default_rng(seed)
    env = Piano88KeyEnv(control_hz=50.0, hand_type=hand_type)
    rest = env.get_rest_action()
    act_dim = env.spec.act_dim

    all_obs, all_act, all_nobs = [], [], []
    ep_starts, ep_lengths = [], []
    cursor = 0

    for _ in range(n_episodes):
        start_wx = float(rng.uniform(-0.48, 0.48))
        obs = env.reset(seed=int(rng.integers(0, 1_000_000)), initial_wrist_x=start_wx)
        ep_obs, ep_act = [], []

        raw_target = np.zeros(act_dim, dtype=np.float32)
        raw_cur = np.zeros(act_dim, dtype=np.float32)
        hold = 0

        for _ in range(steps_per_ep):
            if hold <= 0:
                hold = int(rng.integers(8, 22))
                raw_target = np.zeros(act_dim, dtype=np.float32)
                # Wrist (5-DoF): x glide, y black-key reach, z lift, roll, pitch
                raw_target[0] = float(rng.uniform(-0.65, 0.65)) if rng.random() < 0.45 else 0.0
                raw_target[1] = float(rng.choice([-0.4, -0.2, 0.5, 0.9]))
                raw_target[2] = float(rng.uniform(-0.3, 0.5))
                raw_target[3] = float(rng.uniform(-0.4, 0.4))
                raw_target[4] = float(rng.uniform(-0.35, 0.35))

                # Random lateral abduction across ALL 5 fingers (thumb + index + middle + ring + pinky!)
                raw_target[5] = float(rng.uniform(-0.4, 0.85))   # th_cmc_abd
                raw_target[7] = float(rng.uniform(-0.5, 0.5))    # th_mcp_abd
                for k in range(4):
                    raw_target[10 + 3 * k] = float(rng.uniform(-0.65, 0.65))  # ff/mf/rf/lf mcp_abd

                # Hover baseline for all 5 fingers
                raw_target[6] = -0.35   # th_cmc_flex hover
                raw_target[8] = -0.65   # th_mcp_flex hover
                raw_target[9] = 0.0
                for k in range(4):
                    raw_target[10 + 3 * k + 1] = -0.70  # mcp_flex hover
                    raw_target[10 + 3 * k + 2] = 0.0

                # Choose 0, 1, 2, or 3 simultaneous striking fingers
                r_mode = float(rng.random())
                n_f = 0 if r_mode < 0.12 else (1 if r_mode < 0.50 else (2 if r_mode < 0.80 else 3))
                if n_f > 0:
                    for af in rng.choice(5, size=n_f, replace=False):
                        afi = int(af)
                        if afi == 0:
                            raw_target[6] = float(rng.uniform(0.45, 0.95))
                            raw_target[8] = float(rng.uniform(0.55, 1.0))
                            raw_target[9] = float(rng.uniform(-0.1, 0.4))
                        else:
                            base = 10 + 3 * (afi - 1)
                            raw_target[base + 1] = float(rng.uniform(0.65, 1.0))
                            raw_target[base + 2] = float(rng.uniform(-0.2, 0.3))
            hold -= 1

            raw_cur = 0.55 * raw_cur + 0.45 * raw_target + rng.normal(0.0, 0.04, size=act_dim).astype(np.float32)
            raw_act = np.clip(raw_cur, -1.0, 1.0).astype(np.float32)

            cur_wx = float(env.get_wrist_qpos()[0])
            ctrl = decode_policy_action_22(raw_act, cur_wx, rest)
            res = env.step(ctrl)
            ep_obs.append(obs.copy())
            ep_act.append(raw_act.copy())
            obs = res.obs

        ep_obs.append(obs.copy())
        ep_starts.append(cursor)
        ep_lengths.append(steps_per_ep)
        cursor += steps_per_ep
        all_obs.append(np.stack(ep_obs[:-1], axis=0))
        all_nobs.append(np.stack(ep_obs[1:], axis=0))
        all_act.append(np.stack(ep_act, axis=0))

    return {
        "obs": np.concatenate(all_obs, axis=0).astype(np.float32),
        "next_obs": np.concatenate(all_nobs, axis=0).astype(np.float32),
        "actions": np.concatenate(all_act, axis=0).astype(np.float32),
        "ep_starts": np.array(ep_starts, dtype=np.int32),
        "ep_lengths": np.array(ep_lengths, dtype=np.int32),
    }


def _merge_worker_chunks(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    merged: dict[str, list[np.ndarray]] = {}
    ep_starts, ep_lengths = [], []
    cursor = 0
    for ch in chunks:
        for s, l in zip(ch["ep_starts"], ch["ep_lengths"]):
            ep_starts.append(cursor + int(s))
            ep_lengths.append(int(l))
        cursor += int(ch["obs"].shape[0])
        for k, v in ch.items():
            if k in {"ep_starts", "ep_lengths"}:
                continue
            merged.setdefault(k, []).append(v)
    out = {k: np.concatenate(vs, axis=0) for k, vs in merged.items()}
    out["ep_starts"] = np.array(ep_starts, dtype=np.int32)
    out["ep_lengths"] = np.array(ep_lengths, dtype=np.int32)
    return out


def collect_self_supervised_babbling(
    n_episodes: int = 128,
    steps_per_ep: int = 240,
    hand_type: str = "bio22",
    num_workers: int = 8,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Parallel CPU self-supervised motor babbling across `num_workers` processes."""
    nw = max(1, min(num_workers, n_episodes))
    per_w = [n_episodes // nw + (1 if i < (n_episodes % nw) else 0) for i in range(nw)]
    tasks = [(per_w[i], steps_per_ep, hand_type, seed + 100 * i) for i in range(nw)]
    if nw == 1:
        return _babble_worker(tasks[0])
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        chunks = pool.map(_babble_worker, tasks)
    return _merge_worker_chunks(chunks)


def build_hindsight_piece(note_events: list[Any], bpm: float, end_time_sec: float) -> Piece88:
    """Reconstruct the exact hindsight score of what was actually played in a real MuJoCo rollout.

    Every real trajectory is a 100% physically valid demonstration for the notes it actually triggered!
    """
    sec_to_beat = bpm / 60.0
    open_notes: dict[int, list[Any]] = {}
    notes: list[ScoreNote88] = []
    for ev in note_events:
        midi = int(ev.midi)
        if ev.type == "note_on":
            open_notes.setdefault(midi, []).append(ev)
        elif ev.type == "note_off":
            stack = open_notes.get(midi)
            if stack:
                ev_on = stack.pop(0)
                dur_sec = max(0.04, float(ev.time) - float(ev_on.time))
                notes.append(
                    ScoreNote88(
                        midi=midi,
                        start_beat=float(ev_on.time) * sec_to_beat,
                        duration_beats=dur_sec * sec_to_beat,
                        velocity=float(ev_on.velocity),
                    )
                )
    for midi, stack in open_notes.items():
        for ev_on in stack:
            dur_sec = max(0.04, end_time_sec - float(ev_on.time))
            notes.append(
                ScoreNote88(
                    midi=midi,
                    start_beat=float(ev_on.time) * sec_to_beat,
                    duration_beats=dur_sec * sec_to_beat,
                    velocity=float(ev_on.velocity),
                )
            )
    notes.sort(key=lambda n: (n.start_beat, n.midi))
    return Piece88(
        id="hindsight",
        title="Hindsight",
        subtitle="hindsight",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split="train",
    )


def _rollout_worker_loop(pipe: Any, cfg_dict: dict[str, Any]) -> None:
    """Persistent CPU worker holding its own MuJoCo env + lightweight CPU INTACT model."""
    torch.set_num_threads(1)
    cfg = INTACTZero88Config(**cfg_dict)
    env = Piano88KeyEnv(control_hz=50.0, hand_type=cfg.hand_type)
    rest = env.get_rest_action()
    model = PianoINTACTZero88(cfg)
    model.eval()
    half = LOCAL_KEY_WINDOW // 2

    while True:
        cmd, payload = pipe.recv()
        if cmd == "close":
            pipe.close()
            break
        if cmd == "rollout":
            state_dict = payload["state_dict"]
            obs_mean = payload["obs_mean"]
            obs_std = payload["obs_std"]
            n_eps = int(payload["n_eps"])
            noise_std = float(payload["noise_std"])
            stage_progress = float(payload["stage_progress"])
            seed = int(payload["seed"])

            model.load_state_dict(state_dict)
            model.eval()
            rng = np.random.default_rng(seed)

            all_obs, all_nobs, all_act, all_sf, all_sf_hs = [], [], [], [], []
            all_td, all_tdx, all_tblk = [], [], []
            ep_starts, ep_lengths = [], []
            f1s, durs, wrists = [], [], []
            cursor = 0

            with torch.no_grad():
                for _ in range(n_eps):
                    piece, bpm = sample_curriculum_piece(rng, stage_progress=stage_progress)
                    fb = piece.notes[0].start_beat
                    fn = [n for n in piece.notes if abs(n.start_beat - fb) < 1e-4]
                    anchor_x = float(np.mean([n.x for n in fn])) if len(fn) >= 2 else float(fn[0].x + 2.0 * WHITE_PITCH)
                    init_wx = float(np.clip(anchor_x + rng.uniform(-0.02, 0.02), -0.56, 0.56))
                    obs = env.reset(seed=int(rng.integers(0, 1_000_000)), initial_wrist_x=init_wx)
                    tracker = PerformanceTracker88(piece, bpm)
                    tracker.reset()
                    max_steps = int(piece.duration_seconds(bpm) * 50.0) + 5

                    ep_o, ep_no, ep_a, ep_sf = [], [], [], []
                    ep_td, ep_tdx, ep_tb = [], [], []
                    ep_tsec, ep_wx, ep_tipx = [], [], []
                    ep_events: list[Any] = []

                    for _ in range(max_steps):
                        t_sec = float(env.data.time)
                        wx = float(env.get_wrist_qpos()[0])
                        tips = env.get_tip_positions()
                        tip_xs = tips[:, 0].copy()
                        sf = piece.get_egocentric_score_features(t_sec, bpm, wx, tip_xs)

                        obs_norm = (obs - obs_mean) / obs_std
                        act_t, _ = model.act_search_free(
                            torch.from_numpy(obs_norm).unsqueeze(0),
                            torch.from_numpy(sf).unsqueeze(0),
                        )
                        raw_a = act_t.squeeze(0).numpy()
                        if noise_std > 0.0:
                            raw_a = np.clip(raw_a + rng.normal(0.0, noise_std, size=raw_a.shape), -1.0, 1.0).astype(np.float32)

                        ctrl = decode_policy_action_22(raw_a, wx, rest)
                        res = env.step(ctrl)
                        ep_events.extend(res.note_events)
                        tracker.update(
                            res.time, res.active_pressed, res.note_events,
                            wrist_x=wx, finger_forces=res.finger_forces, compute_summary=False,
                        )

                        center_idx = int(np.argmin(np.abs(KEY88_XS - wx)))
                        _, active_notes = piece.sample_target_state(t_sec, bpm=bpm)
                        td = np.zeros(LOCAL_KEY_WINDOW, dtype=np.float32)
                        tdx = 0.0
                        tblk = 0.0
                        if active_notes:
                            xs = []
                            for n in active_notes:
                                rel = n.key_idx - center_idx
                                if -half <= rel <= half:
                                    td[rel + half] = 1.0
                                xs.append(n.x)
                                if n.is_black:
                                    tblk = 1.0
                            tdx = float(np.mean(xs) - wx)

                        ep_o.append(obs.copy())
                        ep_no.append(res.obs.copy())
                        ep_a.append(raw_a.copy())
                        ep_sf.append(sf.copy())
                        ep_td.append(td)
                        ep_tdx.append(tdx)
                        ep_tb.append(tblk)
                        ep_tsec.append(t_sec)
                        ep_wx.append(wx)
                        ep_tipx.append(tip_xs)
                        obs = res.obs

                    # Reconstruct hindsight score from actual note_events in the SAME real wrist frame!
                    hs_piece = build_hindsight_piece(ep_events, bpm, float(env.data.time))
                    ep_sf_hs = [
                        hs_piece.get_egocentric_score_features(ep_tsec[k], bpm, ep_wx[k], ep_tipx[k])
                        for k in range(len(ep_o))
                    ]

                    L = len(ep_o)
                    ep_starts.append(cursor)
                    ep_lengths.append(L)
                    cursor += L
                    all_obs.append(np.stack(ep_o, axis=0))
                    all_nobs.append(np.stack(ep_no, axis=0))
                    all_act.append(np.stack(ep_a, axis=0))
                    all_sf.append(np.stack(ep_sf, axis=0))
                    all_sf_hs.append(np.stack(ep_sf_hs, axis=0))
                    all_td.append(np.stack(ep_td, axis=0))
                    all_tdx.append(np.array(ep_tdx, dtype=np.float32))
                    all_tblk.append(np.array(ep_tb, dtype=np.float32))
                    s = tracker.summary()
                    f1s.append(s["frame_f1"])
                    durs.append(s["hit_dur_coverage"])
                    wrists.append(s["wrist_mm_per_note"])

            chunk = {
                "obs": np.concatenate(all_obs, axis=0).astype(np.float32),
                "next_obs": np.concatenate(all_nobs, axis=0).astype(np.float32),
                "actions": np.concatenate(all_act, axis=0).astype(np.float32),
                "score_feats": np.concatenate(all_sf, axis=0).astype(np.float32),
                "score_feats_hs": np.concatenate(all_sf_hs, axis=0).astype(np.float32),
                "tgt_depths": np.concatenate(all_td, axis=0).astype(np.float32),
                "tgt_dx": np.concatenate(all_tdx, axis=0).astype(np.float32),
                "tgt_black": np.concatenate(all_tblk, axis=0).astype(np.float32),
                "ep_starts": np.array(ep_starts, dtype=np.int32),
                "ep_lengths": np.array(ep_lengths, dtype=np.int32),
            }
            pipe.send((chunk, f1s, durs, wrists))


class ParallelRolloutPool:
    """Persistent multiprocessing MuJoCo pool so 8-12 CPU cores collect rollouts in ~5 seconds/round!"""

    def __init__(self, cfg: INTACTZero88Config, num_workers: int = 8) -> None:
        self.num_workers = max(1, num_workers)
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        for _ in range(self.num_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_rollout_worker_loop, args=(child, cfg.__dict__), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def collect(
        self,
        model: PianoINTACTZero88,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        n_episodes: int,
        noise_std: float,
        stage_progress: float,
        seed: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        nw = self.num_workers
        per_w = [n_episodes // nw + (1 if i < (n_episodes % nw) else 0) for i in range(nw)]
        active = [i for i in range(nw) if per_w[i] > 0]
        for i in active:
            self.pipes[i].send(
                (
                    "rollout",
                    {
                        "state_dict": cpu_state,
                        "obs_mean": obs_mean,
                        "obs_std": obs_std,
                        "n_eps": per_w[i],
                        "noise_std": noise_std,
                        "stage_progress": stage_progress,
                        "seed": seed + 100 * i,
                    },
                )
            )
        chunks, f1s, durs, wrists = [], [], [], []
        for i in active:
            ch, f1_l, dur_l, w_l = self.pipes[i].recv()
            chunks.append(ch)
            f1s.extend(f1_l)
            durs.extend(dur_l)
            wrists.extend(w_l)

        data = _merge_worker_chunks(chunks)
        stats = {
            "rollout_f1": float(np.mean(f1s)),
            "rollout_dur": float(np.mean(durs)),
            "rollout_wrist_mm": float(np.mean(wrists)),
        }
        return data, stats

    def close(self) -> None:
        for p in self.pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=2.0)


def _build_wm_sequences(
    datasets: list[dict[str, np.ndarray]],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    horizon: int,
) -> TensorDataset:
    seq_obs, seq_act, seq_d, seq_v, seq_tx = [], [], [], [], []
    for data in datasets:
        obs_norm = (data["obs"] - obs_mean) / obs_std
        nobs_norm = (data["next_obs"] - obs_mean) / obs_std
        d, v, tx = _extract_probe_targets(data["obs"])
        nd, nv, ntx = _extract_probe_targets(data["next_obs"])
        act = data["actions"]
        for s, l in zip(data["ep_starts"], data["ep_lengths"]):
            si, li = int(s), int(l)
            if li <= horizon:
                continue
            for off in range(li - horizon):
                idx = si + off
                seq_obs.append(np.concatenate([obs_norm[idx : idx + horizon], nobs_norm[idx + horizon - 1 : idx + horizon]], axis=0))
                seq_act.append(act[idx : idx + horizon])
                seq_d.append(np.concatenate([d[idx : idx + horizon], nd[idx + horizon - 1 : idx + horizon]], axis=0))
                seq_v.append(np.concatenate([v[idx : idx + horizon], nv[idx + horizon - 1 : idx + horizon]], axis=0))
                seq_tx.append(np.concatenate([tx[idx : idx + horizon], ntx[idx + horizon - 1 : idx + horizon]], axis=0))

    return TensorDataset(
        torch.from_numpy(np.stack(seq_obs, axis=0)),
        torch.from_numpy(np.stack(seq_act, axis=0)),
        torch.from_numpy(np.stack(seq_d, axis=0)),
        torch.from_numpy(np.stack(seq_v, axis=0)),
        torch.from_numpy(np.stack(seq_tx, axis=0)),
    )


def _build_imagination_dataset(
    datasets: list[dict[str, np.ndarray]],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    horizon: int,
) -> TensorDataset:
    obs0_l, sf_l, td_l, tdx_l, tblk_l = [], [], [], [], []
    for data in datasets:
        obs_norm = (data["obs"] - obs_mean) / obs_std
        sf = data["score_feats"]
        td = data["tgt_depths"]
        tdx = data["tgt_dx"]
        tblk = data["tgt_black"]
        for s, l in zip(data["ep_starts"], data["ep_lengths"]):
            si, li = int(s), int(l)
            if li <= horizon:
                continue
            for off in range(li - horizon):
                idx = si + off
                obs0_l.append(obs_norm[idx])
                sf_l.append(sf[idx : idx + horizon])
                td_l.append(td[idx + 1 : idx + horizon + 1])
                tdx_l.append(tdx[idx + 1 : idx + horizon + 1])
                tblk_l.append(tblk[idx + 1 : idx + horizon + 1])

    return TensorDataset(
        torch.from_numpy(np.stack(obs0_l, axis=0)),
        torch.from_numpy(np.stack(sf_l, axis=0)),
        torch.from_numpy(np.stack(td_l, axis=0)),
        torch.from_numpy(np.stack(tdx_l, axis=0)),
        torch.from_numpy(np.stack(tblk_l, axis=0)),
    )


def _train_world_model_epoch(
    model: PianoINTACTZero88,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    sums = {"pred": 0.0, "sadl": 0.0, "probe": 0.0, "inv": 0.0, "erank": 0.0}
    nb = 0
    for batch in loader:
        obs_seq, act_seq, depth_seq, wvel_seq, tip_x_seq = [b.to(device) for b in batch]
        B, Hp1, _ = obs_seq.shape
        H = Hp1 - 1

        z_0 = model.encoder(obs_seq[:, 0, :])
        u_0 = model.projector(z_0)
        with torch.no_grad():
            z_tgt = model.target_encoder(obs_seq[:, 1:, :].reshape(B * H, -1)).reshape(B, H, model.cfg.latent_dim)

        loss_sadl, stats = sadl_anti_collapse_loss(z_0, u_0)
        z_pred = model.predictor.rollout(z_0, act_seq)
        loss_pred = latent_prediction_loss(z_pred, z_tgt)

        d0, v0, tx0 = model.predict_probes(z_0)
        dp, vp, txp = model.predict_probes(z_pred)
        loss_probe = (
            F.mse_loss(d0, depth_seq[:, 0, :])
            + F.mse_loss(dp, depth_seq[:, 1:, :])
            + 0.25 * (F.smooth_l1_loss(v0, wvel_seq[:, 0, :]) + F.smooth_l1_loss(vp, wvel_seq[:, 1:, :]))
            + 0.25 * (F.smooth_l1_loss(tx0, tip_x_seq[:, 0, :]) + F.smooth_l1_loss(txp, tip_x_seq[:, 1:, :]))
        )

        # E1 (D6 fix): Compute delta_z_phys consistently from EMA target_encoder ONLY (eliminates 2.2x encoder drift!)
        with torch.no_grad():
            z_tgt_0 = model.target_encoder(obs_seq[:, 0, :])
            delta_z_phys = z_tgt[:, 0, :] - z_tgt_0
        pred_a_inv = torch.tanh(model.intent_to_action(z_0, delta_z_phys))
        loss_inv = F.smooth_l1_loss(pred_a_inv, act_seq[:, 0, :])

        loss = 1.0 * loss_pred + 0.30 * loss_sadl + 2.0 * loss_probe + 1.0 * loss_inv

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        model.update_target_encoder(0.99)

        sums["pred"] += float(loss_pred.item())
        sums["sadl"] += float(loss_sadl.item())
        sums["probe"] += float(loss_probe.item())
        sums["inv"] += float(loss_inv.item())
        sums["erank"] += stats["erank"]
        nb += 1

    return {k: v / max(1, nb) for k, v in sums.items()}


def compute_imagination_loss(
    model: PianoINTACTZero88,
    obs_0: torch.Tensor,
    sf_seq: torch.Tensor,
    tgt_depths: torch.Tensor,
    tgt_dx: torch.Tensor,
    tgt_black: torch.Tensor,
    onset_lead_steps: int = 1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """First-Order Differentiable Latent Imagination through Roll-JEPA (H=8 steps = 160ms)."""
    B, H, _ = sf_seq.shape
    with torch.no_grad():
        z = model.encoder(obs_0)

    acts, intents, pred_ds, pred_vs, pred_txs = [], [], [], [], []
    for h in range(H):
        a_h, g_h = model.act_from_latent(z, sf_seq[:, h, :])
        z = model.predictor.step(z, a_h)
        d_h, v_h, tx_h = model.predict_probes(z)
        acts.append(a_h)
        intents.append(g_h)
        pred_ds.append(d_h)
        pred_vs.append(v_h)
        pred_txs.append(tx_h)

    act_seq = torch.stack(acts, dim=1)          # (B, H, 22)
    intent_seq = torch.stack(intents, dim=1)    # (B, H, 128)
    pred_d = torch.stack(pred_ds, dim=1)        # (B, H, 15)
    pred_v = torch.stack(pred_vs, dim=1)        # (B, H, 3)
    pred_tx = torch.stack(pred_txs, dim=1)      # (B, H, 5)

    # 1. Exact Key-Strike Stability, Full Duration Hold & Sharp Huber Anti-Brush Release Loss
    #    E2 (P0-4 / D3 timing compensation): allow smooth pre-descent during the `onset_lead_steps`
    #    (20ms/step) directly before a note onset so the key crosses NOTE_ON_DEPTH right on beat
    #    instead of lagging +13.5ms due to being punished for descending early!
    tgt_mask = tgt_depths
    if onset_lead_steps > 0:
        pre_onset = torch.zeros_like(tgt_mask)
        for lag in range(1, min(onset_lead_steps + 1, H)):
            rise = F.relu(tgt_mask[:, lag:, :] - tgt_mask[:, :-lag, :])
            pre_onset[:, :-lag, :] = torch.maximum(pre_onset[:, :-lag, :], rise)
        non_tgt_mask = (1.0 - tgt_mask) * (1.0 - pre_onset)
    else:
        non_tgt_mask = 1.0 - tgt_mask
    hit_deficit = F.relu(0.90 - pred_d)
    loss_hit = (tgt_mask * (hit_deficit ** 2)).sum(dim=-1).mean()
    wrong_d = non_tgt_mask * pred_d
    loss_wrong = F.smooth_l1_loss(wrong_d, torch.zeros_like(wrong_d), reduction="none", beta=0.05).sum(dim=-1).mean()

    # 2. Smooth Wrist X Tracking (E1/D4 fix: integrate real PD wrist velocity from world model probe
    #    instead of naive commanded a[0]*0.022 which lagged by 14.2 mm!)
    cum_wx = torch.cumsum(pred_v[..., 0] * 0.02, dim=1)
    has_tgt = (tgt_mask.sum(dim=-1) > 0.5).float()
    need_move = ((torch.abs(tgt_dx) > 0.004) | (has_tgt > 0.5)).float()
    loss_wx = (need_move * F.smooth_l1_loss(cum_wx, tgt_dx, reduction="none", beta=0.02)).mean()

    wy_target = tgt_black * 0.78 + (1.0 - tgt_black) * (-0.32)
    loss_wy = (has_tgt * ((act_seq[..., 1] - wy_target) ** 2)).mean()

    pressed_load = pred_d.sum(dim=-1)
    loss_slide_drag = ((act_seq[..., 0] ** 2) * pressed_load).mean()

    # 3. Physical Energy Minimization, 1st-Order Smoothness & 2nd-Order Anti-Jitter Jerk Penalty
    loss_energy = (0.35 * (pred_v[..., 0] ** 2) + 0.06 * (pred_v[..., 1] ** 2 + pred_v[..., 2] ** 2)).mean()
    da = act_seq[:, 1:, :] - act_seq[:, :-1, :]
    d2a = da[:, 1:, :] - da[:, :-1, :]
    loss_smooth = (da ** 2).mean()
    loss_jerk = (d2a ** 2).mean()
    loss_intent_reg = (intent_seq ** 2).mean()

    # 4. E4b Anti-Collision Finger Spacing (uses differentiable tip_x_probe!) & Abduction Damping
    loss_finger_col = pred_tx.new_tensor(0.0)
    loss_abd = pred_tx.new_tensor(0.0)
    if getattr(model.cfg, "encoder_arch", "mlp") == "token_v2":
        sep = pred_tx[..., 1:] - pred_tx[..., :-1]  # adjacent gaps f1-f0, f2-f1, f3-f2, f4-f3 (meters)
        loss_finger_col = (F.relu((0.015 - sep) / WHITE_PITCH) ** 2).sum(dim=-1).mean()
        loss_abd = (act_seq[..., (5, 7, 10, 13, 16, 19)] ** 2).mean()

    total = (
        6.0 * loss_hit
        + 9.0 * loss_wrong
        + 2.8 * loss_wx
        + 1.3 * loss_wy
        + 0.9 * loss_slide_drag
        + 0.30 * loss_energy
        + 1.20 * loss_smooth
        + 1.50 * loss_jerk
        + 0.015 * loss_intent_reg
        + 2.50 * loss_finger_col
        + 0.35 * loss_abd
    )
    stats = {
        "imag_total": float(total.item()),
        "imag_hit": float(loss_hit.item()),
        "imag_wrong": float(loss_wrong.item()),
        "imag_wx": float(loss_wx.item()),
        "imag_col": float(loss_finger_col.item()),
    }
    return total, stats


def _train_imagination_epoch(
    model: PianoINTACTZero88,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    onset_lead_steps: int = 1,
) -> dict[str, float]:
    frozen_modules = [
        model.encoder,
        model.projector,
        model.predictor,
        model.key_depth_probe,
        model.wrist_vel_probe,
        model.tip_x_probe,
        model.intent_to_action,
    ]
    for m in frozen_modules:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    model.score_intent.train()

    sums = {"imag_total": 0.0, "imag_hit": 0.0, "imag_wrong": 0.0, "imag_wx": 0.0}
    nb = 0
    try:
        for batch in loader:
            obs_0, sf_seq, td, tdx, tblk = [b.to(device) for b in batch]
            loss, stats = compute_imagination_loss(
                model, obs_0, sf_seq, td, tdx, tblk, onset_lead_steps=onset_lead_steps
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.score_intent.parameters(), 2.0)
            optimizer.step()
            for k in sums:
                sums[k] += stats[k]
            nb += 1
    finally:
        for m in frozen_modules:
            for p in m.parameters():
                p.requires_grad_(True)

    return {k: v / max(1, nb) for k, v in sums.items()}


def _build_hindsight_dataset(
    datasets: list[dict[str, np.ndarray]],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
) -> TensorDataset:
    obs0 = np.concatenate([(d["obs"] - obs_mean) / obs_std for d in datasets], axis=0).astype(np.float32)
    obs1 = np.concatenate([(d["next_obs"] - obs_mean) / obs_std for d in datasets], axis=0).astype(np.float32)
    sf_hs = np.concatenate([d["score_feats_hs"] for d in datasets], axis=0).astype(np.float32)
    acts = np.concatenate([d["actions"] for d in datasets], axis=0).astype(np.float32)
    return TensorDataset(
        torch.from_numpy(obs0),
        torch.from_numpy(obs1),
        torch.from_numpy(sf_hs),
        torch.from_numpy(acts),
    )


def _train_hindsight_epoch(
    model: PianoINTACTZero88,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """E1 (P0-1 + D6): Zero-expert Hindsight Self-Imitation + L_intent manifold alignment.

    Trains G_omega on REAL physically executed (obs, hindsight_score) -> (delta_z_phys, action) pairs
    with E_theta, E_bar, and I_eta frozen, pulling Delta_z_goal directly onto the physical manifold!
    """
    frozen = [model.encoder, model.target_encoder, model.intent_to_action]
    for m in frozen:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    model.score_intent.train()

    sums = {"hs_act": 0.0, "hs_intent": 0.0, "hs_cos": 0.0}
    nb = 0
    try:
        for obs0, obs1, sf_hs, act in loader:
            obs0, obs1, sf_hs, act = obs0.to(device), obs1.to(device), sf_hs.to(device), act.to(device)
            with torch.no_grad():
                z0 = model.encoder(obs0)
                zt0 = model.target_encoder(obs0)
                zt1 = model.target_encoder(obs1)
                dz_phys = zt1 - zt0

            dz_goal = model.score_intent(z0, sf_hs)
            cos_sim = F.cosine_similarity(dz_goal, dz_phys, dim=-1).mean()
            loss_intent = F.smooth_l1_loss(dz_goal, dz_phys) + 0.5 * (1.0 - cos_sim)
            pred_a = torch.tanh(model.intent_to_action(z0, dz_goal))
            loss_act = F.smooth_l1_loss(pred_a, act)
            loss = 0.5 * loss_act + 0.8 * loss_intent

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.score_intent.parameters(), 2.0)
            optimizer.step()

            sums["hs_act"] += float(loss_act.item())
            sums["hs_intent"] += float(loss_intent.item())
            sums["hs_cos"] += float(cos_sim.item())
            nb += 1
    finally:
        for m in frozen:
            for p in m.parameters():
                p.requires_grad_(True)
        for p in model.target_encoder.parameters():
            p.requires_grad_(False)

    return {k: v / max(1, nb) for k, v in sums.items()}


def train_intact_zero_88(
    hand_type: str = "bio22",
    encoder_arch: str = "mlp",
    babble_episodes: int = 128,
    wm_epochs: int = 25,
    n_rounds: int = 16,
    episodes_per_round: int = 40,
    imag_epochs: int = 10,
    hindsight_epochs: int = 2,
    onset_lead_steps: int = 1,
    num_workers: int = 8,
    out_dir: Path | str = "checkpoints",
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_best_device()
    if device.type == "cpu":
        torch.set_num_threads(min(8, max(2, torch.get_num_threads())))

    t_start = time.perf_counter()
    cfg = INTACTZero88Config(hand_type=hand_type, encoder_arch=encoder_arch)
    model = PianoINTACTZero88(cfg).to(device)
    n_params = model.count_parameters()
    dev_name = str(device)
    if device.type == "xpu":
        dev_name = f"xpu ({torch.xpu.get_device_name(0)})"
    elif device.type == "cuda":
        dev_name = f"cuda ({torch.cuda.get_device_name(0)})"
    arch_tag = (
        "piano_intact_zero_88_token_v2" if encoder_arch == "token_v2"
        else ("piano_intact_zero_88_token" if encoder_arch == "token" else "piano_intact_zero_88")
    )
    print(
        f"=== Route 2 (v4 · 22-DoF {hand_type} INTACT-Zero · arch={encoder_arch}) on {dev_name} | "
        f"params={n_params/1e6:.2f}M | workers={num_workers} ==="
    )

    # ── Phase 1: Parallel Self-Supervised World Model + Inverse Dynamics Pretraining ──
    t0 = time.perf_counter()
    babble = collect_self_supervised_babbling(
        n_episodes=babble_episodes, steps_per_ep=240, hand_type=hand_type, num_workers=num_workers, seed=seed
    )
    obs_mean = babble["obs"].mean(axis=0).astype(np.float32)
    obs_std = np.maximum(babble["obs"].std(axis=0), 1e-4).astype(np.float32)
    print(f"[Phase 1] Collected {babble['obs'].shape[0]:,} 22-DoF babbling frames in {time.perf_counter() - t0:.1f}s")

    wm_ds = _build_wm_sequences([babble], obs_mean, obs_std, cfg.pred_horizon)
    wm_loader = DataLoader(wm_ds, batch_size=384, shuffle=True, drop_last=True)

    wm_params = (
        list(model.encoder.parameters())
        + list(model.projector.parameters())
        + list(model.predictor.parameters())
        + list(model.key_depth_probe.parameters())
        + list(model.wrist_vel_probe.parameters())
        + list(model.tip_x_probe.parameters())
        + list(model.intent_to_action.parameters())
    )
    opt_wm = torch.optim.AdamW(wm_params, lr=1.2e-3, weight_decay=1e-4)
    sched_wm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=wm_epochs, eta_min=8e-5)

    for ep in range(1, wm_epochs + 1):
        m = _train_world_model_epoch(model, wm_loader, opt_wm, device)
        sched_wm.step()
        if ep == 1 or ep % 5 == 0 or ep == wm_epochs:
            print(
                f"  WM Ep {ep:02d}/{wm_epochs} | pred={m['pred']:.4f} probe={m['probe']:.4f} "
                f"inv={m['inv']:.4f} sadl={m['sadl']:.4f} | erank={m['erank']:.1f}"
            )

    # ── Phase 2: Parallel Dyna Loop (8-worker MuJoCo Rollouts + XPU World Model & Latent Imagination) ──
    from jepa_performer.jepa.train_rl_88 import RunningMeanStd

    obs_rms = RunningMeanStd(obs_mean, obs_std, init_count=float(babble["obs"].shape[0]))
    opt_wm_adapt = torch.optim.AdamW(wm_params, lr=4.5e-4, weight_decay=1e-4)
    opt_imag = torch.optim.AdamW(model.score_intent.parameters(), lr=1.0e-3, weight_decay=1e-4)
    opt_hs = torch.optim.AdamW(model.score_intent.parameters(), lr=4.0e-4, weight_decay=1e-4)
    sched_imag = torch.optim.lr_scheduler.CosineAnnealingLR(opt_imag, T_max=n_rounds, eta_min=1.5e-4)
    sched_hs = torch.optim.lr_scheduler.CosineAnnealingLR(opt_hs, T_max=n_rounds, eta_min=1.0e-4)

    pool = ParallelRolloutPool(cfg, num_workers=num_workers)
    rollout_history: list[dict[str, np.ndarray]] = []
    history: list[dict[str, Any]] = []

    try:
        for r in range(1, n_rounds + 1):
            t_r = time.perf_counter()
            stage_prog = (r - 1.0) / max(1.0, float(n_rounds - 1))
            noise_std = 0.28 if r == 1 else max(0.03, 0.14 * (1.0 - stage_prog) + 0.03)

            obs_mean = obs_rms.mean32
            obs_std = obs_rms.std32
            roll_data, r_stats = pool.collect(
                model, obs_mean, obs_std,
                n_episodes=episodes_per_round, noise_std=noise_std,
                stage_progress=stage_prog, seed=seed + 1000 * r,
            )
            t_roll = time.perf_counter() - t_r
            rollout_history.append(roll_data)
            obs_rms.update(roll_data["obs"])
            obs_mean = obs_rms.mean32
            obs_std = obs_rms.std32

            t_tr = time.perf_counter()
            wm_keep = [babble] + rollout_history[-4:]
            wm_adapt_ds = _build_wm_sequences(wm_keep, obs_mean, obs_std, cfg.pred_horizon)
            wm_adapt_loader = DataLoader(wm_adapt_ds, batch_size=384, shuffle=True, drop_last=True)
            wm_m: dict[str, float] = {}
            for _ in range(4):
                wm_m = _train_world_model_epoch(model, wm_adapt_loader, opt_wm_adapt, device)

            # E1b: Run Hindsight L_intent alignment FIRST (anchors G_omega to the physical manifold),
            # THEN run Differentiable Latent Imagination (so target-score optimization isn't overwritten!).
            hs_m = {"hs_act": 0.0, "hs_intent": 0.0, "hs_cos": 0.0}
            if hindsight_epochs > 0:
                hs_ds = _build_hindsight_dataset(rollout_history[-3:], obs_mean, obs_std)
                hs_loader = DataLoader(hs_ds, batch_size=384, shuffle=True, drop_last=True)
                for _ in range(hindsight_epochs):
                    hs_m = _train_hindsight_epoch(model, hs_loader, opt_hs, device)
                sched_hs.step()

            imag_ds = _build_imagination_dataset(rollout_history[-3:], obs_mean, obs_std, cfg.pred_horizon)
            imag_loader = DataLoader(imag_ds, batch_size=384, shuffle=True, drop_last=True)
            imag_m: dict[str, float] = {}
            for _ in range(imag_epochs):
                imag_m = _train_imagination_epoch(
                    model, imag_loader, opt_imag, device, onset_lead_steps=onset_lead_steps
                )
            sched_imag.step()
            t_train = time.perf_counter() - t_tr

            elapsed = time.perf_counter() - t_start
            row = {
                "round": r,
                "stage_progress": round(stage_prog, 2),
                "rollout_f1": round(r_stats["rollout_f1"], 4),
                "rollout_dur": round(r_stats["rollout_dur"], 4),
                "rollout_wrist_mm": round(r_stats["rollout_wrist_mm"], 1),
                "wm_pred": round(wm_m["pred"], 4),
                "wm_probe": round(wm_m["probe"], 4),
                "inv_loss": round(wm_m["inv"], 4),
                "imag_hit": round(imag_m["imag_hit"], 4),
                "imag_wrong": round(imag_m["imag_wrong"], 4),
                "hs_act": round(hs_m["hs_act"], 4),
                "hs_intent": round(hs_m["hs_intent"], 4),
                "hs_cos": round(hs_m["hs_cos"], 3),
                "erank": round(wm_m["erank"], 1),
                "roll_sec": round(t_roll, 1),
                "train_sec": round(t_train, 1),
                "elapsed_sec": round(elapsed, 1),
            }
            history.append(row)
            print(
                f"[Dyna {r:02d}/{n_rounds} p={stage_prog:.2f}] roll={t_roll:4.1f}s tr={t_train:4.1f}s | "
                f"F1={r_stats['rollout_f1']:.3f} dur={r_stats['rollout_dur']*100:4.1f}% "
                f"w={r_stats['rollout_wrist_mm']:5.1f}mm | "
                f"pred={wm_m['pred']:.4f} inv={wm_m['inv']:.4f} | "
                f"hs(a={hs_m['hs_act']:.3f},cos={hs_m['hs_cos']:.2f}) | "
                f"imag(h={imag_m['imag_hit']:.3f},w={imag_m['imag_wrong']:.3f}) erank={wm_m['erank']:.1f}"
            )
    finally:
        pool.close()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "piano_88key_jepa_rl.pt"
    hist_path = out_path / "training_history_88key.json"

    elapsed = time.perf_counter() - t_start
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "arch": arch_tag,
            "hand_type": hand_type,
            "cfg": cfg.__dict__,
            "model_state": cpu_state,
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
                "arch": arch_tag,
                "hand_type": hand_type,
                "device": dev_name,
                "n_params": n_params,
                "train_seconds": round(elapsed, 2),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved 22-DoF ({hand_type}, {arch_tag}) INTACT-Zero v4 model -> {ckpt_path} in {elapsed:.1f}s")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand-type", type=str, default="bio22", choices=["bio22", "shadow22"])
    parser.add_argument("--arch", type=str, default="mlp", choices=["mlp", "token", "token_v2"])
    parser.add_argument("--babble-episodes", type=int, default=128)
    parser.add_argument("--wm-epochs", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--episodes-per-round", type=int, default=40)
    parser.add_argument("--imag-epochs", type=int, default=10)
    parser.add_argument("--hindsight-epochs", type=int, default=2)
    parser.add_argument("--onset-lead-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train_intact_zero_88(
        hand_type=args.hand_type,
        encoder_arch=args.arch,
        babble_episodes=args.babble_episodes,
        wm_epochs=args.wm_epochs,
        n_rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        imag_epochs=args.imag_epochs,
        hindsight_epochs=args.hindsight_epochs,
        onset_lead_steps=args.onset_lead_steps,
        num_workers=args.workers,
    )
