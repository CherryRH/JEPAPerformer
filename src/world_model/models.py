"""Embodied JEPA World Models: Monolithic MLP baseline and Factorized Self/Instrument Token JEPA."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from src.contracts.types import ObsLayout
from src.world_model.config import WMArchConfig


class BaseEmbodiedWorldModel(nn.Module, ABC):
    """Unified interface for all embodied hand world models evaluated by eval/world_model_eval.py."""

    @abstractmethod
    def encode(self, obs_norm: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def encode_target(self, obs_norm: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def predict_step(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def rollout(self, z0: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Open-loop multi-step rollout: z0 (B, ...), act_seq (B, H, act_dim) -> (B, H, ...)."""
        z = z0
        preds: list[torch.Tensor] = []
        for h in range(act_seq.shape[1]):
            z = self.predict_step(z, act_seq[:, h])
            preds.append(z)
        return torch.stack(preds, dim=1)

    @abstractmethod
    def predict_probes(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def pool_latent(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def update_target_encoder(self, tau: float) -> None:
        for p_online, p_target in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_target.data.mul_(tau).add_(p_online.data, alpha=1.0 - tau)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for _ in range(max(1, n_layers - 1)):
        layers.extend([nn.Linear(cur, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()])
        cur = hidden_dim
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class MonolithicMLPJEPA(BaseEmbodiedWorldModel):
    """Monolithic vector latent world model with residual MLP transition dynamics."""

    def __init__(self, arch_cfg: WMArchConfig, layout: ObsLayout, act_dim: int, local_keys: int) -> None:
        super().__init__()
        self.layout = layout
        self.local_keys = local_keys
        d = arch_cfg.latent_dim
        h = arch_cfg.hidden_dim

        self.encoder = nn.Sequential(
            _build_mlp(layout.obs_dim, h, d, arch_cfg.enc_layers),
            nn.LayerNorm(d),
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.pred_net = _build_mlp(d + act_dim, h, d, arch_cfg.pred_layers)
        self.pred_norm = nn.LayerNorm(d)

        self.depth_head = nn.Linear(d, local_keys)
        self.key_vel_head = nn.Linear(d, local_keys)
        self.strike_vel_head = nn.Linear(d, local_keys)
        self.tip_pos_head = nn.Linear(d, 15)
        self.force_head = nn.Linear(d, 5)

    def encode(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs_norm)

    def encode_target(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(obs_norm)

    def predict_step(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        dz = self.pred_net(torch.cat([z, act], dim=-1))
        return self.pred_norm(z + dz)

    def predict_probes(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        lead = z.shape[:-1]
        return {
            "local_depths": torch.sigmoid(self.depth_head(z)),
            "local_key_vels": self.key_vel_head(z),
            "local_strike_vel": torch.sigmoid(self.strike_vel_head(z)),
            "tip_pos_rel": self.tip_pos_head(z).view(*lead, 5, 3),
            "forces_norm": torch.sigmoid(self.force_head(z)),
        }

    def pool_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z


class _PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_bias, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class _FactorizedEntityEncoder(nn.Module):
    """Factorize raw Markov obs into instrument-agnostic Self-Body tokens + Local Instrument Field tokens."""

    def __init__(
        self,
        layout: ObsLayout,
        local_keys: int,
        d_token: int,
        n_heads: int,
        n_layers: int,
        ffn_mult: int,
        dropout: float,
        use_geom_bias: bool = False,
        white_pitch_m: float = 0.0236,
        geom_scale_m: float = 0.05,
        key_rel_x_scale_m: float = 0.1652,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.local_keys = local_keys
        self.n_tokens = 1 + 5 + local_keys
        self.n_heads = n_heads
        self.use_geom_bias = bool(use_geom_bias)
        self.white_pitch_m = float(white_pitch_m)
        self.geom_scale_m = float(geom_scale_m)
        self.key_rel_x_scale_m = float(key_rel_x_scale_m)

        # Self-Body: Wrist (5 q + 5 v + 5 prev_act = 15D)
        self.wrist_proj = nn.Sequential(nn.Linear(15, d_token), nn.LayerNorm(d_token), nn.SiLU(), nn.Linear(d_token, d_token))

        # Self-Body: Shared Finger Physics Encoder (kinematics projected to 16D + universal 5D tip/tactile state)
        self.thumb_kin_proj = nn.Linear(15, 16)
        self.finger4_kin_proj = nn.Linear(9, 16)
        self.finger_shared = nn.Sequential(nn.Linear(21, d_token), nn.LayerNorm(d_token), nn.SiLU(), nn.Linear(d_token, d_token))

        # Keyboard Contact-Element Field: per-key [key_x_rel, is_black, depth, key_vel, pressed] -> 5D
        self.key_shared = nn.Sequential(nn.Linear(5, d_token), nn.LayerNorm(d_token), nn.SiLU(), nn.Linear(d_token, d_token))

        if self.use_geom_bias:
            self.register_buffer("obs_mean", torch.zeros(layout.obs_dim, dtype=torch.float32))
            self.register_buffer("obs_std", torch.ones(layout.obs_dim, dtype=torch.float32))
            # Finger <-> Key exact 3D geometric spatial spotlight (6D -> n_heads)
            self.fk_bias_mlp = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, n_heads))
            self.kf_bias_mlp = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, n_heads))
            # Finger <-> Finger pairwise 3D relative offset (4D -> n_heads)
            self.ff_bias_mlp = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, n_heads))

        self.token_pos_emb = nn.Parameter(torch.randn(1, self.n_tokens, d_token) * 0.02)
        self.blocks = nn.ModuleList([_PreLNTransformerBlock(d_token, n_heads, ffn_mult, dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_token)

    def _build_geom_bias(self, x_norm: torch.Tensor) -> torch.Tensor:
        bsz = x_norm.shape[0]
        lo = self.layout
        x_phys = x_norm * self.obs_std.unsqueeze(0) + self.obs_mean.unsqueeze(0)
        tip_x = x_phys[:, lo.tip_x_rel]                                    # (B, 5) meters
        tip_y = x_phys[:, lo.tip_y_rel]                                    # (B, 5) meters
        tip_z = x_phys[:, lo.tip_heights]                                  # (B, 5) meters
        key_x = x_phys[:, lo.local_key_x_rel] * self.key_rel_x_scale_m     # (B, K) meters
        key_blk = x_phys[:, lo.local_key_is_black]                         # (B, K) {0, 1}

        dx_pitch = (tip_x.unsqueeze(2) - key_x.unsqueeze(1)) / self.white_pitch_m  # (B, 5, K)
        abs_dx = dx_pitch.abs()
        prox_x = torch.exp(-0.5 * (dx_pitch / 0.55).pow(2))
        blk_e = key_blk.unsqueeze(1).expand(bsz, 5, self.local_keys)
        ty_e = (tip_y / self.geom_scale_m).unsqueeze(2).expand(bsz, 5, self.local_keys)
        tz_e = (tip_z / self.geom_scale_m).unsqueeze(2).expand(bsz, 5, self.local_keys)
        fk_feat = torch.stack([dx_pitch, abs_dx, prox_x, blk_e, ty_e, tz_e], dim=-1)  # (B, 5, K, 6)

        fk_b = self.fk_bias_mlp(fk_feat).permute(0, 3, 1, 2)  # (B, H, 5, K)
        kf_b = self.kf_bias_mlp(fk_feat).permute(0, 3, 2, 1)  # (B, H, K, 5)

        dx_ff = (tip_x.unsqueeze(2) - tip_x.unsqueeze(1)) / self.white_pitch_m
        dy_ff = (tip_y.unsqueeze(2) - tip_y.unsqueeze(1)) / self.geom_scale_m
        dz_ff = (tip_z.unsqueeze(2) - tip_z.unsqueeze(1)) / self.geom_scale_m
        ff_feat = torch.stack([dx_ff, dx_ff.abs(), dy_ff, dz_ff], dim=-1)  # (B, 5, 5, 4)
        ff_b = self.ff_bias_mlp(ff_feat).permute(0, 3, 1, 2)  # (B, H, 5, 5)

        bias = torch.zeros(bsz, self.n_heads, self.n_tokens, self.n_tokens, device=x_norm.device, dtype=x_norm.dtype)
        bias[:, :, 1:6, 6:] = fk_b
        bias[:, :, 6:, 1:6] = kf_b
        bias[:, :, 1:6, 1:6] = ff_b
        return bias.reshape(bsz * self.n_heads, self.n_tokens, self.n_tokens)

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        lead = obs_norm.shape[:-1]
        x = obs_norm.reshape(-1, obs_norm.shape[-1])
        bsz = x.shape[0]
        lo = self.layout

        # 1. Wrist token: (B, 1, d_token)
        wq = x[:, lo.wrist_q]
        wv = x[:, lo.wrist_v]
        wa = x[:, lo.prev_act_norm][:, :5]
        t_wrist = self.wrist_proj(torch.cat([wq, wv, wa], dim=-1)).unsqueeze(1)

        # 2. Five finger tokens: (B, 5, d_token)
        fq = x[:, lo.finger_q]
        fv = x[:, lo.finger_v]
        fa = x[:, lo.prev_act_norm][:, 5:]
        tip_h = x[:, lo.tip_heights]
        tip_x = x[:, lo.tip_x_rel]
        tip_y = x[:, lo.tip_y_rel]
        tip_vz = x[:, lo.tip_z_vels]
        forces = x[:, lo.forces_norm]

        # Thumb (5 DoF)
        th_kin = self.thumb_kin_proj(torch.cat([fq[:, :5], fv[:, :5], fa[:, :5]], dim=-1))
        # Fingers 1..4 (4 x 3 DoF)
        f4_q = fq[:, 5:].view(bsz, 4, 3)
        f4_v = fv[:, 5:].view(bsz, 4, 3)
        f4_a = fa[:, 5:].view(bsz, 4, 3)
        f4_kin = self.finger4_kin_proj(torch.cat([f4_q, f4_v, f4_a], dim=-1))  # (B, 4, 16)
        all_kin = torch.cat([th_kin.unsqueeze(1), f4_kin], dim=1)  # (B, 5, 16)

        tip_state = torch.stack([tip_x, tip_y, tip_h, tip_vz, forces], dim=-1)  # (B, 5, 5)
        t_fingers = self.finger_shared(torch.cat([all_kin, tip_state], dim=-1))  # (B, 5, d_token)

        # 3. Local keyboard contact-element tokens: (B, local_keys, d_token)
        kx_rel = x[:, lo.local_key_x_rel]
        k_blk = x[:, lo.local_key_is_black]
        kd = x[:, lo.local_depths]
        kv = x[:, lo.local_key_vels]
        kp = x[:, lo.local_pressed]
        key_feats = torch.stack([kx_rel, k_blk, kd, kv, kp], dim=-1)
        t_keys = self.key_shared(key_feats)

        attn_bias = self._build_geom_bias(x) if self.use_geom_bias else None
        tokens = torch.cat([t_wrist, t_fingers, t_keys], dim=1) + self.token_pos_emb
        for blk in self.blocks:
            tokens = blk(tokens, attn_bias=attn_bias)
        tokens = self.out_norm(tokens)
        return tokens.view(*lead, self.n_tokens, -1)


class FactorizedTokenJEPA(BaseEmbodiedWorldModel):
    """Factorized self-body (wrist + 5 fingers) x instrument contact field Token JEPA world model."""

    def __init__(self, arch_cfg: WMArchConfig, layout: ObsLayout, act_dim: int, local_keys: int) -> None:
        super().__init__()
        self.layout = layout
        self.local_keys = local_keys
        self.d_token = arch_cfg.d_token
        self.n_heads = arch_cfg.n_heads
        self.use_geom_bias = bool(arch_cfg.use_geom_bias)
        self.use_wrist_broadcast = bool(arch_cfg.use_wrist_broadcast)
        self.white_pitch_m = float(arch_cfg.white_pitch_m)
        self.geom_scale_m = float(arch_cfg.geom_scale_m)

        self.encoder = _FactorizedEntityEncoder(
            layout=layout,
            local_keys=local_keys,
            d_token=arch_cfg.d_token,
            n_heads=arch_cfg.n_heads,
            n_layers=arch_cfg.enc_layers,
            ffn_mult=arch_cfg.ffn_mult,
            dropout=arch_cfg.dropout,
            use_geom_bias=arch_cfg.use_geom_bias,
            white_pitch_m=arch_cfg.white_pitch_m,
            geom_scale_m=arch_cfg.geom_scale_m,
            key_rel_x_scale_m=arch_cfg.key_rel_x_scale_m,
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Factorized action injection into corresponding physical body tokens
        self.act_wrist_proj = nn.Linear(5, arch_cfg.d_token)
        self.act_thumb_proj = nn.Linear(5, arch_cfg.d_token)
        self.act_finger4_proj = nn.Linear(3, arch_cfg.d_token)
        self.act_wrist_to_keys = nn.Linear(5, arch_cfg.d_token) if self.use_wrist_broadcast else None
        self.pred_ff_bias_mlp = (
            nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, arch_cfg.n_heads))
            if self.use_geom_bias
            else None
        )

        self.pred_blocks = nn.ModuleList(
            [_PreLNTransformerBlock(arch_cfg.d_token, arch_cfg.n_heads, arch_cfg.ffn_mult, arch_cfg.dropout) for _ in range(arch_cfg.pred_layers)]
        )
        self.pred_norm = nn.LayerNorm(arch_cfg.d_token)

        # Entity-aligned physical, proprioceptive, and optional acoustic event probe heads
        def _make_probe(out_dim: int) -> nn.Module:
            if arch_cfg.use_mlp_probes:
                return nn.Sequential(
                    nn.LayerNorm(arch_cfg.d_token),
                    nn.Linear(arch_cfg.d_token, arch_cfg.d_token),
                    nn.SiLU(),
                    nn.Linear(arch_cfg.d_token, out_dim),
                )
            return nn.Linear(arch_cfg.d_token, out_dim)

        self.tip_pos_head = _make_probe(3)
        self.force_head = _make_probe(1)
        self.key_probe_head = _make_probe(3)  # depth, key_vel, strike_vel
        self.predict_acoustic_events = bool(arch_cfg.predict_acoustic_events)
        self.acoustic_probe_head = _make_probe(2) if self.predict_acoustic_events else None

    @torch.no_grad()
    def set_obs_norm(self, obs_mean: object, obs_std: object) -> None:
        if not self.use_geom_bias:
            return
        m = torch.as_tensor(obs_mean, dtype=torch.float32, device=self.encoder.obs_mean.device)
        s = torch.as_tensor(obs_std, dtype=torch.float32, device=self.encoder.obs_std.device)
        self.encoder.obs_mean.copy_(m)
        self.encoder.obs_std.copy_(s)
        self.target_encoder.obs_mean.copy_(m)
        self.target_encoder.obs_std.copy_(s)

    def encode(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs_norm)

    def encode_target(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(obs_norm)

    def predict_step(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        # z: (B, 1 + 5 + local_keys, d_token), act: (B, 22)
        bsz = z.shape[0]
        a_wrist = self.act_wrist_proj(act[:, :5]).unsqueeze(1)
        a_thumb = self.act_thumb_proj(act[:, 5:10]).unsqueeze(1)
        a_f4 = self.act_finger4_proj(act[:, 10:].view(bsz, 4, 3))
        if self.act_wrist_to_keys is not None:
            a_keys = self.act_wrist_to_keys(act[:, :5]).unsqueeze(1).expand(bsz, self.local_keys, self.d_token)
        else:
            a_keys = torch.zeros(bsz, self.local_keys, self.d_token, device=z.device, dtype=z.dtype)
        act_tokens = torch.cat([a_wrist, a_thumb, a_f4, a_keys], dim=1)

        pred_bias = None
        if self.pred_ff_bias_mlp is not None:
            tip_est = self.tip_pos_head(z[:, 1:6])  # (B, 5, 3)
            dx_ff = (tip_est[:, :, 0:1] - tip_est[:, None, :, 0]) / self.white_pitch_m
            dy_ff = (tip_est[:, :, 1:2] - tip_est[:, None, :, 1]) / self.geom_scale_m
            dz_ff = (tip_est[:, :, 2:3] - tip_est[:, None, :, 2]) / self.geom_scale_m
            ff_feat = torch.stack([dx_ff, dx_ff.abs(), dy_ff, dz_ff], dim=-1)
            ff_b = self.pred_ff_bias_mlp(ff_feat).permute(0, 3, 1, 2)
            n_tok = z.shape[1]
            pb = torch.zeros(bsz, self.n_heads, n_tok, n_tok, device=z.device, dtype=z.dtype)
            pb[:, :, 1:6, 1:6] = ff_b
            pred_bias = pb.reshape(bsz * self.n_heads, n_tok, n_tok)

        h = z + act_tokens
        for blk in self.pred_blocks:
            h = blk(h, attn_bias=pred_bias)
        return self.pred_norm(h)

    def predict_probes(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        z_fingers = z[..., 1:6, :]
        z_keys = z[..., 6:, :]

        tip_pos = self.tip_pos_head(z_fingers)
        forces = torch.sigmoid(self.force_head(z_fingers)).squeeze(-1)
        key_out = self.key_probe_head(z_keys)

        out = {
            "local_depths": torch.sigmoid(key_out[..., 0]),
            "local_key_vels": key_out[..., 1],
            "local_strike_vel": torch.sigmoid(key_out[..., 2]),
            "tip_pos_rel": tip_pos,
            "forces_norm": forces,
        }
        if self.acoustic_probe_head is not None:
            ac_out = self.acoustic_probe_head(z_keys)
            out["local_onset_logits"] = ac_out[..., 0]
            out["local_onset_prob"] = torch.sigmoid(ac_out[..., 0])
            out["local_ringing_logits"] = ac_out[..., 1]
            out["local_ringing_prob"] = torch.sigmoid(ac_out[..., 1])
        return out

    def pool_latent(self, z: torch.Tensor) -> torch.Tensor:
        z_wrist = z[..., 0, :]
        z_fingers_mean = z[..., 1:6, :].mean(dim=-2)
        z_keys_mean = z[..., 6:, :].mean(dim=-2)
        return torch.cat([z_wrist, z_fingers_mean, z_keys_mean], dim=-1)


def build_world_model(arch_cfg: WMArchConfig, layout: ObsLayout, act_dim: int, local_keys: int) -> BaseEmbodiedWorldModel:
    if arch_cfg.arch == "mlp":
        return MonolithicMLPJEPA(arch_cfg, layout, act_dim, local_keys)
    if arch_cfg.arch == "token":
        return FactorizedTokenJEPA(arch_cfg, layout, act_dim, local_keys)
    raise ValueError(f"Unknown world model arch={arch_cfg.arch!r}; expected 'mlp' or 'token'.")
