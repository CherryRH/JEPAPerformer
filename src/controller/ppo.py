"""Stage C Real-Physics Listening-First Recurrent PPO fine-tuner for JEPA-pretrained controllers."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from eval.primitive_eval import evaluate_controller, load_primitive_eval_config
from eval.song_eval import evaluate_controller_on_songs, load_song_eval_config
from src.contracts import GOAL_FEATURE_DIM
from src.controller.config import PolicyArchConfig
from src.controller.policy import GoalConditionedTokenController
from src.data.midi_corpus import DualHandCorpus, load_midi_corpus_config
from src.env import Piano88Bio22Env, get_rest_normalized_action, load_env_config
from src.listening import (
    PRIVILEGED_CRITIC_DIM,
    HoldNoteJudge,
    ObsAcousticTracker,
    compute_listening_reward,
    load_listening_reward_config,
)
from src.world_model.config import load_world_model_config
from src.world_model.models import build_world_model
from src.world_model.train import select_device


@dataclass(frozen=True)
class PPOConfig:
    exp_name: str
    env_config_path: str
    wm_config_path: str
    init_checkpoint_path: str
    corpus_config_path: str
    eval_config_path: str
    song_eval_config_path: str
    listening_reward_config_path: str
    checkpoint_dir: str
    seed: int
    iterations: int
    episodes_per_iter: int
    episode_duration_sec: float
    workers: int
    reset_wrist_jitter_m: float
    init_action_std: float
    end_action_std: float
    std_schedule: str
    min_action_std: float
    max_action_std: float
    gamma: float
    gae_lambda: float
    reward_scale: float
    clip_eps: float
    vf_clip_eps: float
    ppo_epochs: int
    chunk_len: int
    batch_chunks: int
    policy_lr: float
    value_lr: float
    lr_min_ratio: float
    entropy_coef: float
    value_coef: float
    kl_to_ref_coef: float
    target_kl: float
    grad_clip_norm: float
    value_warmup_iters: int
    actor_warmup_iters: int
    value_hidden_dim: int
    value_goal_embed_dim: int
    use_asymmetric_critic: bool
    priv_embed_dim: int
    unfreeze_wm_encoder: bool
    wm_encoder_lr: float
    disable_heard_sound: bool
    eval_every_iters: int
    select_best_checkpoint: bool
    best_eval_song_weight: float
    run_primitive_eval: bool
    policy_arch: PolicyArchConfig | None = None
    source_path: str = ""


def load_ppo_config(path: str | Path) -> PPOConfig:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    r = raw["rollout"]
    o = raw["ppo"]
    e = raw["eval"]
    pol_arch: PolicyArchConfig | None = None
    if "policy" in raw and raw["policy"] is not None:
        pm = raw["policy"]
        pol_arch = PolicyArchConfig(
            goal_dim=int(pm["goal_dim"]),
            d_model=int(pm["d_model"]),
            n_heads=int(pm["n_heads"]),
            n_layers=int(pm["n_layers"]),
            ffn_mult=int(pm["ffn_mult"]),
            dropout=float(pm["dropout"]),
            use_gru=bool(pm.get("use_gru", True)),
            independent_finger_heads=bool(pm.get("independent_finger_heads", True)),
            history_warmup_steps=int(pm.get("history_warmup_steps", 4)),
            use_pairwise_geom=bool(pm.get("use_pairwise_geom", True)),
            geom_edge_dim=int(pm.get("geom_edge_dim", 6)),
            use_heard_sound=bool(pm.get("use_heard_sound", True)),
        )
    return PPOConfig(
        exp_name=str(raw["exp_name"]),
        env_config_path=str(raw["env_config_path"]),
        wm_config_path=str(raw["wm_config_path"]),
        init_checkpoint_path=str(raw["init_checkpoint_path"]),
        corpus_config_path=str(raw["corpus_config_path"]),
        eval_config_path=str(raw["eval_config_path"]),
        song_eval_config_path=str(raw["song_eval_config_path"]),
        listening_reward_config_path=str(raw["listening_reward_config_path"]),
        checkpoint_dir=str(raw["checkpoint_dir"]),
        seed=int(r["seed"]),
        iterations=int(r["iterations"]),
        episodes_per_iter=int(r["episodes_per_iter"]),
        episode_duration_sec=float(r["episode_duration_sec"]),
        workers=int(r["workers"]),
        reset_wrist_jitter_m=float(r["reset_wrist_jitter_m"]),
        init_action_std=float(o["init_action_std"]),
        end_action_std=float(o.get("end_action_std", o["init_action_std"])),
        std_schedule=str(o.get("std_schedule", "learned")),
        min_action_std=float(o["min_action_std"]),
        max_action_std=float(o["max_action_std"]),
        gamma=float(o["gamma"]),
        gae_lambda=float(o["gae_lambda"]),
        reward_scale=float(o.get("reward_scale", 1.0)),
        clip_eps=float(o["clip_eps"]),
        vf_clip_eps=float(o["vf_clip_eps"]),
        ppo_epochs=int(o["ppo_epochs"]),
        chunk_len=int(o["chunk_len"]),
        batch_chunks=int(o["batch_chunks"]),
        policy_lr=float(o["policy_lr"]),
        value_lr=float(o["value_lr"]),
        lr_min_ratio=float(o["lr_min_ratio"]),
        entropy_coef=float(o["entropy_coef"]),
        value_coef=float(o["value_coef"]),
        kl_to_ref_coef=float(o["kl_to_ref_coef"]),
        target_kl=float(o["target_kl"]),
        grad_clip_norm=float(o["grad_clip_norm"]),
        value_warmup_iters=int(o["value_warmup_iters"]),
        actor_warmup_iters=int(o.get("actor_warmup_iters", 0)),
        value_hidden_dim=int(o["value_hidden_dim"]),
        value_goal_embed_dim=int(o["value_goal_embed_dim"]),
        use_asymmetric_critic=bool(o.get("use_asymmetric_critic", False)),
        priv_embed_dim=int(o.get("priv_embed_dim", 64)),
        unfreeze_wm_encoder=bool(o.get("unfreeze_wm_encoder", False)),
        wm_encoder_lr=float(o.get("wm_encoder_lr", 0.000015)),
        disable_heard_sound=bool(o.get("disable_heard_sound", False)),
        eval_every_iters=int(e["eval_every_iters"]),
        select_best_checkpoint=bool(e["select_best_checkpoint"]),
        best_eval_song_weight=float(e["best_eval_song_weight"]),
        run_primitive_eval=bool(e["run_primitive_eval"]),
        policy_arch=pol_arch,
        source_path=str(p.as_posix()),
    )


class ListeningValueNet(nn.Module):
    """State value estimator V(Z, G, H[, priv]) operating on frozen JEPA tokens + optional privileged state."""

    def __init__(
        self,
        d_token: int,
        goal_dim: int,
        hidden_dim: int,
        goal_embed_dim: int,
        use_heard_sound: bool = True,
        priv_dim: int = 0,
        priv_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.use_heard_sound = use_heard_sound
        self.priv_dim = int(priv_dim)
        self.goal_proj = nn.Sequential(
            nn.Linear(goal_dim, goal_embed_dim),
            nn.LayerNorm(goal_embed_dim),
            nn.GELU(),
        )
        self.heard_proj = (
            nn.Sequential(
                nn.Linear(goal_dim, goal_embed_dim),
                nn.LayerNorm(goal_embed_dim),
                nn.GELU(),
            )
            if use_heard_sound
            else None
        )
        self.priv_proj = (
            nn.Sequential(
                nn.Linear(self.priv_dim, priv_embed_dim),
                nn.LayerNorm(priv_embed_dim),
                nn.GELU(),
            )
            if self.priv_dim > 0
            else None
        )
        in_dim = (
            8 * d_token
            + goal_embed_dim * (2 if use_heard_sound else 1)
            + (priv_embed_dim if self.priv_dim > 0 else 0)
        )
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _pool_events(self, proj: nn.Module, seq: torch.Tensor) -> torch.Tensor:
        valid = seq[:, :, -1:].clamp(0.0, 1.0)
        emb = proj(seq) * valid
        return emb.sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def forward(
        self,
        z_seq: torch.Tensor,
        goal_horizon: torch.Tensor,
        heard_sound: torch.Tensor | None = None,
        priv_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_body = z_seq[:, :6].reshape(z_seq.shape[0], -1)
        if z_seq.shape[1] > 6:
            z_keys_mean = z_seq[:, 6:].mean(dim=1)
            z_keys_max = z_seq[:, 6:].amax(dim=1)
        else:
            z_keys_mean = torch.zeros_like(z_seq[:, 0])
            z_keys_max = torch.zeros_like(z_seq[:, 0])
        g_pool = self._pool_events(self.goal_proj, goal_horizon)
        parts = [z_body, z_keys_mean, z_keys_max, g_pool]
        if self.use_heard_sound and self.heard_proj is not None:
            h_in = heard_sound if heard_sound is not None else torch.zeros_like(goal_horizon)
            parts.append(self._pool_events(self.heard_proj, h_in))
        if self.priv_dim > 0 and self.priv_proj is not None:
            p_in = (
                priv_feat
                if priv_feat is not None
                else torch.zeros(z_seq.shape[0], self.priv_dim, device=z_seq.device, dtype=z_seq.dtype)
            )
            parts.append(self.priv_proj(p_in))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


class StochasticPolicyActor(nn.Module):
    """Wraps GoalConditionedTokenController with diagonal Gaussian exploration noise."""

    def __init__(
        self,
        policy: GoalConditionedTokenController,
        init_std: float,
        min_std: float,
        max_std: float,
        act_dim: int = 22,
        trainable_std: bool = True,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.log_min = math.log(max(min_std, 1e-4))
        self.log_max = math.log(max(max_std, min_std + 1e-4))
        self.log_std = nn.Parameter(
            torch.full((act_dim,), math.log(init_std), dtype=torch.float32),
            requires_grad=bool(trainable_std),
        )

    @torch.no_grad()
    def set_std(self, std_val: float) -> None:
        clamped = math.log(max(1e-4, float(std_val)))
        clamped = max(self.log_min, min(self.log_max, clamped))
        self.log_std.data.fill_(clamped)

    def get_std(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_std, self.log_min, self.log_max))

    def evaluate_chunk(
        self,
        z_chunk: torch.Tensor,        # (B, L, 6, d_token)
        goal_chunk: torch.Tensor,     # (B, L, E, 7)
        heard_chunk: torch.Tensor,    # (B, L, E, 7)
        tip_x_chunk: torch.Tensor,    # (B, L, 5)
        h0: torch.Tensor,             # (B, 6, d_model)
        act_sample: torch.Tensor,     # (B, L, 22)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll GRU policy over contiguous chunk and return (logp, entropy, mu) of shapes (B, L), (B, L), (B, L, 22)."""
        bsz, length = z_chunk.shape[:2]
        hidden = h0 if self.policy.use_gru else None
        mus: list[torch.Tensor] = []
        for t in range(length):
            tx_t = tip_x_chunk[:, t] if self.policy.use_pairwise_geom else None
            hs_t = heard_chunk[:, t] if self.policy.use_heard_sound else None
            mu_t, hidden = self.policy.forward_with_state(
                z_chunk[:, t], goal_chunk[:, t], hidden, tip_x_norm=tx_t, heard_sound=hs_t
            )
            mus.append(mu_t)
        mu = torch.stack(mus, dim=1)  # (B, L, 22)
        std = self.get_std().view(1, 1, -1)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(act_sample).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return logp, entropy, mu


def compute_gae(
    rewards: np.ndarray,   # (N_ep, T)
    values: np.ndarray,    # (N_ep, T + 1)
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) and value targets per episode."""
    n_ep, t_len = rewards.shape
    adv = np.zeros((n_ep, t_len), dtype=np.float32)
    last_gae = np.zeros(n_ep, dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        delta = rewards[:, t] + gamma * values[:, t + 1] - values[:, t]
        last_gae = delta + gamma * gae_lambda * last_gae
        adv[:, t] = last_gae
    returns = adv + values[:, :t_len]
    return adv, returns


# Persistent worker state for zero-overhead MuJoCo parallel rollouts
_WORKER_STATE: dict[str, Any] = {}


def _init_ppo_worker(
    env_cfg_path: str,
    wm_cfg_path: str,
    corpus_cfg_path: str,
    listen_rw_cfg_path: str,
    policy_cfg_dict: dict[str, Any],
    wm_state: dict[str, Any],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
) -> None:
    torch.set_num_threads(1)
    env_cfg = load_env_config(env_cfg_path)
    wm_cfg = load_world_model_config(wm_cfg_path)
    corpus_cfg = load_midi_corpus_config(corpus_cfg_path)
    listen_rw_cfg = load_listening_reward_config(listen_rw_cfg_path)

    env = Piano88Bio22Env(cfg=env_cfg)
    corpus = DualHandCorpus(corpus_cfg)
    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    wm.load_state_dict(wm_state)
    wm.eval()
    policy = GoalConditionedTokenController(PolicyArchConfig(**policy_cfg_dict), wm_cfg.model.d_token)
    policy.eval()

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "env_cfg": env_cfg,
            "env": env,
            "corpus": corpus,
            "wm": wm,
            "policy": policy,
            "listen_rw_cfg": listen_rw_cfg,
            "rest_act_norm": get_rest_normalized_action(env_cfg),
            "obs_mean": obs_mean.astype(np.float32),
            "obs_std": obs_std.astype(np.float32),
        }
    )


def _collect_ppo_worker_chunk(args: tuple[Any, ...]) -> dict[str, Any]:
    policy_state, wm_state, action_std, seeds, ep_dur_sec, chunk_len, jitter_lim, disable_heard = args
    st = _WORKER_STATE
    env: Piano88Bio22Env = st["env"]
    env_cfg = st["env_cfg"]
    corpus: DualHandCorpus = st["corpus"]
    wm = st["wm"]
    policy: GoalConditionedTokenController = st["policy"]
    listen_rw_cfg = st["listen_rw_cfg"]
    rest_act_norm = st["rest_act_norm"]
    obs_mean = st["obs_mean"]
    obs_std = st["obs_std"]

    if wm_state is not None:
        wm.load_state_dict(wm_state)
        wm.eval()
    policy.load_state_dict(policy_state)
    policy.eval()

    n_steps = int(round(ep_dur_sec * env.control_hz))
    n_steps = (n_steps // chunk_len) * chunk_len
    n_chunks = n_steps // chunk_len
    max_ev = env_cfg.goal_horizon.max_events
    max_h_ev = env_cfg.heard_sound.max_events
    x_scale = env_cfg.goal_horizon.key_rel_x_scale_m
    d_model = policy.cfg.d_model
    std_np = np.asarray(action_std, dtype=np.float32)
    log_std_const = float(np.sum(np.log(std_np) + 0.5 * math.log(2.0 * math.pi)))

    obs_l, goal_l, heard_l, tipx_l, priv_l = [], [], [], [], []
    act_samp_l, logp_l, rew_l, h0_l = [], [], [], []
    stats_matched, stats_total, stats_extra, stats_black_fp, stats_cross_steps, stats_tot_steps = 0, 0, 0, 0, 0, 0
    stats_completed, stats_missed, stats_fc, stats_combo_sum = 0, 0, 0, 0
    stats_rsound, stats_rextra, stats_rbio = [], [], []
    use_hold_judge = bool(listen_rw_cfg.use_hold_game_judge)

    with torch.no_grad():
        for ep_seed in seeds:
            rng = np.random.default_rng(ep_seed)
            ep = corpus.sample_episode(env, rng, split="train", duration_sec=ep_dur_sec)
            jitter = float(rng.uniform(-jitter_lim, jitter_lim))
            obs = env.reset(seed=ep_seed, initial_wrist_x=ep.initial_wrist_x + jitter)
            hidden = policy.init_hidden(1, torch.device("cpu"))

            ep_obs = np.zeros((n_steps + 1, env.obs_dim), dtype=np.float32)
            ep_goal = np.zeros((n_steps + 1, max_ev, GOAL_FEATURE_DIM), dtype=np.float32)
            ep_heard = np.zeros((n_steps + 1, max_h_ev, GOAL_FEATURE_DIM), dtype=np.float32)
            ep_priv = np.zeros((n_steps + 1, PRIVILEGED_CRITIC_DIM), dtype=np.float32)
            ep_tipx = np.zeros((n_steps, 5), dtype=np.float32)
            ep_act_s = np.zeros((n_steps, env.act_dim), dtype=np.float32)
            ep_logp = np.zeros(n_steps, dtype=np.float32)
            ep_rew = np.zeros(n_steps, dtype=np.float32)
            ep_h0 = np.zeros((n_chunks, 6, d_model), dtype=np.float32)

            matched_cmds: set[int] = set()
            judge = (
                HoldNoteJudge(ep.commands, listen_rw_cfg, env.key_x, env_cfg.goal_horizon.lookahead_sec)
                if use_hold_judge
                else None
            )
            prev_raw_act = rest_act_norm.copy()
            ep_obs[0] = (obs - obs_mean) / obs_std
            if judge is not None:
                ep_priv[0] = judge.get_privileged_features(
                    float(env.data.time),
                    env.get_wrist_qpos(),
                    env.get_tip_positions(),
                    env.get_key_depths(),
                    np.zeros(env.cfg.keyboard.n_keys, dtype=np.float32),
                )

            for t in range(n_steps):
                if t % chunk_len == 0 and hidden is not None:
                    ep_h0[t // chunk_len] = hidden.squeeze(0).numpy()
                t_sec = float(env.data.time)
                wx = float(env.get_wrist_qpos()[0])
                goal = env.encode_goal_horizon(ep.commands, current_time=t_sec, wrist_x=wx)
                heard = (
                    np.zeros((max_h_ev, GOAL_FEATURE_DIM), dtype=np.float32)
                    if disable_heard
                    else env.encode_heard_sound(current_time=t_sec, wrist_x=wx)
                )
                tx_n = (obs[env.obs_layout.tip_x_rel] / x_scale).astype(np.float32)
                ep_goal[t] = goal
                ep_heard[t] = heard
                ep_tipx[t] = tx_n

                o_t = torch.from_numpy(ep_obs[t]).unsqueeze(0)
                g_t = torch.from_numpy(goal).unsqueeze(0)
                h_t = torch.from_numpy(heard).unsqueeze(0) if policy.use_heard_sound else None
                tx_t = torch.from_numpy(tx_n).unsqueeze(0) if policy.use_pairwise_geom else None
                z = wm.encode(o_t)
                mu_t, hidden = policy.forward_with_state(z, g_t, hidden, tip_x_norm=tx_t, heard_sound=h_t)
                mu_np = mu_t.squeeze(0).numpy()

                eps = rng.standard_normal(env.act_dim).astype(np.float32)
                raw_sample = mu_np + std_np * eps
                logp = -0.5 * float(np.sum(eps * eps)) - log_std_const
                exec_act = np.clip(raw_sample, -1.0, 1.0)

                prev_matched_n = judge.n_head_hits if judge is not None else len(matched_cmds)
                res = env.step_normalized(exec_act)
                if judge is not None:
                    bd = judge.step(
                        res,
                        prev_wrist_x=wx,
                        prev_time_sec=t_sec,
                        raw_act=exec_act,
                        prev_raw_act=prev_raw_act,
                        rest_act_norm=rest_act_norm,
                        is_final_step=(t == n_steps - 1),
                    )
                    ep_priv[t + 1] = judge.get_privileged_features(
                        float(res.time),
                        res.wrist_qpos,
                        res.tip_positions,
                        res.key_depths,
                        res.key_pressed,
                    )
                else:
                    bd = compute_listening_reward(
                        ep.commands,
                        matched_cmds,
                        res,
                        prev_wrist_x=wx,
                        prev_time_sec=t_sec,
                        key_x=env.key_x,
                        lookahead_sec=env_cfg.goal_horizon.lookahead_sec,
                        raw_act=exec_act,
                        prev_raw_act=prev_raw_act,
                        rest_act_norm=rest_act_norm,
                        cfg=listen_rw_cfg,
                    )
                prev_raw_act = exec_act.copy()
                obs = res.obs

                ep_obs[t + 1] = (obs - obs_mean) / obs_std
                ep_act_s[t] = raw_sample
                ep_logp[t] = logp
                ep_rew[t] = bd.total

                stats_rsound.append(bd.r_sound)
                stats_rextra.append(bd.r_extra)
                stats_rbio.append(bd.r_bio)
                stats_tot_steps += 1
                if float(np.min(np.diff(res.tip_positions[:, 0]))) < 0.0:
                    stats_cross_steps += 1
                new_onsets = [ev for ev in res.note_events if ev.type == "note_on"]
                cur_matched_n = judge.n_head_hits if judge is not None else len(matched_cmds)
                newly_matched = cur_matched_n - prev_matched_n
                unmatched_step = max(0, len(new_onsets) - newly_matched)
                stats_extra += unmatched_step
                if unmatched_step > 0:
                    stats_black_fp += sum(1 for ev in new_onsets if bool(env.key_is_black[ev.key_index]))

            t_end = float(env.data.time)
            wx_end = float(env.get_wrist_qpos()[0])
            ep_goal[n_steps] = env.encode_goal_horizon(ep.commands, current_time=t_end, wrist_x=wx_end)
            ep_heard[n_steps] = (
                np.zeros((max_h_ev, GOAL_FEATURE_DIM), dtype=np.float32)
                if disable_heard
                else env.encode_heard_sound(current_time=t_end, wrist_x=wx_end)
            )

            if judge is not None:
                stats_matched += judge.n_head_hits
                stats_completed += judge.n_completed
                stats_missed += judge.n_missed
                stats_fc += int(judge.full_combo_awarded)
                stats_combo_sum += judge.max_combo
            else:
                stats_matched += len(matched_cmds)
            stats_total += len(ep.commands)

            obs_l.append(ep_obs)
            goal_l.append(ep_goal)
            heard_l.append(ep_heard)
            priv_l.append(ep_priv)
            tipx_l.append(ep_tipx)
            act_samp_l.append(ep_act_s)
            logp_l.append(ep_logp)
            rew_l.append(ep_rew)
            h0_l.append(ep_h0)

    return {
        "obs_norm": np.stack(obs_l, axis=0),
        "goal": np.stack(goal_l, axis=0),
        "heard": np.stack(heard_l, axis=0),
        "priv": np.stack(priv_l, axis=0),
        "tip_x": np.stack(tipx_l, axis=0),
        "act_sample": np.stack(act_samp_l, axis=0),
        "old_logp": np.stack(logp_l, axis=0),
        "rewards": np.stack(rew_l, axis=0),
        "chunk_h0": np.stack(h0_l, axis=0),
        "stats": {
            "matched": stats_matched,
            "completed": stats_completed,
            "missed": stats_missed,
            "fc": stats_fc,
            "combo_sum": stats_combo_sum,
            "n_eps": len(seeds),
            "total_cmds": stats_total,
            "extra": stats_extra,
            "black_fp": stats_black_fp,
            "cross_steps": stats_cross_steps,
            "tot_steps": stats_tot_steps,
            "r_sound_sum": float(np.sum(stats_rsound)),
            "r_extra_sum": float(np.sum(stats_rextra)),
            "r_bio_sum": float(np.sum(stats_rbio)),
        },
    }


def _evaluate_policy_dual(
    wm_cpu: nn.Module,
    pol_cpu: GoalConditionedTokenController,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    env_cfg: Any,
    lo: Any,
    prim_eval_cfg: Any | None,
    song_eval_cfg: Any,
    disable_heard: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    x_scale = env_cfg.goal_horizon.key_rel_x_scale_m
    use_tracker = pol_cpu.use_heard_sound and (not disable_heard)
    prim_rep: dict[str, Any] = {}
    if prim_eval_cfg is not None:
        steps_per_ep = int(round(prim_eval_cfg.episode_duration_sec * env_cfg.simulation.control_hz))
        tracker = ObsAcousticTracker(env_cfg, lo) if use_tracker else None
        st: dict[str, Any] = {"step": 0, "hidden": None}

        @torch.no_grad()
        def _prim_act(obs_np: np.ndarray, goal_np: np.ndarray) -> np.ndarray:
            if st["step"] % steps_per_ep == 0:
                st["hidden"] = pol_cpu.init_hidden(1, torch.device("cpu"))
                if tracker is not None:
                    tracker.reset()
            on = torch.from_numpy(((obs_np - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
            gt = torch.from_numpy(goal_np.astype(np.float32)).unsqueeze(0)
            hs = torch.from_numpy(tracker.step_and_encode(obs_np)).unsqueeze(0) if tracker is not None else None
            z = wm_cpu.encode(on)
            tx = (
                torch.from_numpy((obs_np[lo.tip_x_rel] / x_scale).astype(np.float32)).unsqueeze(0)
                if pol_cpu.use_pairwise_geom
                else None
            )
            act_t, st["hidden"] = pol_cpu.forward_with_state(z, gt, st["hidden"], tip_x_norm=tx, heard_sound=hs)
            st["step"] += 1
            return act_t.squeeze(0).numpy()

        prim_rep = evaluate_controller(_prim_act, prim_eval_cfg)

    s_tracker = ObsAcousticTracker(env_cfg, lo) if use_tracker else None
    s_st: dict[str, Any] = {"hidden": None}

    def _s_reset() -> None:
        s_st["hidden"] = pol_cpu.init_hidden(1, torch.device("cpu"))
        if s_tracker is not None:
            s_tracker.reset()

    @torch.no_grad()
    def _song_act(obs_np: np.ndarray, goal_np: np.ndarray) -> np.ndarray:
        if s_st["hidden"] is None:
            s_st["hidden"] = pol_cpu.init_hidden(1, torch.device("cpu"))
        on = torch.from_numpy(((obs_np - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
        gt = torch.from_numpy(goal_np.astype(np.float32)).unsqueeze(0)
        hs = torch.from_numpy(s_tracker.step_and_encode(obs_np)).unsqueeze(0) if s_tracker is not None else None
        z = wm_cpu.encode(on)
        tx = (
            torch.from_numpy((obs_np[lo.tip_x_rel] / x_scale).astype(np.float32)).unsqueeze(0)
            if pol_cpu.use_pairwise_geom
            else None
        )
        act_t, s_st["hidden"] = pol_cpu.forward_with_state(z, gt, s_st["hidden"], tip_x_norm=tx, heard_sound=hs)
        return act_t.squeeze(0).numpy()

    song_rep = evaluate_controller_on_songs(_song_act, song_eval_cfg, on_episode_reset=_s_reset)
    return prim_rep, song_rep


def train_ppo(cfg: PPOConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = select_device()

    env_cfg = load_env_config(cfg.env_config_path)
    wm_cfg = load_world_model_config(cfg.wm_config_path)
    song_eval_cfg = load_song_eval_config(cfg.song_eval_config_path)
    prim_eval_cfg = load_primitive_eval_config(cfg.eval_config_path) if cfg.run_primitive_eval else None

    env = Piano88Bio22Env(cfg=env_cfg)
    ckpt = torch.load(cfg.init_checkpoint_path, map_location="cpu", weights_only=False)
    is_wm_coldstart = "policy_state_dict" not in ckpt
    if is_wm_coldstart:
        if cfg.policy_arch is None:
            raise ValueError("Cold-starting PPO from a Stage A WM checkpoint requires a `policy:` section in YAML.")
        pol_cfg = cfg.policy_arch
        wm_sd_init = ckpt["model_state_dict"]
    else:
        pol_cfg = PolicyArchConfig(**ckpt["policy_cfg"])
        wm_sd_init = ckpt["wm_state_dict"]
    obs_mean = ckpt["obs_mean"].astype(np.float32)
    obs_std = ckpt["obs_std"].astype(np.float32)

    # 1. JEPA World Model encoder (frozen by default; optionally fine-tuned by Stage C PPO)
    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window).to(dev)
    wm.load_state_dict(wm_sd_init)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    if cfg.unfreeze_wm_encoder:
        for p in wm.encoder.parameters():
            p.requires_grad_(True)

    wm_cpu = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    wm_cpu.load_state_dict(wm_sd_init)
    wm_cpu.eval()

    # 2. Stochastic Recurrent Policy (warm-started from controller or cold-started at physical rest pose)
    policy = GoalConditionedTokenController(pol_cfg, wm_cfg.model.d_token).to(dev)
    if not is_wm_coldstart:
        policy.load_state_dict(ckpt["policy_state_dict"])
    else:
        rest_n = np.clip(get_rest_normalized_action(env_cfg), -0.95, 0.95)
        rest_pre = np.arctanh(rest_n).astype(np.float32)
        with torch.no_grad():
            policy.wrist_head.weight.mul_(0.05)
            policy.wrist_head.bias.copy_(torch.from_numpy(rest_pre[:5]).to(dev))
            policy.thumb_head.weight.mul_(0.05)
            policy.thumb_head.bias.copy_(torch.from_numpy(rest_pre[5:10]).to(dev))
            if policy.independent_finger_heads:
                for fi, head in enumerate(policy.finger4_heads):
                    head.weight.mul_(0.05)
                    head.bias.copy_(torch.from_numpy(rest_pre[10 + fi * 3 : 13 + fi * 3]).to(dev))
            else:
                policy.finger4_head.weight.mul_(0.05)
                policy.finger4_head.bias.copy_(torch.from_numpy(rest_pre[10:13]).to(dev))
    use_cosine_std = cfg.std_schedule.lower() == "cosine"
    actor = StochasticPolicyActor(
        policy,
        init_std=cfg.init_action_std,
        min_std=cfg.min_action_std,
        max_std=cfg.max_action_std,
        act_dim=env.act_dim,
        trainable_std=not use_cosine_std,
    ).to(dev)

    ref_policy: GoalConditionedTokenController | None = None
    if cfg.kl_to_ref_coef > 0.0:
        ref_policy = copy.deepcopy(policy).to(dev)
        ref_policy.eval()
        for p in ref_policy.parameters():
            p.requires_grad_(False)

    # 3. Value network V(Z, G, H[, priv]) (Asymmetric Privileged Critic when enabled)
    listen_rw_cfg = load_listening_reward_config(cfg.listening_reward_config_path)
    use_aac = bool(cfg.use_asymmetric_critic and listen_rw_cfg.use_hold_game_judge)
    priv_dim = PRIVILEGED_CRITIC_DIM if use_aac else 0
    value_net = ListeningValueNet(
        d_token=wm_cfg.model.d_token,
        goal_dim=pol_cfg.goal_dim,
        hidden_dim=cfg.value_hidden_dim,
        goal_embed_dim=cfg.value_goal_embed_dim,
        use_heard_sound=pol_cfg.use_heard_sound,
        priv_dim=priv_dim,
        priv_embed_dim=cfg.priv_embed_dim,
    ).to(dev)

    actor_param_groups: list[dict[str, Any]] = [
        {"params": list(actor.policy.parameters()), "lr": cfg.policy_lr, "weight_decay": 1e-4, "base_lr": cfg.policy_lr}
    ]
    if not use_cosine_std:
        actor_param_groups.append(
            {"params": [actor.log_std], "lr": cfg.policy_lr * 10.0, "weight_decay": 0.0, "base_lr": cfg.policy_lr * 10.0}
        )
    if cfg.unfreeze_wm_encoder:
        actor_param_groups.append(
            {"params": list(wm.encoder.parameters()), "lr": cfg.wm_encoder_lr, "weight_decay": 1e-4, "base_lr": cfg.wm_encoder_lr}
        )
    opt_actor = torch.optim.AdamW(actor_param_groups)
    opt_value = torch.optim.AdamW(value_net.parameters(), lr=cfg.value_lr, weight_decay=1e-4)

    out_dir = Path(cfg.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wm_cpu_sd = {k: v.detach().cpu() for k, v in wm_cpu.state_dict().items()}

    def _build_payload(pol_sd: dict[str, Any], wm_sd_cur: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "exp_name": cfg.exp_name,
            "wm_state_dict": wm_cpu_sd if wm_sd_cur is None else wm_sd_cur,
            "policy_state_dict": pol_sd,
            "policy_cfg": asdict(pol_cfg),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "wm_config_path": cfg.wm_config_path,
            "env_config_path": cfg.env_config_path,
        }

    print(
        f"[{cfg.exp_name}] Real-Physics Listening PPO | init={cfg.init_checkpoint_path} | "
        f"unfreeze_wm={cfg.unfreeze_wm_encoder} iters={cfg.iterations} eps/iter={cfg.episodes_per_iter} "
        f"workers={cfg.workers} device={dev}"
    )

    t_start = time.perf_counter()
    eval_history: list[dict[str, Any]] = []
    best_score = -1e9
    best_iter = 0
    best_payload: dict[str, Any] | None = None
    best_entry: dict[str, Any] | None = None

    n_workers = max(1, min(cfg.workers, cfg.episodes_per_iter))
    pool: ProcessPoolExecutor | None = None
    if n_workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_ppo_worker,
            initargs=(
                cfg.env_config_path,
                cfg.wm_config_path,
                cfg.corpus_config_path,
                cfg.listening_reward_config_path,
                asdict(pol_cfg),
                wm_cpu_sd,
                obs_mean,
                obs_std,
            ),
        )
    else:
        _init_ppo_worker(
            cfg.env_config_path,
            cfg.wm_config_path,
            cfg.corpus_config_path,
            cfg.listening_reward_config_path,
            asdict(pol_cfg),
            wm_cpu_sd,
            obs_mean,
            obs_std,
        )

    try:
        for it in range(1, cfg.iterations + 1):
            frac = (it - 1) / float(max(1, cfg.iterations - 1))
            lr_scale = cfg.lr_min_ratio + 0.5 * (1.0 - cfg.lr_min_ratio) * (1.0 + math.cos(math.pi * frac))
            actor_lr_scale = lr_scale
            if cfg.actor_warmup_iters > 0 and it > cfg.value_warmup_iters:
                post_warm = it - cfg.value_warmup_iters
                if post_warm <= cfg.actor_warmup_iters:
                    actor_lr_scale *= float(post_warm) / float(cfg.actor_warmup_iters + 1)
            for pg in opt_actor.param_groups:
                pg["lr"] = float(pg["base_lr"]) * actor_lr_scale
            for pg in opt_value.param_groups:
                pg["lr"] = cfg.value_lr * lr_scale
            if use_cosine_std:
                std_cur = cfg.end_action_std + 0.5 * (cfg.init_action_std - cfg.end_action_std) * (1.0 + math.cos(math.pi * frac))
                actor.set_std(std_cur)

            pol_cpu_sd = {k: v.detach().cpu() for k, v in actor.policy.state_dict().items()}
            wm_worker_sd = {k: v.detach().cpu() for k, v in wm.state_dict().items()} if cfg.unfreeze_wm_encoder else None
            act_std_np = actor.get_std().detach().cpu().numpy()
            seeds = [cfg.seed + it * 1000 + i for i in range(cfg.episodes_per_iter)]

            if pool is None:
                batch = _collect_ppo_worker_chunk(
                    (
                        pol_cpu_sd,
                        wm_worker_sd,
                        act_std_np,
                        seeds,
                        cfg.episode_duration_sec,
                        cfg.chunk_len,
                        cfg.reset_wrist_jitter_m,
                        cfg.disable_heard_sound,
                    )
                )
            else:
                chunks_s: list[list[int]] = [[] for _ in range(n_workers)]
                for idx, s in enumerate(seeds):
                    chunks_s[idx % n_workers].append(s)
                t_args = [
                    (
                        pol_cpu_sd,
                        wm_worker_sd,
                        act_std_np,
                        ch,
                        cfg.episode_duration_sec,
                        cfg.chunk_len,
                        cfg.reset_wrist_jitter_m,
                        cfg.disable_heard_sound,
                    )
                    for ch in chunks_s
                    if ch
                ]
                parts = list(pool.map(_collect_ppo_worker_chunk, t_args))
                batch = {
                    k: np.concatenate([p[k] for p in parts], axis=0)
                    for k in parts[0]
                    if k != "stats"
                }
                agg_s = {sk: sum(p["stats"][sk] for p in parts) for sk in parts[0]["stats"]}
                batch["stats"] = agg_s

            obs_norm = batch["obs_norm"]  # (N, T+1, obs_dim)
            goal = batch["goal"]          # (N, T+1, E, 7)
            heard = batch["heard"]        # (N, T+1, E, 7)
            priv = batch["priv"]          # (N, T+1, 16)
            tip_x = batch["tip_x"]        # (N, T, 5)
            act_sample = batch["act_sample"]
            old_logp = batch["old_logp"]
            rewards = batch["rewards"]
            chunk_h0 = batch["chunk_h0"]  # (N, C, d_model)
            st = batch["stats"]

            n_ep, t_len = rewards.shape
            n_chunks = chunk_h0.shape[1]

            # Encode frozen JEPA latent Z and current V(s) once on GPU
            with torch.no_grad():
                obs_flat = torch.from_numpy(obs_norm.reshape(-1, obs_norm.shape[-1])).to(dev)
                goal_flat = torch.from_numpy(goal.reshape(-1, goal.shape[2], goal.shape[3])).to(dev)
                heard_flat = torch.from_numpy(heard.reshape(-1, heard.shape[2], heard.shape[3])).to(dev)
                priv_flat = torch.from_numpy(priv.reshape(-1, priv.shape[-1])).to(dev) if use_aac else None

                z_parts, v_parts = [], []
                enc_bs = 1024
                for s_i in range(0, obs_flat.shape[0], enc_bs):
                    zb = wm.encode(obs_flat[s_i : s_i + enc_bs])
                    pb = priv_flat[s_i : s_i + enc_bs] if priv_flat is not None else None
                    vb = value_net(zb, goal_flat[s_i : s_i + enc_bs], heard_flat[s_i : s_i + enc_bs], pb)
                    z_parts.append(zb)
                    v_parts.append(vb)
                z_cat = torch.cat(z_parts, dim=0)
                n_tokens = int(z_cat.shape[1])
                z_all = z_cat.reshape(n_ep, t_len + 1, n_tokens, wm_cfg.model.d_token)
                v_all_np = torch.cat(v_parts, dim=0).reshape(n_ep, t_len + 1).cpu().numpy()

            adv_np, ret_np = compute_gae(rewards * cfg.reward_scale, v_all_np, cfg.gamma, cfg.gae_lambda)
            adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

            # Reshape into (N * C, chunk_len, ...) tensors on GPU
            total_c = n_ep * n_chunks
            o_c = (
                torch.from_numpy(obs_norm[:, :t_len]).to(dev).reshape(total_c, cfg.chunk_len, obs_norm.shape[-1])
                if cfg.unfreeze_wm_encoder
                else None
            )
            z_c = z_all[:, :t_len].reshape(total_c, cfg.chunk_len, n_tokens, wm_cfg.model.d_token)
            g_c = torch.from_numpy(goal[:, :t_len]).to(dev).reshape(total_c, cfg.chunk_len, goal.shape[2], GOAL_FEATURE_DIM)
            h_c = torch.from_numpy(heard[:, :t_len]).to(dev).reshape(total_c, cfg.chunk_len, heard.shape[2], GOAL_FEATURE_DIM)
            p_c = (
                torch.from_numpy(priv[:, :t_len]).to(dev).reshape(total_c, cfg.chunk_len, PRIVILEGED_CRITIC_DIM)
                if use_aac
                else None
            )
            tx_c = torch.from_numpy(tip_x).to(dev).reshape(total_c, cfg.chunk_len, 5)
            as_c = torch.from_numpy(act_sample).to(dev).reshape(total_c, cfg.chunk_len, env.act_dim)
            olp_c = torch.from_numpy(old_logp).to(dev).reshape(total_c, cfg.chunk_len)
            adv_c = torch.from_numpy(adv_norm).to(dev).reshape(total_c, cfg.chunk_len)
            ret_c = torch.from_numpy(ret_np).to(dev).reshape(total_c, cfg.chunk_len)
            old_v_c = torch.from_numpy(v_all_np[:, :t_len]).to(dev).reshape(total_c, cfg.chunk_len)
            h0_c = torch.from_numpy(chunk_h0).to(dev).reshape(total_c, 6, pol_cfg.d_model)

            # Precompute frozen reference policy means if KL anchor enabled
            ref_mu_c: torch.Tensor | None = None
            if ref_policy is not None and cfg.kl_to_ref_coef > 0.0:
                with torch.no_grad():
                    rm_parts = []
                    for s_i in range(0, total_c, cfg.batch_chunks):
                        sl = slice(s_i, s_i + cfg.batch_chunks)
                        rh = h0_c[sl] if ref_policy.use_gru else None
                        mus_b = []
                        for step_k in range(cfg.chunk_len):
                            tx_k = tx_c[sl, step_k] if ref_policy.use_pairwise_geom else None
                            hs_k = h_c[sl, step_k] if ref_policy.use_heard_sound else None
                            mu_k, rh = ref_policy.forward_with_state(
                                z_c[sl, step_k], g_c[sl, step_k], rh, tip_x_norm=tx_k, heard_sound=hs_k
                            )
                            mus_b.append(mu_k)
                        rm_parts.append(torch.stack(mus_b, dim=1))
                    ref_mu_c = torch.cat(rm_parts, dim=0)

            # PPO Minibatch Epochs
            actor.train()
            value_net.train()
            pol_loss_acc, vf_loss_acc, kl_acc, ref_kl_acc, ent_acc, n_upd, n_pol_upd = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
            warmup_only = it <= cfg.value_warmup_iters
            stop_early = False
            n_epochs_run = max(cfg.ppo_epochs, 6) if warmup_only else cfg.ppo_epochs

            for _ep in range(n_epochs_run):
                perm = torch.randperm(total_c, device=dev)
                for s_i in range(0, total_c, cfg.batch_chunks):
                    idx = perm[s_i : s_i + cfg.batch_chunks]
                    if len(idx) < 4:
                        continue
                    # Value update ALWAYS runs across all epochs (decoupled from Actor KL early-stop)
                    zv = z_c[idx].reshape(-1, n_tokens, wm_cfg.model.d_token)
                    gv = g_c[idx].reshape(-1, g_c.shape[2], GOAL_FEATURE_DIM)
                    hv = h_c[idx].reshape(-1, h_c.shape[2], GOAL_FEATURE_DIM)
                    pv = p_c[idx].reshape(-1, PRIVILEGED_CRITIC_DIM) if p_c is not None else None
                    v_pred = value_net(zv, gv, hv, pv).reshape(len(idx), cfg.chunk_len)
                    vf_loss = F.smooth_l1_loss(v_pred, ret_c[idx], beta=1.0)

                    opt_value.zero_grad()
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(value_net.parameters(), cfg.grad_clip_norm)
                    opt_value.step()
                    vf_loss_acc += float(vf_loss.item())

                    if not warmup_only and not stop_early:
                        z_act_in = wm.encode(o_c[idx]) if (cfg.unfreeze_wm_encoder and o_c is not None) else z_c[idx]
                        new_logp, ent, new_mu = actor.evaluate_chunk(
                            z_act_in, g_c[idx], h_c[idx], tx_c[idx], h0_c[idx], as_c[idx]
                        )
                        log_ratio = torch.clamp(new_logp - olp_c[idx], -10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        # Per-dimension KL makes target_kl invariant to 22-DoF action dimensionality
                        approx_kl_dim = float(((ratio - 1.0) - log_ratio).mean().item()) / float(env.act_dim)
                        if cfg.target_kl > 0.0 and approx_kl_dim > cfg.target_kl * 1.5:
                            stop_early = True
                        else:
                            surr1 = ratio * adv_c[idx]
                            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_c[idx]
                            p_loss = -torch.minimum(surr1, surr2).mean()
                            ent_mean = ent.mean()
                            ref_pen = torch.tensor(0.0, device=dev)
                            if ref_mu_c is not None and cfg.kl_to_ref_coef > 0.0:
                                ref_pen = (new_mu - ref_mu_c[idx]).pow(2).mean()

                            loss = p_loss - cfg.entropy_coef * ent_mean + cfg.kl_to_ref_coef * ref_pen
                            opt_actor.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(actor.policy.parameters(), cfg.grad_clip_norm)
                            if not use_cosine_std:
                                torch.nn.utils.clip_grad_norm_([actor.log_std], cfg.grad_clip_norm)
                            if cfg.unfreeze_wm_encoder:
                                torch.nn.utils.clip_grad_norm_(wm.encoder.parameters(), cfg.grad_clip_norm)
                            opt_actor.step()

                            pol_loss_acc += float(p_loss.item())
                            kl_acc += approx_kl_dim
                            ref_kl_acc += float(ref_pen.item())
                            ent_acc += float(ent_mean.item())
                            n_pol_upd += 1
                    n_upd += 1

            n_u = max(1, n_upd)
            n_pu = max(1, n_pol_upd)
            rec_r = st["matched"] / float(max(1, st["total_cmds"]))
            comp_r = st["completed"] / float(max(1, st["total_cmds"]))
            ext_r = st["extra"] / float(max(1, st["total_cmds"]))
            blk_r = st["black_fp"] / float(max(1, st["total_cmds"]))
            crs_r = st["cross_steps"] / float(max(1, st["tot_steps"]))
            r_mean = float(rewards.mean())
            rs_mean = st["r_sound_sum"] / float(max(1, st["tot_steps"]))
            std_mean = float(actor.get_std().mean().item())

            tag = "V-WARM" if warmup_only else f"kl/d={kl_acc/n_pu:.4f} u={n_pol_upd}"
            game_tag = (
                f" Comp={comp_r:.2f} Cmb={st['combo_sum']/max(1,st['n_eps']):.1f} FC={st['fc']}"
                if listen_rw_cfg.use_hold_game_judge
                else ""
            )
            print(
                f"  iter {it:02d}/{cfg.iterations} | r={r_mean:+.3f} (rs={rs_mean:+.3f}) | "
                f"Rec={rec_r:.3f}{game_tag} Ext={ext_r:.3f} Blk={blk_r:.3f} Cross={crs_r*100:.1f}% | "
                f"vf={vf_loss_acc/n_u:.3f} {tag} std={std_mean:.3f} lr={lr_scale:.2f}"
            )

            if it % cfg.eval_every_iters == 0 or it == cfg.iterations:
                wm_cur_cpu = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()} if cfg.unfreeze_wm_encoder else wm_cpu_sd
                if cfg.unfreeze_wm_encoder:
                    wm_cpu.load_state_dict(wm_cur_cpu)
                    wm_cpu.eval()
                pol_eval = GoalConditionedTokenController(pol_cfg, wm_cfg.model.d_token)
                pol_eval.load_state_dict({k: v.detach().cpu() for k, v in actor.policy.state_dict().items()})
                pol_eval.eval()
                prim_rep, song_rep = _evaluate_policy_dual(
                    wm_cpu,
                    pol_eval,
                    obs_mean,
                    obs_std,
                    env_cfg,
                    env.obs_layout,
                    prim_eval_cfg,
                    song_eval_cfg,
                    disable_heard=cfg.disable_heard_sound,
                )
                sov = song_rep["overall"]
                print(
                    f"    [SONG i{it:02d}] FrameF1={sov['frame_f1']:.4f} OnsetF1={sov['onset_f1_50ms']:.4f} "
                    f"NoteOff={sov['note_offset_f1']:.4f} Rec={sov['matched_recall']:.3f} "
                    f"Extra={sov['extra_onset_ratio']:.3f} Cross={sov['crossing_rate']*100:.2f}% "
                    f"Ent={sov['finger_entropy_norm']:.3f} Act={sov['active_fingers']:.1f}/5"
                )
                if prim_rep:
                    pov = prim_rep["overall"]
                    print(
                        f"    [PRIM i{it:02d}] FrameF1={pov['frame_f1']:.4f} OnsetF1={pov['onset_f1_50ms']:.4f} "
                        f"NoteOff={pov['note_offset_f1']:.4f} Extra={pov['extra_onset_ratio']:.3f} "
                        f"Cross={pov['crossing_rate']*100:.2f}%"
                    )
                song_score = 0.5 * (float(sov["frame_f1"]) + float(sov["onset_f1_50ms"]))
                if prim_rep and cfg.best_eval_song_weight < 1.0:
                    pov = prim_rep["overall"]
                    prim_score = 0.5 * (float(pov["frame_f1"]) + float(pov["onset_f1_50ms"]))
                    comp = cfg.best_eval_song_weight * song_score + (1.0 - cfg.best_eval_song_weight) * prim_score
                else:
                    comp = song_score

                entry = {
                    "iter": it,
                    "eval": prim_rep,
                    "song_eval": song_rep,
                    "composite_score": round(comp, 4),
                }
                eval_history.append(entry)
                if cfg.select_best_checkpoint and comp > best_score:
                    best_score = comp
                    best_iter = it
                    best_entry = entry
                    best_payload = _build_payload(
                        {k: v.detach().cpu().clone() for k, v in actor.policy.state_dict().items()},
                        wm_cur_cpu,
                    )
                    torch.save(best_payload, out_dir / "controller_best.pt")
                    print(f"    [BEST i{it:02d}] score={best_score:.4f} -> saved controller_best.pt")
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    train_sec = round(time.perf_counter() - t_start, 2)
    wm_final_cpu = {k: v.detach().cpu() for k, v in wm.state_dict().items()} if cfg.unfreeze_wm_encoder else wm_cpu_sd
    last_payload = _build_payload({k: v.detach().cpu() for k, v in actor.policy.state_dict().items()}, wm_final_cpu)
    torch.save(last_payload, out_dir / "controller_last.pt")
    if cfg.select_best_checkpoint and best_payload is not None:
        torch.save(best_payload, out_dir / "controller.pt")
        chosen = best_entry
    else:
        torch.save(last_payload, out_dir / "controller.pt")
        chosen = eval_history[-1] if eval_history else None

    report = {
        "exp_name": cfg.exp_name,
        "train_sec": train_sec,
        "selected_iter": best_iter if (cfg.select_best_checkpoint and best_payload is not None) else cfg.iterations,
        "best_score": round(best_score, 4) if best_payload is not None else None,
        "final_eval": chosen["eval"] if chosen else {},
        "final_song_eval": chosen.get("song_eval", {}) if chosen else {},
        "eval_history": eval_history,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if chosen and chosen.get("song_eval"):
        (out_dir / "song_eval.json").write_text(json.dumps(chosen["song_eval"], indent=2), encoding="utf-8")

    print(f"[{cfg.exp_name}] finished in {train_sec}s -> {out_dir / 'controller.pt'} (best iter={report['selected_iter']})")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage C Real-Physics Listening-First PPO fine-tuner.")
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    train_ppo(load_ppo_config(args.config))


if __name__ == "__main__":
    main()
