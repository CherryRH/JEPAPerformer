"""Unit tests for Stage A exploration data, MLP/Token world models, losses, and read-only eval."""

from __future__ import annotations

import numpy as np
import torch

from eval.world_model_eval import evaluate_world_model, load_wm_eval_config
from src.data import collect_exploration_dataset, load_explore_config
from src.env import Piano88Bio22Env, load_env_config
from src.world_model import build_world_model, compute_wm_loss, load_world_model_config


def test_exploration_collector_shapes_and_strikes() -> None:
    cfg = load_explore_config()
    ds = collect_exploration_dataset(cfg, n_episodes=2, base_seed=123, workers=1)
    assert ds["obs"].shape == (2, cfg.episode_steps + 1, 166)
    assert ds["actions"].shape == (2, cfg.episode_steps, 22)
    assert ds["tip_pos_rel"].shape == (2, cfg.episode_steps + 1, 5, 3)
    assert ds["forces"].shape == (2, cfg.episode_steps + 1, 5)
    assert ds["local_strike_vel"].shape == (2, cfg.episode_steps + 1, 15)
    assert ds["local_onset"].shape == (2, cfg.episode_steps + 1, 15)
    assert ds["local_ringing"].shape == (2, cfg.episode_steps + 1, 15)


def test_mlp_and_token_world_models_forward_backward_and_eval() -> None:
    env_cfg = load_env_config()
    env = Piano88Bio22Env(cfg=env_cfg)
    explore_cfg = load_explore_config()
    mini_ds = collect_exploration_dataset(explore_cfg, n_episodes=2, base_seed=77, workers=1)

    flat_obs = mini_ds["obs"].reshape(-1, env.obs_dim)
    obs_mean = flat_obs.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(flat_obs.std(axis=0), 0.01).astype(np.float32)

    eval_cfg = load_wm_eval_config()

    for cfg_path in (
        "configs/world_model/wm_mlp.yaml",
        "configs/world_model/wm_token_v4.yaml",
        "configs/world_model/wm_token_listening.yaml",
    ):
        wm_cfg = load_world_model_config(cfg_path)
        model = build_world_model(
            wm_cfg.model,
            layout=env.obs_layout,
            act_dim=env.act_dim,
            local_keys=env_cfg.keyboard.local_key_window,
        )

        bsz, horizon = 4, 5
        o0 = torch.randn(bsz, env.obs_dim)
        of = torch.randn(bsz, horizon, env.obs_dim)
        ac = torch.randn(bsz, horizon, env.act_dim).clamp(-1.0, 1.0)
        td = torch.rand(bsz, horizon, 15)
        tkv = torch.randn(bsz, horizon, 15)
        tsv = torch.rand(bsz, horizon, 15)
        ttip = torch.randn(bsz, horizon, 5, 3)
        tf = torch.rand(bsz, horizon, 5)
        ton = (tsv > 0.8).float()
        trg = (td > 0.5).float()

        loss, stats = compute_wm_loss(
            model, o0, of, ac, td, tkv, tsv, ttip, tf, wm_cfg.loss, true_onset=ton, true_ringing=trg
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.encoder.parameters())
        assert "jepa" in stats and "strike_vel" in stats
        if wm_cfg.model.predict_acoustic_events:
            probes = model.predict_probes(model.encode(o0))
            assert "local_onset_prob" in probes and "local_ringing_prob" in probes
            assert (probes["local_onset_prob"] >= 0.0).all() and (probes["local_onset_prob"] <= 1.0).all()

        model.update_target_encoder(0.99)

        # Smoke test read-only evaluation pipeline
        report = evaluate_world_model(model, mini_ds, obs_mean, obs_std, eval_cfg, torch.device("cpu"))
        assert report["n_windows"] > 0
        assert report["erank"] > 1.0
        assert "h1" in report["per_horizon"] and "h20" in report["per_horizon"]
        assert report["discriminability"]["octave_equiv_l2"] < 1e-4


def test_geom_precision_world_model_octave_equivariance_and_loss() -> None:
    import numpy as np
    import torch
    from src.env import Piano88Bio22Env, load_env_config
    from src.world_model.config import load_world_model_config
    from src.world_model.losses import compute_wm_loss
    from src.world_model.models import build_world_model

    wm_cfg = load_world_model_config("configs/world_model/wm_token_precision.yaml")
    env_cfg = load_env_config(wm_cfg.env_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)
    model = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)

    obs_mean = np.zeros(env.obs_dim, dtype=np.float32)
    obs_std = np.ones(env.obs_dim, dtype=np.float32)
    model.set_obs_norm(obs_mean, obs_std)
    model.eval()

    # Exact octave translation equivariance under geometric Finger<->Key attention bias
    o1 = torch.from_numpy(env.reset(initial_wrist_x=env.midi_to_key[48].x)).unsqueeze(0)
    o2 = torch.from_numpy(env.reset(initial_wrist_x=env.midi_to_key[72].x)).unsqueeze(0)
    with torch.no_grad():
        z1 = model.pool_latent(model.encode(o1))
        z2 = model.pool_latent(model.encode(o2))
    assert float(torch.norm(z1 - z2).item()) < 1e-4

    # Forward + rollout + millimeter tip_pos/tip_sep loss gradient flow
    model.train()
    bsz, horizon = 4, 3
    o0 = torch.randn(bsz, env.obs_dim)
    of = torch.randn(bsz, horizon, env.obs_dim)
    ac = torch.randn(bsz, horizon, env.act_dim).clamp(-1.0, 1.0)
    td = torch.rand(bsz, horizon, env_cfg.keyboard.local_key_window)
    tkv = torch.randn(bsz, horizon, env_cfg.keyboard.local_key_window)
    tsv = torch.zeros(bsz, horizon, env_cfg.keyboard.local_key_window)
    ttip = torch.randn(bsz, horizon, 5, 3) * 0.05
    tf = torch.rand(bsz, horizon, 5)
    loss, stats = compute_wm_loss(model, o0, of, ac, td, tkv, tsv, ttip, tf, wm_cfg.loss)
    assert torch.isfinite(loss) and stats["tip_sep"] >= 0.0
    loss.backward()
    assert model.encoder.fk_bias_mlp[0].weight.grad is not None
