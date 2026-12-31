"""Music-free physical exploration sampler covering contact, strike velocity, chords, and slides."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.env import Piano88Bio22Env, load_env_config

DEFAULT_EXPLORE_CONFIG_PATH = Path("configs/data/explore_base.yaml")
PRIMITIVE_NAMES = (
    "velocity_strikes",
    "random_chords",
    "staggered_contact",
    "wrist_slides_splay",
    "smooth_babbling",
    "rapid_edge_alternation",
)


@dataclass(frozen=True)
class ExploreConfig:
    env_config_path: str
    train_episodes: int
    eval_episodes: int
    episode_steps: int
    train_seed: int
    eval_seed: int
    workers: int
    eval_snapshot_stride: int
    eval_rollout_horizon: int
    output_dir: str
    primitive_weights: dict[str, float]
    wrist_x_sample_range: tuple[float, float]
    strike_ramp_steps_range: tuple[int, int]
    strike_hold_steps_range: tuple[int, int]
    strike_release_steps_range: tuple[int, int]
    chord_min_fingers: int
    chord_max_fingers: int
    babble_ou_rho: float
    babble_ou_sigma: float
    slide_wrist_dx_range: tuple[float, float]
    white_key_wy_norm: float
    black_key_wy_norm: float
    black_key_wz_norm: float
    black_key_prob: float
    hover_flex_norm: float
    strike_flex_norm: float
    strike_pip_norm: float
    thumb_cmc_strike_norm: float
    thumb_ip_strike_norm: float
    splay_amp_range: tuple[float, float]


def load_explore_config(path: str | Path = DEFAULT_EXPLORE_CONFIG_PATH) -> ExploreConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    col = raw["collection"]
    pr = raw["primitives"]
    return ExploreConfig(
        env_config_path=str(raw["env_config_path"]),
        train_episodes=int(col["train_episodes"]),
        eval_episodes=int(col["eval_episodes"]),
        episode_steps=int(col["episode_steps"]),
        train_seed=int(col["train_seed"]),
        eval_seed=int(col["eval_seed"]),
        workers=int(col["workers"]),
        eval_snapshot_stride=int(col["eval_snapshot_stride"]),
        eval_rollout_horizon=int(col["eval_rollout_horizon"]),
        output_dir=str(col["output_dir"]),
        primitive_weights={k: float(v) for k, v in raw["primitive_weights"].items()},
        wrist_x_sample_range=(float(pr["wrist_x_sample_range"][0]), float(pr["wrist_x_sample_range"][1])),
        strike_ramp_steps_range=(int(pr["strike_ramp_steps_range"][0]), int(pr["strike_ramp_steps_range"][1])),
        strike_hold_steps_range=(int(pr["strike_hold_steps_range"][0]), int(pr["strike_hold_steps_range"][1])),
        strike_release_steps_range=(int(pr["strike_release_steps_range"][0]), int(pr["strike_release_steps_range"][1])),
        chord_min_fingers=int(pr["chord_min_fingers"]),
        chord_max_fingers=int(pr["chord_max_fingers"]),
        babble_ou_rho=float(pr["babble_ou_rho"]),
        babble_ou_sigma=float(pr["babble_ou_sigma"]),
        slide_wrist_dx_range=(float(pr["slide_wrist_dx_range"][0]), float(pr["slide_wrist_dx_range"][1])),
        white_key_wy_norm=float(pr["white_key_wy_norm"]),
        black_key_wy_norm=float(pr["black_key_wy_norm"]),
        black_key_wz_norm=float(pr["black_key_wz_norm"]),
        black_key_prob=float(pr["black_key_prob"]),
        hover_flex_norm=float(pr["hover_flex_norm"]),
        strike_flex_norm=float(pr["strike_flex_norm"]),
        strike_pip_norm=float(pr["strike_pip_norm"]),
        thumb_cmc_strike_norm=float(pr["thumb_cmc_strike_norm"]),
        thumb_ip_strike_norm=float(pr["thumb_ip_strike_norm"]),
        splay_amp_range=(float(pr["splay_amp_range"][0]), float(pr["splay_amp_range"][1])),
    )


def _set_finger_action(raw: np.ndarray, fi: int, flex_alpha: float, abd: float, cfg: ExploreConfig) -> None:
    """Interpolate a single finger between hover (alpha=0) and full strike (alpha=1)."""
    if fi == 0:
        raw[5] = abd
        raw[6] = (1.0 - flex_alpha) * (cfg.hover_flex_norm * 0.5) + flex_alpha * cfg.thumb_cmc_strike_norm
        raw[8] = (1.0 - flex_alpha) * cfg.hover_flex_norm + flex_alpha * cfg.strike_flex_norm
        raw[9] = flex_alpha * cfg.thumb_ip_strike_norm
    else:
        base = 10 + 3 * (fi - 1)
        raw[base] = abd
        raw[base + 1] = (1.0 - flex_alpha) * cfg.hover_flex_norm + flex_alpha * cfg.strike_flex_norm
        raw[base + 2] = flex_alpha * cfg.strike_pip_norm


def _generate_episode_actions(
    mode: str,
    steps: int,
    act_dim: int,
    rng: np.random.Generator,
    cfg: ExploreConfig,
) -> np.ndarray:
    """Generate a sequence of normalized [-1, 1]^22 motor exploration actions."""
    actions = np.zeros((steps, act_dim), dtype=np.float32)

    if mode == "smooth_babbling":
        state = np.zeros(act_dim, dtype=np.float32)
        for t in range(steps):
            state = cfg.babble_ou_rho * state + cfg.babble_ou_sigma * rng.normal(0.0, 1.0, size=act_dim).astype(
                np.float32
            )
            actions[t] = np.clip(state, -1.0, 1.0)
        return actions

    # Initialize hover posture
    is_black = bool(rng.random() < cfg.black_key_prob)
    wy = cfg.black_key_wy_norm if is_black else cfg.white_key_wy_norm
    wz = cfg.black_key_wz_norm if is_black else 0.0
    abds = rng.uniform(cfg.splay_amp_range[0], cfg.splay_amp_range[1], size=5).astype(np.float32) * 0.4

    for t in range(steps):
        actions[t, 1] = wy
        actions[t, 2] = wz
        for fi in range(5):
            _set_finger_action(actions[t], fi, 0.0, float(abds[fi]), cfg)

    if mode == "velocity_strikes":
        t = 0
        while t < steps:
            fi = int(rng.integers(0, 5))
            is_black = bool(rng.random() < cfg.black_key_prob)
            wy = cfg.black_key_wy_norm if is_black else cfg.white_key_wy_norm
            wz = cfg.black_key_wz_norm if is_black else 0.0
            abd = float(rng.uniform(cfg.splay_amp_range[0], cfg.splay_amp_range[1]) * 0.6)
            wx_dx = float(rng.uniform(-0.35, 0.35))
            ramp = int(rng.integers(cfg.strike_ramp_steps_range[0], cfg.strike_ramp_steps_range[1] + 1))
            hold = int(rng.integers(cfg.strike_hold_steps_range[0], cfg.strike_hold_steps_range[1] + 1))
            rel = int(rng.integers(cfg.strike_release_steps_range[0], cfg.strike_release_steps_range[1] + 1))
            peak_alpha = float(rng.uniform(0.75, 1.0))

            for k in range(ramp + hold + rel):
                if t + k >= steps:
                    break
                actions[t + k, 0] = wx_dx if k < 2 else 0.0
                actions[t + k, 1] = wy
                actions[t + k, 2] = wz
                if k < ramp:
                    alpha = peak_alpha * ((k + 1) / float(ramp))
                elif k < ramp + hold:
                    alpha = peak_alpha
                else:
                    alpha = peak_alpha * max(0.0, 1.0 - (k - ramp - hold + 1) / float(rel))
                _set_finger_action(actions[t + k], fi, alpha, abd, cfg)
            t += ramp + hold + rel
        return np.clip(actions, -1.0, 1.0)

    if mode == "random_chords":
        t = 0
        while t < steps:
            n_f = int(rng.integers(cfg.chord_min_fingers, cfg.chord_max_fingers + 1))
            chosen = rng.choice(5, size=n_f, replace=False)
            is_black = bool(rng.random() < cfg.black_key_prob)
            wy = cfg.black_key_wy_norm if is_black else cfg.white_key_wy_norm
            wz = cfg.black_key_wz_norm if is_black else 0.0
            ramp = int(rng.integers(cfg.strike_ramp_steps_range[0], max(cfg.strike_ramp_steps_range[0] + 1, 7)))
            hold = int(rng.integers(cfg.strike_hold_steps_range[0], cfg.strike_hold_steps_range[1] + 1))
            rel = int(rng.integers(cfg.strike_release_steps_range[0], cfg.strike_release_steps_range[1] + 1))
            chord_abds = rng.uniform(cfg.splay_amp_range[0], cfg.splay_amp_range[1], size=5).astype(np.float32) * 0.5
            for k in range(ramp + hold + rel):
                if t + k >= steps:
                    break
                actions[t + k, 1] = wy
                actions[t + k, 2] = wz
                if k < ramp:
                    alpha = (k + 1) / float(ramp)
                elif k < ramp + hold:
                    alpha = 1.0
                else:
                    alpha = max(0.0, 1.0 - (k - ramp - hold + 1) / float(rel))
                for fi in chosen:
                    _set_finger_action(actions[t + k], int(fi), alpha, float(chord_abds[fi]), cfg)
            t += ramp + hold + rel
        return np.clip(actions, -1.0, 1.0)

    if mode == "staggered_contact":
        # Independent per-finger press/release cycles creating overlapping polyphonic contact
        for fi in range(5):
            t = int(rng.integers(0, 12))
            abd = float(rng.uniform(-0.4, 0.4))
            while t < steps:
                ramp = int(rng.integers(cfg.strike_ramp_steps_range[0], cfg.strike_ramp_steps_range[1] + 1))
                hold = int(rng.integers(cfg.strike_hold_steps_range[0], cfg.strike_hold_steps_range[1] + 1))
                rel = int(rng.integers(cfg.strike_release_steps_range[0], cfg.strike_release_steps_range[1] + 1))
                rest_gap = int(rng.integers(2, 16))
                for k in range(ramp + hold + rel):
                    if t + k >= steps:
                        break
                    if k < ramp:
                        alpha = (k + 1) / float(ramp)
                    elif k < ramp + hold:
                        alpha = 1.0
                    else:
                        alpha = max(0.0, 1.0 - (k - ramp - hold + 1) / float(rel))
                    _set_finger_action(actions[t + k], fi, alpha, abd, cfg)
                t += ramp + hold + rel + rest_gap
        return np.clip(actions, -1.0, 1.0)

    if mode == "rapid_edge_alternation":
        # Fast sequential 5-finger runs sweeping wrist_y across white-apron and black-key boundary
        t = 0
        wy = float(rng.uniform(-0.85, 0.90))
        wz = float(rng.uniform(-0.15, 0.45))
        dx = float(rng.uniform(-0.55, 0.55))
        seq_dir = 1 if float(rng.random()) < 0.5 else -1
        f_cur = 0 if seq_dir > 0 else 4
        while t < steps:
            if float(rng.random()) < 0.18:
                wy = float(rng.uniform(-0.85, 0.90))
                wz = float(rng.uniform(-0.15, 0.45))
                dx = float(rng.uniform(-0.55, 0.55))
            if float(rng.random()) < 0.20:
                seq_dir = -seq_dir
            ramp = int(rng.integers(1, 5))
            hold = int(rng.integers(2, 7))
            rel = int(rng.integers(2, 6))
            abd = float(rng.uniform(-0.65, 0.65))
            dur_n = ramp + hold + rel
            for k in range(dur_n):
                if t + k >= steps:
                    break
                actions[t + k, 0] = dx * 0.45
                actions[t + k, 1] = wy
                actions[t + k, 2] = wz
                if k < ramp:
                    alpha = (k + 1) / float(ramp)
                elif k < ramp + hold:
                    alpha = 1.0
                else:
                    alpha = max(0.0, 1.0 - (k - ramp - hold + 1) / float(rel))
                _set_finger_action(actions[t + k], f_cur, alpha, abd, cfg)
            f_cur = (f_cur + seq_dir) % 5
            t += max(2, ramp + hold)
        return np.clip(actions, -1.0, 1.0)

    # wrist_slides_splay: lateral hand shifts + roll/pitch + splay + intermittent strikes
    t = 0
    while t < steps:
        seg = int(rng.integers(12, 32))
        dx = float(rng.uniform(cfg.slide_wrist_dx_range[0], cfg.slide_wrist_dx_range[1]))
        wy_t = float(rng.uniform(-0.6, 0.95))
        wz_t = float(rng.uniform(-0.3, 0.6))
        roll_t = float(rng.uniform(-0.7, 0.7))
        pitch_t = float(rng.uniform(-0.6, 0.6))
        seg_abds = rng.uniform(cfg.splay_amp_range[0], cfg.splay_amp_range[1], size=5).astype(np.float32)
        strike_f = int(rng.integers(0, 5))
        for k in range(seg):
            if t + k >= steps:
                break
            actions[t + k, 0] = dx
            actions[t + k, 1] = wy_t
            actions[t + k, 2] = wz_t
            actions[t + k, 3] = roll_t
            actions[t + k, 4] = pitch_t
            for fi in range(5):
                alpha = 0.9 if (fi == strike_f and seg // 3 <= k < (2 * seg) // 3) else 0.0
                _set_finger_action(actions[t + k], fi, alpha, float(seg_abds[fi]), cfg)
        t += seg
    return np.clip(actions, -1.0, 1.0)


def _collect_worker_chunk(args: tuple[ExploreConfig, list[int], bool]) -> dict[str, Any]:
    cfg, seeds, record_extra = args
    env_cfg = load_env_config(cfg.env_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)

    names = [k for k in PRIMITIVE_NAMES if cfg.primitive_weights.get(k, 0.0) > 0.0]
    probs = np.array([cfg.primitive_weights[k] for k in names], dtype=np.float64)
    probs /= probs.sum()

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    tip_pos_list: list[np.ndarray] = []
    forces_list: list[np.ndarray] = []
    strike_vel_list: list[np.ndarray] = []
    onset_list: list[np.ndarray] = []
    ringing_list: list[np.ndarray] = []
    mode_ids: list[int] = []

    for ep_seed in seeds:
        rng = np.random.default_rng(ep_seed)
        mode_idx = int(rng.choice(len(names), p=probs))
        mode = names[mode_idx]
        init_wx = float(rng.uniform(cfg.wrist_x_sample_range[0], cfg.wrist_x_sample_range[1]))
        obs = env.reset(seed=ep_seed, initial_wrist_x=init_wx)

        raw_actions = _generate_episode_actions(mode, cfg.episode_steps, env.act_dim, rng, cfg)
        ep_obs = np.zeros((cfg.episode_steps + 1, env.obs_dim), dtype=np.float32)
        ep_act = raw_actions.copy()
        ep_tips = np.zeros((cfg.episode_steps + 1, 5, 3), dtype=np.float32)
        ep_forces = np.zeros((cfg.episode_steps + 1, 5), dtype=np.float32)
        ep_svel = np.zeros((cfg.episode_steps + 1, env_cfg.keyboard.local_key_window), dtype=np.float32)
        ep_onset = np.zeros((cfg.episode_steps + 1, env_cfg.keyboard.local_key_window), dtype=np.float32)
        ep_ring = np.zeros((cfg.episode_steps + 1, env_cfg.keyboard.local_key_window), dtype=np.float32)

        ep_obs[0] = obs
        ep_tips[0] = env.get_tip_positions() - np.array([env.get_wrist_qpos()[0], 0.0, 0.0], dtype=np.float32)

        win = env_cfg.keyboard.local_key_window
        half = win // 2
        for t in range(cfg.episode_steps):
            res = env.step_normalized(raw_actions[t])
            ep_obs[t + 1] = res.obs
            wx = float(res.wrist_qpos[0])
            ep_tips[t + 1] = res.tip_positions - np.array([wx, 0.0, 0.0], dtype=np.float32)
            ep_forces[t + 1] = res.finger_forces
            center_idx = int(np.argmin(np.abs(env.key_x - wx)))
            for s in range(win):
                ki = center_idx - half + s
                if 0 <= ki < len(res.key_pressed):
                    ep_ring[t + 1, s] = float(res.key_pressed[ki])
            if res.note_events:
                for ev in res.note_events:
                    if ev.type == "note_on":
                        slot = ev.key_index - (center_idx - half)
                        if 0 <= slot < win:
                            ep_svel[t + 1, slot] = max(ep_svel[t + 1, slot], float(ev.velocity))
                            ep_onset[t + 1, slot] = 1.0

        mode_ids.append(mode_idx)
        obs_list.append(ep_obs)
        act_list.append(ep_act)
        tip_pos_list.append(ep_tips)
        forces_list.append(ep_forces)
        strike_vel_list.append(ep_svel)
        onset_list.append(ep_onset)
        ringing_list.append(ep_ring)

    return {
        "obs": np.stack(obs_list, axis=0),
        "actions": np.stack(act_list, axis=0),
        "tip_pos_rel": np.stack(tip_pos_list, axis=0),
        "forces": np.stack(forces_list, axis=0),
        "local_strike_vel": np.stack(strike_vel_list, axis=0),
        "local_onset": np.stack(onset_list, axis=0),
        "local_ringing": np.stack(ringing_list, axis=0),
        "mode_ids": np.array(mode_ids, dtype=np.int32),
    }


def collect_exploration_dataset(
    cfg: ExploreConfig,
    n_episodes: int,
    base_seed: int,
    workers: int | None = None,
) -> dict[str, np.ndarray]:
    """Collect multi-episode music-free physical exploration transitions in parallel."""
    n_workers = cfg.workers if workers is None else int(workers)
    n_workers = max(1, min(n_workers, n_episodes))
    seeds = [base_seed + i for i in range(n_episodes)]

    if n_workers == 1:
        return _collect_worker_chunk((cfg, seeds, False))

    chunks: list[list[int]] = [[] for _ in range(n_workers)]
    for idx, s in enumerate(seeds):
        chunks[idx % n_workers].append(s)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        parts = list(pool.map(_collect_worker_chunk, [(cfg, ch, False) for ch in chunks if ch]))

    return {
        "obs": np.concatenate([p["obs"] for p in parts], axis=0),
        "actions": np.concatenate([p["actions"] for p in parts], axis=0),
        "tip_pos_rel": np.concatenate([p["tip_pos_rel"] for p in parts], axis=0),
        "forces": np.concatenate([p["forces"] for p in parts], axis=0),
        "local_strike_vel": np.concatenate([p["local_strike_vel"] for p in parts], axis=0),
        "local_onset": np.concatenate([p["local_onset"] for p in parts], axis=0),
        "local_ringing": np.concatenate([p["local_ringing"] for p in parts], axis=0),
        "mode_ids": np.concatenate([p["mode_ids"] for p in parts], axis=0),
    }


def save_dataset_npz(dataset: dict[str, np.ndarray], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **dataset)
    return out_path


def main() -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Collect Stage A music-free physical exploration dataset.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_EXPLORE_CONFIG_PATH))
    args = parser.parse_args()

    cfg = load_explore_config(args.config)
    out_dir = Path(cfg.output_dir)

    t0 = time.perf_counter()
    train_ds = collect_exploration_dataset(cfg, n_episodes=cfg.train_episodes, base_seed=cfg.train_seed)
    train_path = save_dataset_npz(train_ds, out_dir / "train.npz")
    t1 = time.perf_counter()

    eval_ds = collect_exploration_dataset(cfg, n_episodes=cfg.eval_episodes, base_seed=cfg.eval_seed)
    eval_path = save_dataset_npz(eval_ds, out_dir / "eval.npz")
    t2 = time.perf_counter()

    tr_strikes = int((train_ds["local_strike_vel"] > 0.01).sum())
    ev_strikes = int((eval_ds["local_strike_vel"] > 0.01).sum())
    print(
        f"Saved train ({train_ds['obs'].shape}, strikes={tr_strikes}) -> {train_path} in {t1 - t0:.1f}s\n"
        f"Saved eval  ({eval_ds['obs'].shape}, strikes={ev_strikes}) -> {eval_path} in {t2 - t1:.1f}s"
    )


if __name__ == "__main__":
    main()
