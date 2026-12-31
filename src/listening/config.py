"""Configuration schema and YAML loader for the Listening-First reward module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_LISTENING_REWARD_CONFIG_PATH = Path("configs/listening/reward_base.yaml")


@dataclass(frozen=True)
class ListeningRewardConfig:
    """Explicit hyperparameters for the three-principle real-physics listening reward."""

    onset_tol_sec: float = 0.050
    w_onset: float = 3.0
    w_vel_err: float = 0.6
    w_extra_onset: float = 2.0
    w_sustain_hit: float = 1.0
    w_sustain_wrong: float = 1.2
    w_precontact_wrong: float = 0.0
    precontact_lead_sec: float = 0.04
    w_reach: float = 1.5
    reach_gamma: float = 0.96
    reach_half_span_m: float = 0.055
    reach_scale_m: float = 0.1652
    w_smooth: float = 0.25
    w_rest_effort: float = 0.05
    w_crossing: float = 0.0
    min_tip_sep_m: float = 0.014
    # Event-level continuous acoustic note judgement mode (4 irreducible principles)
    use_hold_game_judge: bool = False
    head_tol_sec: float = 0.065
    late_tol_sec: float = 0.140
    late_head_score: float = 0.20
    tail_tol_sec: float = 0.075
    tail_max_dur_frac: float = 0.45
    w_head: float = 5.0
    w_hold_step: float = 1.4
    w_miss: float = 2.2
    w_overhang_step: float = 1.5


def load_listening_reward_config(
    path: str | Path = DEFAULT_LISTENING_REWARD_CONFIG_PATH,
) -> ListeningRewardConfig:
    """Load ListeningRewardConfig from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ListeningRewardConfig(
        onset_tol_sec=float(raw.get("onset_tol_sec", raw.get("head_tol_sec", 0.050))),
        w_onset=float(raw.get("w_onset", raw.get("w_head", 3.0))),
        w_vel_err=float(raw["w_vel_err"]),
        w_extra_onset=float(raw["w_extra_onset"]),
        w_sustain_hit=float(raw.get("w_sustain_hit", 1.0)),
        w_sustain_wrong=float(raw.get("w_sustain_wrong", raw.get("w_overhang_step", 1.2))),
        w_precontact_wrong=float(raw.get("w_precontact_wrong", 0.0)),
        precontact_lead_sec=float(raw.get("precontact_lead_sec", 0.04)),
        w_reach=float(raw["w_reach"]),
        reach_gamma=float(raw["reach_gamma"]),
        reach_half_span_m=float(raw["reach_half_span_m"]),
        reach_scale_m=float(raw["reach_scale_m"]),
        w_smooth=float(raw["w_smooth"]),
        w_rest_effort=float(raw["w_rest_effort"]),
        w_crossing=float(raw.get("w_crossing", 0.0)),
        min_tip_sep_m=float(raw.get("min_tip_sep_m", 0.014)),
        use_hold_game_judge=bool(raw.get("use_hold_game_judge", False)),
        head_tol_sec=float(raw.get("head_tol_sec", 0.065)),
        late_tol_sec=float(raw.get("late_tol_sec", 0.140)),
        late_head_score=float(raw.get("late_head_score", 0.20)),
        tail_tol_sec=float(raw.get("tail_tol_sec", 0.075)),
        tail_max_dur_frac=float(raw.get("tail_max_dur_frac", 0.45)),
        w_head=float(raw.get("w_head", 5.0)),
        w_hold_step=float(raw.get("w_hold_step", 1.4)),
        w_miss=float(raw.get("w_miss", 2.2)),
        w_overhang_step=float(raw.get("w_overhang_step", 1.5)),
    )
