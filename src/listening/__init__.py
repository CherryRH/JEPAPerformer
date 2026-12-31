"""Listening-First acoustic reward and feedback utilities."""

from src.listening.config import (
    DEFAULT_LISTENING_REWARD_CONFIG_PATH,
    ListeningRewardConfig,
    load_listening_reward_config,
)
from src.listening.reward import (
    PRIVILEGED_CRITIC_DIM,
    HoldNoteJudge,
    ListeningRewardBreakdown,
    compute_listening_reward,
    compute_reach_potential,
)
from src.listening.tracker import ObsAcousticTracker

__all__ = [
    "DEFAULT_LISTENING_REWARD_CONFIG_PATH",
    "HoldNoteJudge",
    "ListeningRewardBreakdown",
    "ListeningRewardConfig",
    "ObsAcousticTracker",
    "PRIVILEGED_CRITIC_DIM",
    "compute_listening_reward",
    "compute_reach_potential",
    "load_listening_reward_config",
]
