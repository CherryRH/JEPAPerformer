"""Explicit data contracts decoupling Tier-1 musical intent from Tier-2 embodied execution."""

from src.contracts.types import (
    GOAL_FEATURE_DIM,
    HEARD_FEATURE_DIM,
    GoalHorizonConfig,
    HeardSoundConfig,
    KeyStrokeCommand,
    NoteEvent,
    ObsLayout,
    SoundEventRecord,
    StepResult,
    encode_goal_horizon,
    encode_heard_sound,
)

__all__ = [
    "GOAL_FEATURE_DIM",
    "HEARD_FEATURE_DIM",
    "GoalHorizonConfig",
    "HeardSoundConfig",
    "KeyStrokeCommand",
    "NoteEvent",
    "ObsLayout",
    "SoundEventRecord",
    "StepResult",
    "encode_goal_horizon",
    "encode_heard_sound",
]
