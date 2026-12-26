"""Core extensible abstractions for simulated musical instruments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NoteChannel:
    """Metadata for a single playable pitch/channel on an instrument."""

    index: int
    midi: int
    name: str
    is_active: bool = True
    is_black: bool = False
    finger_index: int | None = None
    finger_name: str | None = None
    keyboard_shortcut: str | None = None


@dataclass(frozen=True)
class NoteEvent:
    """A physical sound event emitted directly by MuJoCo instrument dynamics."""

    type: str  # "note_on" | "note_off"
    midi: int
    name: str
    key_index: int
    active_index: int | None
    velocity: float  # [0.0, 1.0] derived from physical impact speed
    time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "midi": self.midi,
            "name": self.name,
            "key_index": self.key_index,
            "active_index": self.active_index,
            "velocity": round(float(self.velocity), 4),
            "time": round(float(self.time), 4),
        }


@dataclass(frozen=True)
class InstrumentSpec:
    """Static specification of an instrument environment."""

    id: str
    name: str
    category: str
    description: str
    control_hz: float
    physics_dt: float
    obs_dim: int
    act_dim: int
    channels: list[NoteChannel]
    active_channels: list[NoteChannel]
    action_low: list[float]
    action_high: list[float]
    default_bpm: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "control_hz": self.control_hz,
            "physics_dt": self.physics_dt,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "default_bpm": self.default_bpm,
            "channels": [
                {
                    "index": c.index,
                    "midi": c.midi,
                    "name": c.name,
                    "is_active": c.is_active,
                    "is_black": c.is_black,
                    "finger_index": c.finger_index,
                    "finger_name": c.finger_name,
                    "keyboard_shortcut": c.keyboard_shortcut,
                }
                for c in self.channels
            ],
            "active_channels": [
                {
                    "index": c.index,
                    "midi": c.midi,
                    "name": c.name,
                    "finger_index": c.finger_index,
                    "finger_name": c.finger_name,
                    "keyboard_shortcut": c.keyboard_shortcut,
                }
                for c in self.active_channels
            ],
        }


@dataclass
class StepResult:
    """Result returned by one control step of an instrument environment."""

    obs: np.ndarray
    time: float
    note_events: list[NoteEvent] = field(default_factory=list)
    key_depths: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    active_key_depths: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    active_pressed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    finger_forces: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    info: dict[str, Any] = field(default_factory=dict)


class BaseInstrumentEnv(ABC):
    """Unified interface for all MuJoCo musical instrument environments.

    Future instruments (e.g., drums, marimba, 25-key piano, guitar) implement this
    interface and automatically work with the Web Workbench, trajectory recorder,
    and JEPA training pipeline.
    """

    @property
    @abstractmethod
    def spec(self) -> InstrumentSpec:
        """Return static metadata about this instrument."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> np.ndarray:
        """Reset physics state and return initial state observation."""

    @abstractmethod
    def step(self, action: np.ndarray) -> StepResult:
        """Advance simulation by one control step and emit physics-driven note events."""

    @abstractmethod
    def get_rest_action(self) -> np.ndarray:
        """Return a neutral resting action vector."""

    @abstractmethod
    def get_scene_descriptor(self) -> dict[str, Any]:
        """Return static 3D scene geometry/material graph for the Web Workbench."""

    @abstractmethod
    def get_frame_state(self) -> dict[str, Any]:
        """Return dynamic body poses and telemetry for the current simulation frame."""
