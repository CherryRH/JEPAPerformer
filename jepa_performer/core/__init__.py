"""Core abstractions for simulated musical instruments and trajectory recording."""

from jepa_performer.core.instrument import BaseInstrumentEnv, InstrumentSpec, NoteChannel, NoteEvent, StepResult

__all__ = [
    "BaseInstrumentEnv",
    "InstrumentSpec",
    "NoteChannel",
    "NoteEvent",
    "StepResult",
]
