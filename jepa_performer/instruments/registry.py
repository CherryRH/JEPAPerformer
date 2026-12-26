"""Registry of available simulated musical instruments."""

from __future__ import annotations

from typing import Callable

from jepa_performer.core.instrument import BaseInstrumentEnv
from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv


INSTRUMENT_FACTORIES: dict[str, Callable[[], BaseInstrumentEnv]] = {
    "piano_88key": Piano88KeyEnv,
}


def list_instruments() -> list[dict]:
    """Return specs for all registered instruments."""
    result = []
    for factory in INSTRUMENT_FACTORIES.values():
        env = factory()
        result.append(env.spec.to_dict())
    return result


def create_instrument(instrument_id: str = "piano_88key") -> BaseInstrumentEnv:
    """Instantiate a registered instrument environment by ID."""
    if instrument_id not in INSTRUMENT_FACTORIES:
        available = ", ".join(sorted(INSTRUMENT_FACTORIES.keys()))
        raise KeyError(f"Unknown instrument '{instrument_id}'. Available: {available}")
    return INSTRUMENT_FACTORIES[instrument_id]()
