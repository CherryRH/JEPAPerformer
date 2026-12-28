"""Server handler and 88-key SimSession integration tests."""

from __future__ import annotations

from jepa_performer.server.app import SimSession, api_instruments, api_jepa_status, api_repertoire, health


def test_rest_handlers() -> None:
    assert health()["status"] == "ok"

    insts = api_instruments()["instruments"]
    assert [i["id"] for i in insts] == ["piano_88key"]

    pieces = api_repertoire()["pieces"]
    assert len(pieces) >= 20

    status = api_jepa_status()
    assert status["instrument_id"] == "piano_88key"


def test_sim_session_init_and_step() -> None:
    session = SimSession("piano_88key")
    init_payload = session.get_init_payload()
    assert init_payload["type"] == "init"
    assert init_payload["spec"]["id"] == "piano_88key"
    assert len(init_payload["scene"]["bodies"]) > 88

    frame = session.step_once()
    assert frame["type"] == "frame"
    assert len(frame["key_depths"]) == 88
