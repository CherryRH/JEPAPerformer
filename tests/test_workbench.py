"""Unit tests for the FastAPI + WebSocket 3D Workbench session and live primitive inference."""

from __future__ import annotations

from src.workbench.app import WorkbenchSession, create_app, load_workbench_config


def test_workbench_session_live_primitive_inference_and_resample() -> None:
    cfg = load_workbench_config("configs/workbench/default.yaml")
    session = WorkbenchSession(cfg)

    init_payload = session.get_init_payload()
    assert init_payload["spec"]["obs_dim"] == 166
    assert init_payload["spec"]["act_dim"] == 22
    assert "mixed_random" in init_payload["categories"]
    assert len(init_payload["episode"]["notes"]) >= 3

    old_seed = init_payload["episode"]["seed"]
    ep = session.resample_episode("velocity_gradients")
    assert ep["category"] == "velocity_gradients"
    assert ep["seed"] != old_seed

    session.running = True
    frame = session.step_frame()
    assert frame["type"] == "frame"
    assert "metrics" in frame and "frame_f1" in frame["metrics"]
    assert len(frame["key_depths"]) == 88
    assert len(frame["finger_forces"]) == 5


def test_workbench_fastapi_app_routes_registered() -> None:
    app = create_app("configs/workbench/default.yaml")
    paths = {r.path for r in app.routes}
    assert "/api/state" in paths
    assert "/api/checkpoint" in paths
    assert "/ws" in paths
