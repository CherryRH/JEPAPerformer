"""Stage B Goal-Conditioned Embodied Controller trained via Differentiable Latent Imagination."""

from src.controller.config import ControllerConfig, load_controller_config
from src.controller.policy import GoalConditionedTokenController

__all__ = [
    "ControllerConfig",
    "GoalConditionedTokenController",
    "load_controller_config",
]
