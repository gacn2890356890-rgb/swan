"""
SWAN Primitive Skills — Atomic manipulation actions for LeRobot SO-ARM101.

Each skill inherits from PrimitiveSkill and implements:
  - check_preconditions(params) → (bool, str)
  - execute(params) → SkillResult
  - check_postconditions(params, result) → (bool, str)
"""

from .move_to import MoveToSkill
from .grasp import GraspSkill
from .release import ReleaseSkill
from .push import PushSkill
from .pull import PullSkill
from .rotate import RotateSkill
from .press import PressSkill
from .sweep import SweepSkill
from .tap import TapSkill

__all__ = [
    "MoveToSkill",
    "GraspSkill",
    "ReleaseSkill",
    "PushSkill",
    "PullSkill",
    "RotateSkill",
    "PressSkill",
    "SweepSkill",
    "TapSkill",
]
