"""
=============================================================================
SWAN Skill Library — Hierarchical manipulation skills for LeRobot SO-ARM101.

Structure:
  skills/
  ├── base.py                  # PrimitiveSkill base class + SkillResult
  ├── skill_manager.py         # SkillManager (registration, composition, code gen)
  ├── primitives/              # 9 atomic skills
  │   ├── move_to.py           #  1. Move end-effector to target position
  │   ├── grasp.py             #  2. Close gripper to grasp object
  │   ├── release.py           #  3. Open gripper to release object
  │   ├── push.py              #  4. Push object in direction
  │   ├── pull.py              #  5. Pull object toward robot
  │   ├── rotate.py            #  6. Rotate grasped object about Z axis
  │   ├── press.py             #  7. Apply downward force
  │   ├── sweep.py             #  8. Sweep across rectangular area
  │   └── tap.py               #  9. Light momentary contact
  └── composites/              # Multi-step skills
      └── pick_place.py        #  Full pick-and-place (move+grasp+move+release)

Design principles:
  - Every skill has pre/post-condition verification
  - Skills track execution statistics for adaptive selection
  - Composite skills can be auto-generated via LLM code synthesis
  - All skills are async for concurrent execution
=============================================================================
"""

from .base import PrimitiveSkill, SkillResult
from .skill_manager import SkillManager
from .primitives import (
    MoveToSkill,
    GraspSkill,
    ReleaseSkill,
    PushSkill,
    PullSkill,
    RotateSkill,
    PressSkill,
    SweepSkill,
    TapSkill,
)
from .composites import PickPlaceSkill

__all__ = [
    # Base
    "PrimitiveSkill",
    "SkillResult",
    # Manager
    "SkillManager",
    # Primitives (9 atomic skills)
    "MoveToSkill",
    "GraspSkill",
    "ReleaseSkill",
    "PushSkill",
    "PullSkill",
    "RotateSkill",
    "PressSkill",
    "SweepSkill",
    "TapSkill",
    # Composites
    "PickPlaceSkill",
]
