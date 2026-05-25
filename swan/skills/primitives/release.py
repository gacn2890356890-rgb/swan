"""
=============================================================================
Skill: release — Open gripper to release a held object.

Opens the parallel-jaw gripper fully, releasing any held object.
Typically paired with grasp in pick-and-place sequences.

Parameters:
  (none)

Preconditions:
  - Gripper should be holding an object (soft check)

Postconditions:
  - Gripper fully open
  - Object released at current position

Returns:
  SkillResult with release status

Example:
  >>> await release.execute({})
  SkillResult(success=True, message="Released object")
=============================================================================
"""

import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class ReleaseSkill(PrimitiveSkill):
    """Open the gripper fully to release a held object."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="release",
            description="Open gripper to release object",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            if self.robot:
                await self.robot.open_gripper()

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message="Released object",
                data={"gripper_state": "open"},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
