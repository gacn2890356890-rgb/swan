"""
=============================================================================
Skill: grasp — Close gripper to grasp an object.

Applies specified force to close the parallel-jaw gripper. Should be called
after moving to a position directly above the target object.

Parameters:
  force (float, optional): Grasping force in Newtons. Default 10.0, max 50.0

Preconditions:
  - Gripper must be open (not already holding an object)
  - End-effector must be positioned near the target object

Postconditions:
  - Gripper closed
  - Object held (if object was within grasp range)

Returns:
  SkillResult with grasping status

Example:
  >>> await grasp.execute({"force": 15.0})
  SkillResult(success=True, message="Grasped with force 15.0N")
=============================================================================
"""

import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class GraspSkill(PrimitiveSkill):
    """Close the parallel-jaw gripper with specified force to grasp an object."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="grasp",
            description="Close gripper to grasp an object",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        force = params.get("force", 10.0)
        if force <= 0 or force > 50.0:
            return False, f"Force {force}N out of valid range (0, 50]"
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            force = params.get("force", 10.0)
            if self.robot:
                await self.robot.close_gripper(force=force)

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=f"Grasped with force {force}N",
                data={"force": force, "gripper_state": "closed"},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
