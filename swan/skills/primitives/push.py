"""
=============================================================================
Skill: push — Push an object in a specified direction.

Makes contact with an object and displaces it along the given direction vector.
Useful for repositioning objects, clearing paths, and sorting tasks.

Parameters:
  direction (list[float]): 2D direction vector [dx, dy] in meters
  distance (float, optional): Push distance in meters. Default 0.05
  velocity (float, optional): Push velocity in m/s. Default 0.3

Preconditions:
  - Robot must be positioned at the object's edge
  - Direction must be a valid 2D vector

Postconditions:
  - Object displaced by approximately distance in direction

Returns:
  SkillResult with push details

Example:
  >>> await push.execute({"direction": [0.1, 0], "distance": 0.08})
  SkillResult(success=True, message="Pushed 0.08m in [0.1, 0]")
=============================================================================
"""

import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class PushSkill(PrimitiveSkill):
    """Push an object along a direction vector by a given distance."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="push",
            description="Push an object in a direction",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        direction = params.get("direction", [0, 0])
        if len(direction) != 2:
            return False, f"Direction must be 2D vector [dx, dy], got {direction}"
        if direction == [0, 0]:
            return False, "Direction cannot be zero vector"
        distance = params.get("distance", 0.05)
        if distance <= 0 or distance > 0.3:
            return False, f"Distance {distance} out of range (0, 0.3]"
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            direction = params.get("direction", [0, 0])
            distance = params.get("distance", 0.05)
            if self.robot:
                await self.robot.push(direction=direction, distance=distance)

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=f"Pushed {distance:.3f}m in [{direction[0]:.2f}, {direction[1]:.2f}]",
                data={"direction": direction, "distance": distance},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
