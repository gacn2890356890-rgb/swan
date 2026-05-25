"""
=============================================================================
Skill: pull — Pull an object toward the robot.

Grasps the object and moves it toward the robot base (negative Y direction),
or along a specified direction. Inverse operation of push.

Parameters:
  direction (list[float], optional): 2D pull direction [dx, dy]. Default toward base [0, -1]
  distance (float, optional): Pull distance in meters. Default 0.05
  force (float, optional): Grasping force before pulling. Default 10.0

Preconditions:
  - Object must be reachable and graspable
  - Pull direction must be valid 2D vector
  - Gripper must be open initially

Postconditions:
  - Object displaced toward pull direction
  - Gripper may be holding or released (configurable)

Returns:
  SkillResult with pull details

Example:
  >>> await pull.execute({"direction": [0, -1], "distance": 0.10})
  SkillResult(success=True, message="Pulled 0.10m toward base")
=============================================================================
"""

import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class PullSkill(PrimitiveSkill):
    """Grasp and pull an object toward the robot base or a specified direction."""

    def __init__(self, robot_interface=None, grasp_skill=None, release_skill=None, move_skill=None):
        super().__init__(
            name="pull",
            description="Pull an object toward a direction (grasp + move toward + release)",
            robot_interface=robot_interface,
        )
        self._grasp = grasp_skill
        self._release = release_skill
        self._move = move_skill

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        direction = params.get("direction", [0, -1])
        if len(direction) != 2:
            return False, f"Direction must be 2D vector, got {direction}"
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
            direction = params.get("direction", [0, -1])
            distance = params.get("distance", 0.05)
            force = params.get("force", 10.0)

            # If we have sub-skills, use the full grasp-pull-release sequence
            if self._grasp and self._move and self._release:
                # Grasp
                r = await self._grasp.execute({"force": force})
                if not r.success:
                    return SkillResult(False, f"Grasp failed: {r.message}", execution_time=time.time() - start)

                # Pull by moving in direction
                dx = direction[0] * distance
                dy = direction[1] * distance
                current_pose = {"x": 0, "y": 0, "z": 0.1}
                if self.robot:
                    pose = await self.robot.get_pose()
                    current_pose = pose

                r = await self._move.execute({
                    "x": current_pose["x"] + dx,
                    "y": current_pose["y"] + dy,
                    "z": current_pose["z"],
                })
                if not r.success:
                    return SkillResult(False, f"Pull move failed: {r.message}", execution_time=time.time() - start)

                # Release
                r = await self._release.execute({})
                if not r.success:
                    return SkillResult(False, f"Release failed: {r.message}", execution_time=time.time() - start)

            elif self.robot:
                # Direct robot call
                await self.robot.push(direction=[-d for d in direction], distance=distance)

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=f"Pulled {distance:.3f}m in [{direction[0]:.2f}, {direction[1]:.2f}]",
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
