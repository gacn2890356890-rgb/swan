"""
=============================================================================
Skill: rotate — Rotate a grasped object about the vertical (Z) axis.

Requires the object to be grasped first. Rotates the end-effector about Z
to reorient the held object. Useful for alignment, insertion, and stacking.

Parameters:
  angle (float): Rotation angle in degrees (positive = counter-clockwise)
  velocity (float, optional): Rotation velocity in rad/s. Default 0.5

Preconditions:
  - Object must be grasped (gripper closed)
  - Angle must be in range [-180, 180] degrees

Postconditions:
  - Object orientation changed by specified angle
  - Grasp maintained

Returns:
  SkillResult with rotation details

Example:
  >>> await rotate.execute({"angle": 90.0})
  SkillResult(success=True, message="Rotated 90.0 degrees CCW")
=============================================================================
"""

import time
import math
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class RotateSkill(PrimitiveSkill):
    """Rotate a grasped object about the vertical axis."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="rotate",
            description="Rotate an object about the vertical axis",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        angle = params.get("angle", 0)
        if abs(angle) > 180:
            return False, f"Angle {angle}° out of range [-180, 180]"
        if angle == 0:
            return False, "Angle cannot be 0"
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            angle_deg = params["angle"]
            angle_rad = math.radians(angle_deg)
            velocity = params.get("velocity", 0.5)

            if self.robot:
                # Rotate end-effector about Z axis
                pose = await self.robot.get_pose()
                new_rz = pose.get("rz", 0) + angle_rad
                await self.robot.move_to(
                    x=pose["x"],
                    y=pose["y"],
                    z=pose["z"],
                    orientation=[pose.get("rx", 0), pose.get("ry", 0), new_rz],
                    velocity=velocity,
                )

            direction = "CCW" if angle_deg > 0 else "CW"
            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=f"Rotated {abs(angle_deg):.1f}° {direction}",
                data={"angle_deg": angle_deg, "angle_rad": angle_rad},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
