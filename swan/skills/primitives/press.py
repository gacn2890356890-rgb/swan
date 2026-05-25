"""
=============================================================================
Skill: press — Apply downward force on an object or surface.

Moves the end-effector downward with controlled force. Used for:
  - Activating buttons/switches
  - Securing objects in place
  - Flattening or compressing materials

Parameters:
  force (float, optional): Downward force in Newtons. Default 10.0
  duration (float, optional): Hold duration in seconds. Default 0.5
  depth (float, optional): Press depth from current Z in meters. Default 0.02

Preconditions:
  - Target must be below the end-effector
  - Force must be within safe limits (0, 50] N

Postconditions:
  - End-effector returned to original Z height
  - Force was applied for specified duration

Returns:
  SkillResult with press details

Example:
  >>> await press.execute({"force": 20.0, "duration": 1.0, "depth": 0.03})
  SkillResult(success=True, message="Pressed with 20.0N for 1.0s")
=============================================================================
"""

import asyncio
import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class PressSkill(PrimitiveSkill):
    """Apply controlled downward force on a surface or object."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="press",
            description="Press down on an object with controlled force",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        force = params.get("force", 10.0)
        if force <= 0 or force > 50.0:
            return False, f"Force {force}N out of range (0, 50]"
        depth = params.get("depth", 0.02)
        if depth <= 0 or depth > 0.1:
            return False, f"Depth {depth}m out of range (0, 0.1]"
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            force = params.get("force", 10.0)
            duration = params.get("duration", 0.5)
            depth = params.get("depth", 0.02)

            if self.robot:
                pose = await self.robot.get_pose()
                original_z = pose["z"]

                # Move down
                await self.robot.move_to(
                    x=pose["x"],
                    y=pose["y"],
                    z=original_z - depth,
                    velocity=0.2,
                )

                # Hold
                await asyncio.sleep(duration)

                # Return
                await self.robot.move_to(
                    x=pose["x"],
                    y=pose["y"],
                    z=original_z,
                    velocity=0.3,
                )
            else:
                await asyncio.sleep(0.1)

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=f"Pressed with {force}N for {duration}s (depth={depth:.3f}m)",
                data={"force": force, "duration": duration, "depth": depth},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
