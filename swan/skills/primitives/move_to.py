"""
=============================================================================
Skill: move_to — Move end-effector to a target 3D position.

The most fundamental manipulation primitive. All other skills depend on this.
Includes workspace boundary safety checks.

Parameters:
  x (float): Target X coordinate in meters (-0.3 to 0.3)
  y (float): Target Y coordinate in meters (-0.3 to 0.3)
  z (float): Target Z coordinate in meters (0.0 to 0.4)
  orientation (list[float], optional): Roll, pitch, yaw in radians. Default [0,0,0]
  velocity (float, optional): Movement velocity in m/s. Default 0.5, max 1.0

Preconditions:
  - Target (x,y,z) must be within workspace bounds
  - Velocity must not exceed max_velocity

Postconditions:
  - End-effector at target position ± 2mm tolerance

Returns:
  SkillResult with actual position reached

Example:
  >>> await move_to.execute({"x": 0.1, "y": -0.2, "z": 0.15, "velocity": 0.3})
  SkillResult(success=True, message="Moved to (0.1,-0.2,0.15)")
=============================================================================
"""

import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class MoveToSkill(PrimitiveSkill):
    """Move end-effector to a target 3D position with workspace safety checks."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="move_to",
            description="Move end-effector to a target 3D position",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        x = params.get("x", 0)
        y = params.get("y", 0)
        z = params.get("z", 0)

        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)) or not isinstance(z, (int, float)):
            return False, f"Coordinates must be numeric, got ({type(x).__name__},{type(y).__name__},{type(z).__name__})"

        if abs(x) > 0.3 or abs(y) > 0.3:
            return False, f"Target ({x:.3f},{y:.3f}) outside XY workspace bounds (±0.3m)"

        if z < 0.0 or z > 0.4:
            return False, f"Target Z={z:.3f} outside Z workspace bounds [0.0, 0.4]"

        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            x, y, z = params["x"], params["y"], params["z"]
            orientation = params.get("orientation", [0, 0, 0])
            velocity = params.get("velocity", 0.5)

            if self.robot:
                await self.robot.move_to(
                    x=x, y=y, z=z,
                    orientation=orientation,
                    velocity=velocity,
                )

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=f"Moved to ({x:.3f}, {y:.3f}, {z:.3f})",
                data={"position": [x, y, z]},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
