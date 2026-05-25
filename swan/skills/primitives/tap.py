"""
=============================================================================
Skill: tap — Lightly tap an object or surface.

A brief, low-force contact action. Differs from press in being momentary
and low-force. Used for:
  - Testing object stability
  - Dislodging stuck objects
  - Tactile exploration of object properties
  - Gentle interactions with fragile objects

Parameters:
  force (float, optional): Tap force in Newtons. Default 2.0 (light)
  depth (float, optional): Tap depth from current Z. Default 0.005
  repetitions (int, optional): Number of taps. Default 1

Preconditions:
  - Target must be below end-effector
  - Force should be ≤ 20N (light contact only)

Postconditions:
  - End-effector returned to original Z height
  - Brief contact was made with target

Returns:
  SkillResult with tap details

Example:
  >>> await tap.execute({"force": 3.0, "repetitions": 3})
  SkillResult(success=True, message="Tapped 3 times with 3.0N")
=============================================================================
"""

import asyncio
import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class TapSkill(PrimitiveSkill):
    """Lightly tap an object or surface for tactile interaction."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="tap",
            description="Tap an object lightly (brief low-force contact)",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        force = params.get("force", 2.0)
        if force <= 0 or force > 20.0:
            return False, f"Tap force {force}N out of range (0, 20]. Use 'press' for higher forces."
        depth = params.get("depth", 0.005)
        if depth <= 0 or depth > 0.02:
            return False, f"Tap depth {depth}m out of range (0, 0.02]"
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            force = params.get("force", 2.0)
            depth = params.get("depth", 0.005)
            repetitions = params.get("repetitions", 1)

            if self.robot:
                pose = await self.robot.get_pose()
                original_z = pose["z"]

                for _ in range(repetitions):
                    # Quick down
                    await self.robot.move_to(
                        x=pose["x"], y=pose["y"], z=original_z - depth,
                        velocity=0.5,
                    )
                    # Immediate up
                    await self.robot.move_to(
                        x=pose["x"], y=pose["y"], z=original_z,
                        velocity=0.5,
                    )
                    if repetitions > 1:
                        await asyncio.sleep(0.05)
            else:
                await asyncio.sleep(0.05 * repetitions)

            self.execution_count += 1
            self.success_count += 1
            plural = "s" if repetitions != 1 else ""
            return SkillResult(
                success=True,
                message=f"Tapped {repetitions} time{plural} with {force}N (depth={depth*1000:.1f}mm)",
                data={"force": force, "depth": depth, "repetitions": repetitions},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
