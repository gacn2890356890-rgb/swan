"""
=============================================================================
Skill: sweep — Sweep across a rectangular area.

Moves the end-effector in a systematic pattern to clear or collect objects
within a defined area. Useful for surface clearing, object collection, and
table organization tasks.

Parameters:
  area_start (list[float]): Starting corner [x, y] of sweep area
  area_end (list[float]): Ending corner [x, y] of sweep area
  z_height (float, optional): Height above table for sweeping. Default 0.05
  passes (int, optional): Number of sweep passes. Default 1
  velocity (float, optional): Sweep velocity. Default 0.3

Preconditions:
  - Area bounds must be within workspace
  - area_start and area_end define positive area (end > start for at least one axis)

Postconditions:
  - Objects within area displaced toward area_end
  - End-effector at final sweep position

Returns:
  SkillResult with sweep coverage details

Example:
  >>> await sweep.execute({"area_start": [-0.2, -0.2], "area_end": [0.2, 0.2], "passes": 2})
  SkillResult(success=True, message="Swept area [-0.2,-0.2] to [0.2,0.2] × 2 passes")
=============================================================================
"""

import asyncio
import time
from typing import Dict, Any, Tuple

from ..base import PrimitiveSkill, SkillResult


class SweepSkill(PrimitiveSkill):
    """Sweep across a rectangular area to clear or collect objects."""

    def __init__(self, robot_interface=None):
        super().__init__(
            name="sweep",
            description="Sweep an area (clear/collect objects in a rectangular region)",
            robot_interface=robot_interface,
        )

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        area_start = params.get("area_start", [0, 0])
        area_end = params.get("area_end", [0, 0])
        if len(area_start) != 2 or len(area_end) != 2:
            return False, "area_start and area_end must be 2D [x, y]"

        # Check within workspace
        for x, y in [area_start, area_end]:
            if abs(x) > 0.3 or abs(y) > 0.3:
                return False, f"Area point ({x:.3f},{y:.3f}) outside workspace"

        passes = params.get("passes", 1)
        if passes < 1 or passes > 10:
            return False, f"Passes {passes} out of range [1, 10]"

        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            area_start = params["area_start"]
            area_end = params["area_end"]
            z_height = params.get("z_height", 0.05)
            passes = params.get("passes", 1)
            velocity = params.get("velocity", 0.3)

            # Generate zig-zag sweep path
            xs, ys = area_start[0], area_start[1]
            xe, ye = area_end[0], area_end[1]

            sweep_lines = []
            y_step = (ye - ys) / max(passes * 3, 1)

            for p in range(passes):
                for i in range(4):  # 4 lines per pass
                    y = ys + y_step * (p * 4 + i)
                    if i % 2 == 0:
                        sweep_lines.append(((xs, y), (xe, y)))
                    else:
                        sweep_lines.append(((xe, y), (xs, y)))

            steps_executed = 0
            if self.robot:
                for (x1, y1), (x2, y2) in sweep_lines:
                    await self.robot.move_to(x=x1, y=y1, z=z_height, velocity=velocity)
                    await self.robot.move_to(x=x2, y=y2, z=z_height, velocity=velocity)
                    steps_executed += 2
            else:
                await asyncio.sleep(0.05 * len(sweep_lines))

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=(
                    f"Swept area [{area_start[0]:.2f},{area_start[1]:.2f}] → "
                    f"[{area_end[0]:.2f},{area_end[1]:.2f}] × {passes} passes "
                    f"({len(sweep_lines)} lines)"
                ),
                data={
                    "area_start": area_start,
                    "area_end": area_end,
                    "passes": passes,
                    "lines": len(sweep_lines),
                    "steps": steps_executed,
                },
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
