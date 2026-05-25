"""
=============================================================================
Composite Skill: pick_place — Full pick-and-place operation.

Composed from: move_to + grasp + move_to + release (4 primitives).
The most commonly used composite skill in manipulation tasks.

Parameters:
  from_pos (list[float]): Pick location [x, y, z] in meters
  to_pos (list[float]): Place location [x, y, z] in meters
  force (float, optional): Grasping force in Newtons. Default 10.0

Preconditions (inherited from sub-skills):
  - from_pos and to_pos must be within workspace bounds
  - Object must exist at from_pos

Postconditions:
  - Object relocated from from_pos to to_pos
  - Gripper open (object released)

Flow:
  1. move_to(above from_pos)   — approach from above
  2. move_to(at from_pos)      — descend to object
  3. grasp(object)              — close gripper
  4. move_to(above from_pos)   — lift object
  5. move_to(above to_pos)     — transport
  6. release()                  — place object

Returns:
  SkillResult with pick and place coordinates

Example:
  >>> await pick_place.execute({
  ...     "from_pos": [0.1, 0.2, 0.05],
  ...     "to_pos": [-0.1, -0.2, 0.05],
  ...     "force": 12.0
  ... })
  SkillResult(success=True, message="Picked from [...] and placed at [...]")
=============================================================================
"""

import time
from typing import Dict, Any, Tuple, Optional

from ..base import PrimitiveSkill, SkillResult


class PickPlaceSkill(PrimitiveSkill):
    """Full pick-and-place: approach → grasp → lift → transport → release."""

    def __init__(
        self,
        robot_interface=None,
        move_skill: Optional[PrimitiveSkill] = None,
        grasp_skill: Optional[PrimitiveSkill] = None,
        release_skill: Optional[PrimitiveSkill] = None,
    ):
        super().__init__(
            name="pick_place",
            description="Pick object from one location and place at another",
            robot_interface=robot_interface,
        )
        self.move = move_skill
        self.grasp = grasp_skill
        self.release = release_skill

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        from_pos = params.get("from_pos")
        to_pos = params.get("to_pos")

        if not from_pos or not to_pos:
            return False, "Both from_pos and to_pos are required"
        if len(from_pos) != 3 or len(to_pos) != 3:
            return False, "from_pos and to_pos must be [x, y, z]"

        for name, pos in [("from_pos", from_pos), ("to_pos", to_pos)]:
            if abs(pos[0]) > 0.3 or abs(pos[1]) > 0.3:
                return False, f"{name} ({pos}) outside XY workspace"
            if pos[2] < 0 or pos[2] > 0.4:
                return False, f"{name} Z={pos[2]} outside Z workspace"

        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        if not result.success:
            return False, result.message
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        start = time.time()
        try:
            from_pos = params["from_pos"]
            to_pos = params["to_pos"]
            force = params.get("force", 10.0)

            LIFT_HEIGHT = 0.10   # How high to lift after grasping
            APPROACH_OFFSET = 0.05  # How high above target before descending

            # Step 1: Move above pick location
            r = await self.move.execute({
                "x": from_pos[0], "y": from_pos[1],
                "z": from_pos[2] + APPROACH_OFFSET,
            })
            if not r.success:
                return SkillResult(False, f"Approach pick failed: {r.message}",
                                   execution_time=time.time() - start)

            # Step 2: Descend to object
            r = await self.move.execute({
                "x": from_pos[0], "y": from_pos[1], "z": from_pos[2],
            })
            if not r.success:
                return SkillResult(False, f"Descend to pick failed: {r.message}",
                                   execution_time=time.time() - start)

            # Step 3: Grasp
            r = await self.grasp.execute({"force": force})
            if not r.success:
                return SkillResult(False, f"Grasp failed: {r.message}",
                                   execution_time=time.time() - start)

            # Step 4: Lift
            r = await self.move.execute({
                "x": from_pos[0], "y": from_pos[1],
                "z": from_pos[2] + LIFT_HEIGHT,
            })

            # Step 5: Move above place location
            r = await self.move.execute({
                "x": to_pos[0], "y": to_pos[1],
                "z": to_pos[2] + APPROACH_OFFSET,
            })
            if not r.success:
                return SkillResult(False, f"Transport failed: {r.message}",
                                   execution_time=time.time() - start)

            # Step 6: Descend to place
            r = await self.move.execute({
                "x": to_pos[0], "y": to_pos[1], "z": to_pos[2],
            })

            # Step 7: Release
            r = await self.release.execute({})
            if not r.success:
                return SkillResult(False, f"Release failed: {r.message}",
                                   execution_time=time.time() - start)

            # Step 8: Retract
            await self.move.execute({
                "x": to_pos[0], "y": to_pos[1],
                "z": to_pos[2] + LIFT_HEIGHT,
            })

            self.execution_count += 1
            self.success_count += 1
            return SkillResult(
                success=True,
                message=(
                    f"Picked from [{from_pos[0]:.2f},{from_pos[1]:.2f},{from_pos[2]:.2f}] "
                    f"→ placed at [{to_pos[0]:.2f},{to_pos[1]:.2f},{to_pos[2]:.2f}]"
                ),
                data={"from_pos": from_pos, "to_pos": to_pos, "force": force},
                execution_time=time.time() - start,
            )
        except Exception as e:
            self.execution_count += 1
            return SkillResult(
                success=False,
                message=str(e),
                execution_time=time.time() - start,
            )
