"""
=============================================================================
Skill Manager — Primitive & Composite Skill Execution
Inspired by: Voyager skill library (Wang et al.), Code-as-Policies (Liang et al.)

Skills are executable Python code with pre/post-conditions.
The agent can compose, verify, and learn new skills autonomously.
=============================================================================
"""

import ast
import time
import inspect
from typing import Dict, Any, Optional, List, Callable

from .base import PrimitiveSkill, SkillResult
from .primitives.move_to import MoveToSkill
from .primitives.grasp import GraspSkill
from .primitives.release import ReleaseSkill
from .primitives.push import PushSkill
from .primitives.pull import PullSkill
from .primitives.rotate import RotateSkill
from .primitives.press import PressSkill
from .primitives.sweep import SweepSkill
from .primitives.tap import TapSkill
from .composites.pick_place import PickPlaceSkill


class SkillManager:
    """
    Manages the skill library: primitives + learned composites.
    Handles skill discovery, composition, and autonomous code generation.

    Skills are organized in three tiers:
      1. Primitives — 9 atomic manipulation actions (hardcoded)
      2. Built-in Composites — pick_place (composed from primitives)
      3. Learned Composites — auto-generated via LLM (stored as code strings)
    """

    CODE_GENERATION_SYSTEM = """You are a robot skill programmer. Write Python code for a new robot manipulation skill.

Available robot API:
- robot.move_to(x, y, z, orientation=[rx,ry,rz], velocity=0.5)
- robot.close_gripper(force=10.0)
- robot.open_gripper()
- robot.get_pose() -> {"x":float,"y":float,"z":float,"rx":float,"ry":float,"rz":float}
- robot.get_image() -> base64_jpeg
- robot.is_grasping() -> bool

Write a single async function with type hints. Include pre/post-condition checks.
Respond ONLY with the Python code inside ```python ... ```."""

    def __init__(self, config=None, robot_interface=None):
        self.config = config
        self.robot = robot_interface

        # All registered skills (primitives + composites)
        self.primitives: Dict[str, PrimitiveSkill] = {}

        # Learned composite skills (name → Python code string)
        self.composite_skills: Dict[str, str] = {}

        # Initialize
        self._register_primitives()

    def _register_primitives(self):
        """Register all 10 built-in skills (9 primitives + 1 composite)."""
        # Atomic primitives
        move = MoveToSkill(self.robot)
        grasp = GraspSkill(self.robot)
        release = ReleaseSkill(self.robot)
        push = PushSkill(self.robot)

        # Primitives with sub-skill dependencies
        pull = PullSkill(self.robot, grasp_skill=grasp, release_skill=release, move_skill=move)
        rotate = RotateSkill(self.robot)
        press = PressSkill(self.robot)
        sweep = SweepSkill(self.robot)
        tap = TapSkill(self.robot)

        # Composite skill
        pick_place = PickPlaceSkill(self.robot, move_skill=move, grasp_skill=grasp, release_skill=release)

        all_skills = [move, grasp, release, push, pull, rotate, press, sweep, tap, pick_place]
        for skill in all_skills:
            self.primitives[skill.name] = skill

    # ------------------------------------------------------------------
    # Skill Access
    # ------------------------------------------------------------------

    def get_skill(self, name: str) -> Optional[PrimitiveSkill]:
        """Get a skill by name. Searches primitives first, then composites."""
        if name in self.primitives:
            return self.primitives[name]
        return None

    def list_available_skills(self) -> List[Dict[str, Any]]:
        """List all available skills with metadata."""
        skills = []
        for name, skill in self.primitives.items():
            skills.append({
                "name": name,
                "description": skill.description,
                "type": "primitive" if name != "pick_place" else "composite",
                "success_rate": skill.success_rate,
                "execution_count": skill.execution_count,
            })
        for name, code in self.composite_skills.items():
            skills.append({
                "name": name,
                "description": code.split('\n')[0].replace('#', '').strip(),
                "type": "composite",
                "success_rate": None,
            })
        return skills

    def get_skill_names(self) -> List[str]:
        """Get all available skill names."""
        names = list(self.primitives.keys())
        names.extend(self.composite_skills.keys())
        return names

    # ------------------------------------------------------------------
    # Composite Skill Generation
    # ------------------------------------------------------------------

    def generate_composite_skill_code(
        self,
        skill_name: str,
        description: str,
        example_usage: str,
    ) -> str:
        """
        Generate the prompt for LLM to write a new composite skill.

        Args:
            skill_name: Name for the new skill (snake_case)
            description: What the skill should do
            example_usage: Example of how to call it

        Returns:
            Prompt string to send to the LLM
        """
        available_primitives = ", ".join(self.primitives.keys())
        return f"""# New skill: {skill_name}
# Description: {description}
# Example: {example_usage}
# Available primitives: {available_primitives}

Write the execute() method body for this skill using the available robot API.
The skill should handle edge cases and return a SkillResult.

Use the compose pattern:
  result = await self.{available_primitives.split(',')[0]}.execute(params)
  if not result.success: return SkillResult(False, ...)
"""

    def register_composite(self, name: str, code: str):
        """Register a newly generated composite skill."""
        self.composite_skills[name] = code

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Get aggregate skill library statistics."""
        primitive_stats = {
            name: skill.to_dict() for name, skill in self.primitives.items()
        }

        total_executions = sum(s.execution_count for s in self.primitives.values())
        total_successes = sum(s.success_count for s in self.primitives.values())
        overall_sr = total_successes / max(total_executions, 1)

        best_skill = max(self.primitives.values(), key=lambda s: s.success_rate)
        worst_skill = min(self.primitives.values(), key=lambda s: s.success_rate)

        return {
            "primitive_count": len(self.primitives),
            "composite_count": len(self.composite_skills),
            "total_skills": len(self.primitives) + len(self.composite_skills),
            "total_executions": total_executions,
            "overall_success_rate": overall_sr,
            "best_skill": best_skill.name,
            "worst_skill": worst_skill.name,
            "primitives": primitive_stats,
        }
