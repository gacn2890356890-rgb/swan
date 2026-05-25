"""
=============================================================================
Skill Base Classes — Foundation for all primitive and composite skills.

Every skill in SWAN inherits from PrimitiveSkill and must implement:
  1. check_preconditions(params)  → (bool, reason_str)
  2. execute(params)              → SkillResult
  3. check_postconditions(params, result) → (bool, reason_str)

This contract ensures every action is safe, verifiable, and traceable.
=============================================================================
"""

import time
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class SkillResult:
    """Result of executing a skill.

    Attributes:
        success: Whether the skill executed successfully
        message: Human-readable description of the result
        data: Arbitrary structured data from the execution
        execution_time: Wall-clock time in seconds
    """
    success: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    execution_time: float = 0.0


class PrimitiveSkill:
    """Base class for all primitive manipulation skills.

    Each skill represents an atomic action the robot can perform.
    Skills track their own execution statistics for adaptive selection.

    Attributes:
        name: Unique skill identifier (e.g., "move_to", "grasp")
        description: One-line description of what the skill does
        robot: Reference to the RobotInterface for hardware control
        execution_count: Total number of execution attempts
        success_count: Number of successful executions
    """

    def __init__(
        self,
        name: str,
        description: str,
        robot_interface: Optional[object] = None,
    ):
        self.name = name
        self.description = description
        self.robot = robot_interface
        self.execution_count: int = 0
        self.success_count: int = 0

    # ------------------------------------------------------------------
    # Contract methods — override in subclasses
    # ------------------------------------------------------------------

    def check_preconditions(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        """Verify preconditions before execution.

        Args:
            params: Skill parameters (skill-specific)

        Returns:
            (ok, reason) tuple. ok=True means safe to execute.
        """
        return True, ""

    def check_postconditions(self, params: Dict[str, Any], result: Any) -> Tuple[bool, str]:
        """Verify postconditions after execution.

        Args:
            params: Original skill parameters
            result: The SkillResult returned by execute()

        Returns:
            (ok, reason) tuple. ok=True means expected outcome achieved.
        """
        return True, ""

    async def execute(self, params: Dict[str, Any]) -> SkillResult:
        """Execute the skill.

        Args:
            params: Skill-specific parameters

        Returns:
            SkillResult with success status and details

        Raises:
            NotImplementedError: Must be overridden in subclass
        """
        raise NotImplementedError(
            f"Skill '{self.name}' must implement execute()"
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @property
    def success_rate(self) -> float:
        """Empirical success rate. Returns 1.0 if never executed (optimistic prior)."""
        if self.execution_count == 0:
            return 1.0
        return self.success_count / self.execution_count

    def record_success(self):
        """Record a successful execution."""
        self.execution_count += 1
        self.success_count += 1

    def record_failure(self):
        """Record a failed execution."""
        self.execution_count += 1

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize skill metadata."""
        return {
            "name": self.name,
            "description": self.description,
            "execution_count": self.execution_count,
            "success_count": self.success_count,
            "success_rate": self.success_rate,
        }

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__}("
            f"name='{self.name}', "
            f"sr={self.success_rate:.0%}, "
            f"n={self.execution_count})>"
        )
