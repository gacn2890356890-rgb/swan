"""
=============================================================================
Reflection & Self-Learning Module
Inspired by: Reflexion (Shinn et al.), RBS (Reflective Backtracking Search),
            Inner Monologue (Huang et al.)

Core mechanism: After each action, the agent performs self-critique.
Failures trigger backtracking and plan revision.
Successes are abstracted into semantic memory.
=============================================================================
"""

import json
import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from config.agent_config import AgentConfig


@dataclass
class ReflectionResult:
    """Output of a reflection step."""
    decision: str  # 'retry', 'replan', 'skip', 'abort', 'continue'
    analysis: str
    confidence_delta: float  # How much to adjust confidence
    learned_lesson: str
    suggested_fix: Optional[str] = None
    new_plan_steps: Optional[List[Dict]] = None


class ReflectionModule:
    """
    Self-reflection module that enables the agent to learn from failures
    and improve its planning over time.

    Implements the Reflective Backtracking Search (RBS) algorithm:
    1. Execute step → 2. Observe outcome → 3. Reflect → 4. Revise → 5. Retry
    """

    REFLECTION_PROMPT = """You are a robot self-reflection module. Analyze the execution outcome.

Task: {task}
Current step: {step_description} (confidence: {confidence})
Expected outcome: {expected}
Actual outcome: {actual}
Error (if any): {error}
Observation: {observation}

Analyze WHAT went wrong and WHY. Then decide:
- retry: Same step might work if re-attempted (e.g., grasp slipped)
- replan: Current plan is flawed, need new approach
- skip: This step isn't critical, move to next
- abort: Task cannot be completed safely

Also generate a "learned lesson" — a concise rule that should be remembered.

Respond in JSON:
{{
  "decision": "retry|replan|skip|abort",
  "analysis": "<root cause analysis>",
  "confidence_delta": -0.2,
  "learned_lesson": "<concise rule to remember>",
  "suggested_fix": "<specific fix for this step>",
  "new_plan_steps": [<only if decision=replan>]
}}"""

    SEMANTIC_ABSTRACTION_PROMPT = """You distill robot manipulation experiences into general knowledge.

Recent successful episodes:
{episodes}

Extract 1-2 general principles or patterns that apply across tasks.
Focus on manipulation strategies, common failure modes to avoid, or efficient approaches.

Respond in JSON:
{{
  "concepts": [
    {{
      "concept": "<short name>",
      "description": "<one sentence principle>",
      "confidence": 0.85
    }}
  ]
}}"""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.reflection_count = 0
        self.lessons_learned: List[str] = []

    def build_reflection_prompt(
        self,
        task: str,
        step_description: str,
        confidence: float,
        expected: str,
        actual: str,
        error: str,
        observation: str
    ) -> str:
        """Build reflection prompt."""
        return self.REFLECTION_PROMPT.format(
            task=task,
            step_description=step_description,
            confidence=confidence,
            expected=expected,
            actual=actual,
            error=error or "None",
            observation=observation
        )

    def build_abstraction_prompt(self, recent_episodes: str) -> str:
        """Build semantic abstraction prompt."""
        return self.SEMANTIC_ABSTRACTION_PROMPT.format(episodes=recent_episodes)

    def parse_reflection(self, response: str) -> ReflectionResult:
        """Parse LLM reflection response."""
        content = response.strip()
        if content.startswith('```'):
            parts = content.split('```')
            content = parts[1] if len(parts) > 1 else content
            if content.startswith('json'):
                content = content[4:]
        content = content.strip()

        data = json.loads(content)
        self.reflection_count += 1

        result = ReflectionResult(
            decision=data.get("decision", "retry"),
            analysis=data.get("analysis", ""),
            confidence_delta=data.get("confidence_delta", -0.1),
            learned_lesson=data.get("learned_lesson", ""),
            suggested_fix=data.get("suggested_fix"),
            new_plan_steps=data.get("new_plan_steps")
        )

        if result.learned_lesson:
            self.lessons_learned.append(result.learned_lesson)

        return result

    def parse_abstraction(self, response: str) -> List[Dict[str, Any]]:
        """Parse semantic abstraction response."""
        content = response.strip()
        if content.startswith('```'):
            parts = content.split('```')
            content = parts[1] if len(parts) > 1 else content
            if content.startswith('json'):
                content = content[4:]
        return json.loads(content.strip()).get("concepts", [])

    def evaluate_success(
        self,
        expected_outcome: str,
        actual_observation: str,
        reward: float
    ) -> Tuple[bool, str]:
        """
        Determine if a step was successful.
        Uses simple heuristics + reward signal.
        """
        if reward < 0:
            return False, f"Negative reward ({reward})"
        if reward < 0.3:
            return False, f"Low reward ({reward}), expected better outcome"
        if reward >= 0.7:
            return True, "High reward, step succeeded"

        # Default: moderate success
        return True, "Moderate success"

    def should_backtrack(
        self,
        consecutive_failures: int,
        plan_progress: float,
        total_steps: int
    ) -> bool:
        """
        Decide whether to backtrack to an earlier step.
        RBS heuristic: backtrack if stuck in a local failure loop.
        """
        if consecutive_failures >= 3:
            return True
        if plan_progress < 0.3 and consecutive_failures >= 2:
            return True
        return False

    def get_reflection_summary(self) -> Dict[str, Any]:
        """Get summary of all lessons learned."""
        return {
            "total_reflections": self.reflection_count,
            "lessons_count": len(self.lessons_learned),
            "recent_lessons": self.lessons_learned[-10:],
            "most_common_lesson": (
                max(set(self.lessons_learned), key=self.lessons_learned.count)
                if self.lessons_learned else None
            )
        }
