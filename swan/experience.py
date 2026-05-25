"""
=============================================================================
Experience Learning Module — Lifelong Learning from Interactions
Inspired by: Voyager (Wang et al.), DreamerV3 (Hafner et al.),
            RLPD (Ball et al.), EfficientZero (Ye et al.)

Implements:
  1. Success/Failure pattern extraction
  2. Automatic curriculum generation (difficulty scaling)
  3. Experience replay with prioritized sampling
  4. Cross-task generalization (transfer learning via skill composition)
=============================================================================
"""

import json
import time
import random
import math
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
from config.agent_config import AgentConfig


@dataclass
class Experience:
    """Single learning experience."""
    task: str
    plan: List[str]
    outcome: str  # 'success', 'failure', 'partial'
    reward: float
    steps_executed: int
    total_steps: int
    time_taken: float
    lessons: List[str]
    embedding: Optional[List[float]] = None
    timestamp: float = field(default_factory=time.time)
    priority: float = 1.0  # For prioritized replay


class ExperienceBuffer:
    """
    Prioritized experience replay buffer for embodied learning.
    Higher priority = more surprising or informative experiences.
    """

    def __init__(self, capacity: int = 1000, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha  # Prioritization exponent
        self.buffer: deque = deque(maxlen=capacity)
        self.priorities: deque = deque(maxlen=capacity)

    def add(self, exp: Experience):
        """Add experience with priority based on surprise/error magnitude."""
        # Compute priority: higher for failures and surprising outcomes
        if exp.outcome == 'failure':
            base_priority = 2.0
        elif exp.outcome == 'partial':
            base_priority = 1.5
        else:
            base_priority = 0.5

        # Boost priority for experiences with lessons learned
        if exp.lessons:
            base_priority *= 1.5

        # TD-error proxy: reward deviation from expected
        expected_reward = exp.steps_executed / max(exp.total_steps, 1)
        surprise = abs(exp.reward - expected_reward)
        priority = base_priority + surprise

        self.buffer.append(exp)
        self.priorities.append(priority)

    def sample(self, batch_size: int) -> List[Experience]:
        """Sample batch with prioritization."""
        if len(self.buffer) == 0:
            return []

        priorities = np.array(list(self.priorities))
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), min(batch_size, len(self.buffer)), p=probs, replace=False)

        return [self.buffer[i] for i in indices]

    def sample_recent(self, n: int) -> List[Experience]:
        """Get n most recent experiences."""
        items = list(self.buffer)[-n:]
        return list(reversed(items))

    def get_success_rate(self, task_filter: Optional[str] = None) -> float:
        """Get success rate, optionally filtered by task."""
        experiences = list(self.buffer)
        if task_filter:
            experiences = [e for e in experiences if task_filter in e.task]

        if not experiences:
            return 0.0

        successes = sum(1 for e in experiences if e.outcome == 'success')
        return successes / len(experiences)

    def __len__(self) -> int:
        return len(self.buffer)


class CurriculumGenerator:
    """
    Automatic curriculum learning — progressively scales task difficulty.
    Inspired by Voyager's automatic curriculum and PLR (Prioritized Level Replay).
    """

    DIFFICULTY_LEVELS = {
        1: "single object, no obstacles, large tolerance",
        2: "single object, no obstacles, normal tolerance",
        3: "single object, with distractor objects",
        4: "two objects, sequential manipulation",
        5: "two objects, coordinated manipulation",
        6: "cluttered scene, precise placement required",
        7: "multi-step assembly task",
        8: "novel object shapes, zero-shot generalization",
    }

    def __init__(self, config: AgentConfig):
        self.config = config
        self.current_level = 1
        self.level_success_rates: Dict[int, float] = {}
        self.level_attempts: Dict[int, int] = {}

    def get_current_difficulty(self) -> str:
        """Get description of current difficulty level."""
        return self.DIFFICULTY_LEVELS.get(self.current_level, "unknown")

    def should_advance(self) -> bool:
        """Check if agent is ready for next difficulty level."""
        if self.current_level not in self.level_attempts:
            return False
        if self.level_attempts[self.current_level] < 10:
            return False  # Need enough samples

        success_rate = self.level_success_rates.get(self.current_level, 0.0)
        return success_rate >= 0.7  # 70% threshold to advance

    def should_regress(self) -> bool:
        """Check if agent should go back to easier tasks."""
        if self.current_level not in self.level_attempts:
            return False
        if self.level_attempts[self.current_level] < 5:
            return False

        success_rate = self.level_success_rates.get(self.current_level, 0.0)
        return success_rate < 0.3  # <30% → too difficult

    def advance(self):
        """Move to next difficulty level."""
        if self.current_level < len(self.DIFFICULTY_LEVELS):
            self.current_level += 1
            return True
        return False

    def regress(self):
        """Move to easier difficulty level."""
        if self.current_level > 1:
            self.current_level -= 1
            return True
        return False

    def update(self, level: int, success: bool):
        """Update statistics for a difficulty level."""
        if level not in self.level_attempts:
            self.level_attempts[level] = 0
            self.level_success_rates[level] = 0.0

        self.level_attempts[level] += 1
        prev_rate = self.level_success_rates[level]
        n = self.level_attempts[level]
        self.level_success_rates[level] = prev_rate + (1.0/n) * ((1.0 if success else 0.0) - prev_rate)

    def generate_task(
        self,
        previous_tasks: List[str],
        available_objects: List[str]
    ) -> str:
        """
        Generate a new task at the appropriate difficulty level.
        Uses epsilon-greedy: sometimes explore harder tasks.
        """
        if random.random() < self.config.exploration_rate:
            # Explore: sometimes try harder
            explore_level = min(self.current_level + 1, len(self.DIFFICULTY_LEVELS))
        else:
            explore_level = self.current_level

        # Generate task based on level
        task_templates = {
            1: ["Pick up the {obj} and place it on the table center",
                "Move the {obj} to the left side of the workspace"],
            2: ["Pick up the {obj} and place it in the target zone",
                "Push the {obj} to the corner of the workspace"],
            3: ["Among the objects, pick up only the {obj}",
                "Clear the {obj} from the cluttered area"],
            4: ["Pick up the {obj1} and place it next to the {obj2}",
                "Move the {obj1} on top of the {obj2}"],
            5: ["Align the {obj1} with the {obj2}",
                "Stack the {obj1} on the {obj2} carefully"],
            6: ["Clear the workspace and organize objects by color",
                "Place the {obj1} precisely at the marked location (±2mm)"],
            7: ["Assemble the {obj1} and {obj2} into a combined structure",
                "Sort all objects into their designated bins"],
            8: ["Manipulate the novel {obj} using the best strategy",
                "Handle the unfamiliar {obj} with appropriate grasping"],
        }

        templates = task_templates.get(explore_level, task_templates[1])

        # Pick a template not recently used
        available_templates = [t for t in templates if t not in previous_tasks[-5:]]
        if not available_templates:
            available_templates = templates

        template = random.choice(available_templates)

        # Fill in objects
        obj1 = random.choice(available_objects) if available_objects else "block"
        obj2 = random.choice([o for o in available_objects if o != obj1]) if len(available_objects) > 1 else "target"

        task = template.format(obj=obj1, obj1=obj1, obj2=obj2)
        return task


class ExperienceLearner:
    """
    Integrates experience buffer, curriculum, and memory abstraction.
    The core lifelong learning engine.
    """

    def __init__(self, config: AgentConfig):
        self.config = config
        self.buffer = ExperienceBuffer(capacity=1000)
        self.curriculum = CurriculumGenerator(config)
        self.task_history: List[str] = []

    def record_experience(
        self,
        task: str,
        plan: List[str],
        outcome: str,
        reward: float,
        steps_executed: int,
        total_steps: int,
        time_taken: float,
        lessons: List[str],
        embedding: Optional[List[float]] = None
    ):
        """Record a new learning experience."""
        exp = Experience(
            task=task,
            plan=plan,
            outcome=outcome,
            reward=reward,
            steps_executed=steps_executed,
            total_steps=total_steps,
            time_taken=time_taken,
            lessons=lessons,
            embedding=embedding
        )
        self.buffer.add(exp)
        self.task_history.append(task)

        # Update curriculum
        self.curriculum.update(
            self.curriculum.current_level,
            outcome == 'success'
        )

    def get_insights(self, k: int = 5) -> List[str]:
        """Extract key insights from recent experiences."""
        recent = self.buffer.sample_recent(k)
        insights = []
        for exp in recent:
            if exp.lessons:
                insights.extend(exp.lessons)
        return list(set(insights))

    def get_performance_report(self) -> Dict[str, Any]:
        """Generate learning performance report."""
        return {
            "total_experiences": len(self.buffer),
            "recent_success_rate": self.buffer.get_success_rate(),
            "current_difficulty": self.curriculum.current_level,
            "difficulty_desc": self.curriculum.get_current_difficulty(),
            "level_success_rates": dict(self.curriculum.level_success_rates),
            "task_diversity": len(set(self.task_history)),
            "top_insights": self.get_insights(3),
        }

    def should_generate_new_task(self) -> bool:
        """Decide whether to auto-generate a new curriculum task."""
        if not self.config.auto_curriculum:
            return False

        if self.curriculum.should_advance():
            self.curriculum.advance()
            return True

        if self.curriculum.should_regress():
            self.curriculum.regress()
            return True

        return False
