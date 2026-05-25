"""
=============================================================================
Hierarchical Task Planner — Streaming Reasoning + Reflection
Inspired by: ReAct (Yao et al.), Code-as-Policies (Liang et al.),
            VoxPoser (Huang et al.), SayCan (Ahn et al.)

Core innovation: Streams planning tokens in real-time while simultaneously
building the execution graph. Supports reflective backtracking.
=============================================================================
"""

import json
import time
from typing import List, Dict, Any, Optional, Tuple, AsyncGenerator
from dataclasses import dataclass, field
from config.agent_config import AgentConfig


@dataclass
class PlanStep:
    """A single step in the execution plan."""
    step_id: int
    skill_name: str
    description: str
    params: Dict[str, Any]
    preconditions: List[str]
    expected_outcome: str
    fallback: Optional[str] = None
    confidence: float = 0.8
    status: str = "pending"  # pending, in_progress, success, failure, skipped

@dataclass
class ExecutionPlan:
    """Complete hierarchical execution plan."""
    task: str
    steps: List[PlanStep]
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    replan_count: int = 0

    def current_step(self) -> Optional[PlanStep]:
        for step in self.steps:
            if step.status == "pending":
                return step
        return None

    def remaining_steps(self) -> List[PlanStep]:
        return [s for s in self.steps if s.status == "pending"]

    def progress(self) -> float:
        if not self.steps:
            return 1.0
        done = sum(1 for s in self.steps if s.status in ("success", "skipped"))
        return done / len(self.steps)


class TaskPlanner:
    """
    Streaming hierarchical task planner.
    Generates plans token-by-token and supports mid-plan reflection.
    """

    PLANNING_SYSTEM = """You are an embodied robot task planner for a desktop manipulation arm (LeRobot SO-ARM101).

You have access to these primitive skills:
- move_to(x, y, z, orientation): Move end-effector to a 3D position
- grasp(object, force): Close gripper to grasp an object
- release(): Open gripper to release an object
- push(object, direction, distance): Push an object
- pull(object, direction, distance): Pull an object
- rotate(object, angle): Rotate an object
- press(object, force): Press down on an object
- pick_place(object, from_pos, to_pos): Pick object and place elsewhere
- sweep(area_start, area_end): Sweep an area
- tap(object, force): Tap an object

For each task, you must:
1. Decompose into concrete steps using the available skills
2. Specify exact coordinates in the workspace (x: -0.3 to 0.3, y: -0.3 to 0.3, z: 0.0 to 0.4 meters)
3. Note preconditions for each step (what must be true before executing)
4. Provide fallback actions for critical steps
5. Estimate confidence (0-1) for each step

Respond in this JSON format:
{
  "analysis": "<one-line reasoning>",
  "steps": [
    {
      "skill": "<skill_name>",
      "description": "<what this step does>",
      "params": {"key": "value"},
      "preconditions": ["<condition>"],
      "expected_outcome": "<what should happen>",
      "fallback": "<alternative if this fails>",
      "confidence": 0.85
    }
  ]
}"""

    REFLECTION_SYSTEM = """You are an embodied robot reflection module. Given:
1. The original task
2. The planned steps
3. The actual outcome of each executed step
4. Current observations

Analyze what went wrong and suggest:
- Whether to retry the current step
- Whether to replan from scratch
- What went wrong in the plan

Respond in JSON:
{
  "decision": "retry" | "replan" | "skip" | "abort",
  "analysis": "<why this decision>",
  "fixed_plan": [<revised steps if replanning>],
  "learned_lesson": "<what to remember for future tasks>"
}"""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.plan_history: List[ExecutionPlan] = []

    def build_planning_prompt(
        self,
        task: str,
        observation: str,
        relevant_memories: List[str],
        relevant_skills: List[str]
    ) -> List[Dict[str, str]]:
        """Construct the planning prompt with memory context."""

        memory_context = ""
        if relevant_memories:
            memory_context = "\nRelevant past experiences:\n"
            for mem in relevant_memories:
                memory_context += f"  - {mem}\n"

        skill_context = ""
        if relevant_skills:
            skill_context = "\nAvailable learned skills:\n"
            for skill in relevant_skills:
                skill_context += f"  - {skill}\n"

        return [
            {"role": "system", "content": self.PLANNING_SYSTEM},
            {"role": "user", "content": f"""
Current observation: {observation}
{memory_context}
{skill_context}

Task: {task}

Generate an execution plan in the specified JSON format.
"""}
        ]

    def build_reflection_prompt(
        self,
        task: str,
        plan: ExecutionPlan,
        failed_step: PlanStep,
        observation: str,
        error_info: str
    ) -> List[Dict[str, str]]:
        """Construct reflection prompt after a failure."""

        steps_log = []
        for s in plan.steps:
            steps_log.append(
                f"  Step {s.step_id}: {s.description} [{s.status}] (confidence: {s.confidence})"
            )

        return [
            {"role": "system", "content": self.REFLECTION_SYSTEM},
            {"role": "user", "content": f"""
Task: {task}

Plan:
{chr(10).join(steps_log)}

Failed at: Step {failed_step.step_id} - {failed_step.description}
Error: {error_info}

Current observation: {observation}

Analyze and decide: retry, replan, skip, or abort?
"""}
        ]

    def parse_plan(self, response: str) -> ExecutionPlan:
        """Parse LLM response into an ExecutionPlan."""
        # Clean response
        content = response.strip()
        if content.startswith('```'):
            parts = content.split('```')
            content = parts[1] if len(parts) > 1 else content
            if content.startswith('json'):
                content = content[4:]
        content = content.strip()

        data = json.loads(content)

        steps = []
        for i, step_data in enumerate(data.get("steps", [])):
            step = PlanStep(
                step_id=i,
                skill_name=step_data["skill"],
                description=step_data["description"],
                params=step_data.get("params", {}),
                preconditions=step_data.get("preconditions", []),
                expected_outcome=step_data.get("expected_outcome", ""),
                fallback=step_data.get("fallback"),
                confidence=step_data.get("confidence", 0.8)
            )
            steps.append(step)

        plan = ExecutionPlan(
            task=data.get("analysis", task),
            steps=steps,
            context={"raw_plan": data}
        )

        self.plan_history.append(plan)
        return plan

    def parse_reflection(self, response: str) -> Dict[str, Any]:
        """Parse reflection response."""
        content = response.strip()
        if content.startswith('```'):
            parts = content.split('```')
            content = parts[1] if len(parts) > 1 else content
            if content.startswith('json'):
                content = content[4:]
        return json.loads(content.strip())

    def should_reflect(
        self,
        step: PlanStep,
        observation: str,
        reward: float
    ) -> bool:
        """Decide whether to trigger reflection."""
        if step.status == "failure":
            return True
        if step.confidence < self.config.reflection_threshold:
            return True
        if reward < 0:
            return True
        return False

    def get_plan_summary(self, plan: ExecutionPlan) -> str:
        """Human-readable plan summary."""
        lines = [f"Plan: {plan.task}"]
        for s in plan.steps:
            status_icon = {"pending": "⏳", "in_progress": "▶️", "success": "✅", "failure": "❌", "skipped": "⏭️"}
            lines.append(f"  {status_icon.get(s.status, '?')} Step {s.step_id}: [{s.skill_name}] {s.description} (conf={s.confidence:.2f})")
        lines.append(f"Progress: {plan.progress()*100:.0f}%")
        return '\n'.join(lines)
