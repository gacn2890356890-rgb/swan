"""
=============================================================================
StreamMind Agent — Core Orchestrator
=======================================================================

Combines:
  1. Streaming LLM inference (real-time token-level planning)
  2. Hierarchical task planning (ReAct + Code-as-Policies)
  3. Dynamic memory management (3-tier: episodic/semantic/skill)
  4. Reflective backtracking (RBS: fail → reflect → revise → retry)
  5. Experience learning (curriculum + prioritized replay)

Architecture Reference:
  StreamMind ≈ OpenVLA perception + Voyager skills + Reflexion + Generative Agents memory

Usage:
  agent = StreamMindAgent(config)
  await agent.run("Pick up the red block and place it on the blue plate")
=============================================================================
"""

import asyncio
import json
import time
import traceback
from typing import Dict, Any, Optional, List, AsyncGenerator

from config.agent_config import AgentConfig, APIConfig
from streaming_llm import StreamingLLM, StreamToken
from planner import TaskPlanner, PlanStep, ExecutionPlan
from memory.dynamic_memory import DynamicMemory
from skills.skill_manager import SkillManager, SkillResult
from reflection import ReflectionModule, ReflectionResult
from experience import ExperienceLearner
from robot_interface import RobotInterface


class StreamMindAgent:
    """
    Pure-API embodied agent for LeRobot SO-ARM101.
    Targets open-world desktop manipulation tasks.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        robot_mode: str = "mock"
    ):
        self.config = config or AgentConfig()

        # Core modules
        self.llm = StreamingLLM(self.config.api)
        self.robot = RobotInterface(self.config.robot, mode=robot_mode)
        self.planner = TaskPlanner(self.config)
        self.memory = DynamicMemory(self.config.memory)
        self.skills = SkillManager(self.config.skill, self.robot)
        self.reflection = ReflectionModule(self.config)
        self.experience = ExperienceLearner(self.config)

        # Agent state
        self.current_plan: Optional[ExecutionPlan] = None
        self.task_count: int = 0
        self.consecutive_failures: int = 0

    # ====================================================================
    # MAIN AGENT LOOP
    # ====================================================================

    async def run(self, task: str) -> Dict[str, Any]:
        """
        Main agent loop: Plan → Execute → Reflect → Learn

        This is the core contribution: streaming planning with dynamic memory
        retrieval and reflective execution for open-world manipulation.
        """
        self.task_count += 1
        start_time = time.time()

        print(f"\n{'='*60}")
        print(f"StreamMind Agent — Task #{self.task_count}")
        print(f"Task: {task}")
        print(f"{'='*60}")

        # Phase 1: Observe
        observation = await self._observe()

        # Phase 2: Retrieve relevant memories
        task_embedding = await self._embed_text(task)
        episodic_memories = self.memory.query_episodic(task_embedding)
        semantic_knowledge = self.memory.query_semantic(task_embedding)
        relevant_skills = self.memory.query_skills(task_embedding, task)

        # Format memory context
        memory_context = self._format_memory_context(
            episodic_memories, semantic_knowledge, relevant_skills
        )

        # Phase 3: Streaming Plan Generation
        print("\n[Phase 3] Generating plan with streaming reasoning...")
        plan = await self._stream_plan(task, observation, memory_context)

        if not plan or not plan.steps:
            return {"success": False, "error": "Failed to generate plan"}

        self.current_plan = plan
        print(self.planner.get_plan_summary(plan))

        # Phase 4: Execute with Reflection
        print(f"\n[Phase 4] Executing {len(plan.steps)} steps...")
        results = []
        lessons = []
        total_reward = 0.0

        for step_idx, step in enumerate(plan.steps):
            if step.status in ("success", "skipped"):
                continue

            step.status = "in_progress"
            retry_count = 0
            step_success = False

            while retry_count <= self.config.skill.verification_retries:
                print(f"\n  Step {step.step_id}: {step.description}")

                # Execute skill
                result = await self._execute_step(step)
                results.append(result)
                total_reward += result.get("reward", 0)

                # Observe outcome
                new_observation = await self._observe()

                # Evaluate success
                success, reason = self.reflection.evaluate_success(
                    step.expected_outcome,
                    new_observation,
                    result.get("reward", 0)
                )

                if success:
                    step.status = "success"
                    self.consecutive_failures = 0
                    print(f"    ✅ Success: {reason}")
                    step_success = True
                    break
                else:
                    retry_count += 1
                    self.consecutive_failures += 1
                    print(f"    ❌ Failure ({retry_count}/{self.config.skill.verification_retries}): {reason}")

                    # Reflect on failure
                    if self.planner.should_reflect(step, new_observation, result.get("reward", 0)):
                        reflection_result = await self._reflect(
                            task, plan, step, new_observation, result.get("error", reason)
                        )
                        print(f"    💭 Reflection: {reflection_result.decision}")
                        print(f"    📝 Lesson: {reflection_result.learned_lesson}")

                        if reflection_result.learned_lesson:
                            lessons.append(reflection_result.learned_lesson)

                        if reflection_result.decision == "abort":
                            step.status = "failure"
                            break
                        elif reflection_result.decision == "skip":
                            step.status = "skipped"
                            break
                        elif reflection_result.decision == "replan":
                            new_plan = await self._replan(task, new_observation, reflection_result)
                            if new_plan and new_plan.steps:
                                plan = new_plan
                                self.current_plan = plan
                                print(f"    🔄 Replanned with {len(new_plan.steps)} new steps")
                            break

                    # Check if should backtrack to earlier step
                    if self.reflection.should_backtrack(
                        self.consecutive_failures, plan.progress(), len(plan.steps)
                    ):
                        print(f"    ⏪ Backtracking due to {self.consecutive_failures} consecutive failures...")
                        # Reset to first pending step and try different approach
                        break

            if step.status == "in_progress":
                step.status = "failure"

        # Phase 5: Record experience and learn
        print(f"\n[Phase 5] Learning from experience...")
        outcome = "success" if all(s.status == "success" for s in plan.steps) else (
            "failure" if all(s.status == "failure" for s in plan.steps) else "partial"
        )

        # Record episode in memory
        for lesson in lessons:
            lesson_embedding = await self._embed_text(lesson)
            self.memory.add_semantic_node(
                concept=lesson[:50],
                description=lesson,
                confidence=0.8,
                supporting_episodes=[f"task_{self.task_count}"],
                embedding=lesson_embedding
            )

        episode_id = self.memory.add_episode(
            task=task,
            context=observation,
            plan=[s.description for s in plan.steps],
            action=f"Executed {len(plan.steps)} steps",
            outcome=outcome,
            reward=total_reward,
            reflection="; ".join(lessons) if lessons else None,
            embedding=task_embedding
        )

        # Record in experience buffer
        elapsed = time.time() - start_time
        self.experience.record_experience(
            task=task,
            plan=[s.description for s in plan.steps],
            outcome=outcome,
            reward=total_reward,
            steps_executed=sum(1 for s in plan.steps if s.status == "success"),
            total_steps=len(plan.steps),
            time_taken=elapsed,
            lessons=lessons,
            embedding=task_embedding
        )

        # Update skill statistics
        for step in plan.steps:
            skill = self.skills.get_skill(step.skill_name)
            if skill:
                skill.execution_count += 1
                if step.status == "success":
                    skill.success_count += 1

        # Auto-generate next task if curriculum active
        if self.config.auto_curriculum and self.experience.should_generate_new_task():
            new_task = self.experience.curriculum.generate_task(
                self.experience.task_history,
                ["block", "cup", "plate", "pen", "bottle", "ball"]
            )
            print(f"\n[Curriculum] Suggested next task: {new_task}")

        # Periodic memory save
        if self.task_count % self.config.save_memory_every == 0:
            self.memory.save(f"{self.config.log_dir}/memory_{self.task_count}.pkl")
            print(f"\n[Memory] Saved ({self.memory.get_stats()})")

        print(f"\n{'='*60}")
        print(f"Task completed: {outcome}")
        print(f"Steps: {sum(1 for s in plan.steps if s.status=='success')}/{len(plan.steps)} successful")
        print(f"Total reward: {total_reward:.2f}, Time: {elapsed:.1f}s")
        print(f"{'='*60}")

        return {
            "success": outcome == "success",
            "outcome": outcome,
            "plan": plan,
            "results": results,
            "total_reward": total_reward,
            "time": elapsed,
            "lessons": lessons,
            "memory_stats": self.memory.get_stats(),
            "experience_report": self.experience.get_performance_report(),
        }

    # ====================================================================
    # CORE SUB-ROUTINES
    # ====================================================================

    async def _observe(self) -> str:
        """Get current observation of the workspace."""
        pose = await self.robot.get_pose()
        grasping = await self.robot.is_grasping()

        # In live mode, we'd also get camera image and run VLM
        # For pure-API mode, we use simulated observations or VLM API
        observation = (
            f"Robot arm at ({pose['x']:.3f}, {pose['y']:.3f}, {pose['z']:.3f}). "
            f"Gripper {'holding object' if grasping else 'empty'}. "
            f"Workspace has various desktop objects within reach."
        )
        return observation

    async def _embed_text(self, text: str) -> List[float]:
        """Generate embedding for a text string."""
        try:
            embeddings = await self.llm.embed([text])
            return embeddings[0]
        except Exception:
            # Fallback: mock embedding (zero vector)
            return [0.0] * self.config.memory.embedding_dim

    def _format_memory_context(
        self,
        episodic: list,
        semantic: list,
        skills: list
    ) -> str:
        """Format retrieved memories into LLM context."""
        parts = []

        if episodic:
            parts.append("Similar past experiences:")
            for ep in episodic[:3]:
                icon = "✅" if ep.outcome == "success" else "❌"
                parts.append(f"  {icon} {ep.task}: {ep.reflection or 'No reflection'}")

        if semantic:
            parts.append("Learned principles:")
            for node in semantic[:2]:
                parts.append(f"  - {node.description}")

        if skills:
            parts.append("Relevant known skills:")
            for skill in skills[:3]:
                parts.append(f"  - {skill.name}: {skill.description} (success rate: {skill.success_rate:.0%})")

        return '\n'.join(parts)

    async def _stream_plan(
        self,
        task: str,
        observation: str,
        memory_context: str
    ) -> Optional[ExecutionPlan]:
        """Generate plan with streaming token output."""

        messages = self.planner.build_planning_prompt(
            task, observation,
            [memory_context],
            [s.name for s in self.memory.skills.values()]
        )

        if self.config.stream_planning:
            # Stream tokens in real-time
            print("  Streaming plan: ", end="", flush=True)
            buffer = ""
            async for token in self.llm.stream(messages):
                print(token.text, end="", flush=True)
                buffer += token.text
            print()  # newline
            return self.planner.parse_plan(buffer)
        else:
            response = await self.llm.generate(messages)
            return self.planner.parse_plan(response.content)

    async def _execute_step(self, step: PlanStep) -> Dict[str, Any]:
        """Execute a single plan step through the robot."""
        skill = self.skills.get_skill(step.skill_name)

        if skill is None:
            return {
                "success": False,
                "error": f"Unknown skill: {step.skill_name}",
                "reward": -1.0
            }

        # Check preconditions
        ok, msg = skill.check_preconditions(step.params)
        if not ok:
            return {"success": False, "error": f"Precondition failed: {msg}", "reward": -0.5}

        # Execute
        try:
            result = await skill.execute(step.params)

            # Compute reward
            reward = 1.0 if result.success else -0.5

            return {
                "success": result.success,
                "message": result.message,
                "reward": reward,
                "execution_time": result.execution_time,
                "data": result.data
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "reward": -1.0,
                "traceback": traceback.format_exc()
            }

    async def _reflect(
        self,
        task: str,
        plan: ExecutionPlan,
        failed_step: PlanStep,
        observation: str,
        error_info: str
    ) -> ReflectionResult:
        """Perform reflective analysis on a failure."""

        prompt = self.reflection.build_reflection_prompt(
            task=task,
            step_description=failed_step.description,
            confidence=failed_step.confidence,
            expected=failed_step.expected_outcome,
            actual=f"Failed: {error_info}",
            error=error_info,
            observation=observation
        )

        response = await self.llm.generate([
            {"role": "system", "content": self.reflection.REFLECTION_PROMPT.format(
                task=task, step_description=failed_step.description,
                confidence=failed_step.confidence, expected=failed_step.expected_outcome,
                actual=f"Failed: {error_info}", error=error_info,
                observation=observation
            )}
        ])

        result = self.reflection.parse_reflection(response.content)

        # Update step confidence
        failed_step.confidence += result.confidence_delta
        failed_step.confidence = max(0.1, min(1.0, failed_step.confidence))

        return result

    async def _replan(
        self,
        task: str,
        observation: str,
        reflection_result: ReflectionResult
    ) -> Optional[ExecutionPlan]:
        """Generate a revised plan after reflection."""
        if not reflection_result.new_plan_steps:
            return None

        # Build new plan from reflection's suggested steps
        new_steps = []
        for i, step_data in enumerate(reflection_result.new_plan_steps):
            step = PlanStep(
                step_id=i,
                skill_name=step_data.get("skill", "move_to"),
                description=step_data.get("description", ""),
                params=step_data.get("params", {}),
                preconditions=step_data.get("preconditions", []),
                expected_outcome=step_data.get("expected_outcome", ""),
                fallback=step_data.get("fallback"),
                confidence=step_data.get("confidence", 0.7)
            )
            new_steps.append(step)

        plan = ExecutionPlan(
            task=task,
            steps=new_steps,
            context={"replanned": True, "reason": reflection_result.analysis},
            replan_count=self.current_plan.replan_count + 1 if self.current_plan else 1
        )

        return plan

    # ====================================================================
    # UTILITY
    # ====================================================================

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive agent status."""
        return {
            "task_count": self.task_count,
            "consecutive_failures": self.consecutive_failures,
            "memory": self.memory.get_stats(),
            "skills": {
                "primitives": list(self.skills.primitives.keys()),
                "composites": list(self.skills.composite_skills.keys()),
            },
            "experience": self.experience.get_performance_report(),
            "reflection": self.reflection.get_reflection_summary(),
        }

    async def shutdown(self):
        """Clean shutdown."""
        print("\n[Agent] Shutting down...")
        await self.robot.emergency_stop()
        await self.robot.close()
        await self.llm.close()

        # Save final memory state
        self.memory.save(f"{self.config.log_dir}/memory_final.pkl")
        print(f"[Agent] Final memory saved. Stats: {self.memory.get_stats()}")
        print("[Agent] Shutdown complete.")


# ====================================================================
# TEST / DEMO
# ====================================================================

async def demo():
    """Demonstration of StreamMind agent with mock robot."""
    print("=" * 60)
    print("StreamMind Demo — Pure API Embodied Agent")
    print("Robot: LeRobot SO-ARM101 (mock mode)")
    print("=" * 60)

    agent = StreamMindAgent(robot_mode="mock")

    # Demo tasks (increasing difficulty)
    tasks = [
        "Pick up the red block from the table",
        "Move the cup to the left side of the workspace",
        "Stack the small block on top of the larger block",
    ]

    for task in tasks:
        try:
            result = await agent.run(task)
            print(f"\nResult: {json.dumps(result['memory_stats'], indent=2)}")
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()

    # Show agent status
    status = agent.get_status()
    print(f"\n{'='*60}")
    print("FINAL AGENT STATUS")
    print(f"{'='*60}")
    print(json.dumps(status, indent=2, default=str))

    await agent.shutdown()


if __name__ == "__main__":
    asyncio.run(demo())
