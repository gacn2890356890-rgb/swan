"""
=============================================================================
SWAN — Streaming World-Agent Nexus
Pure-API Embodied Manipulation Agent for LeRobot SO-ARM101

Core capabilities:
  1. Streaming LLM inference (token-level real-time planning)
  2. Three-tier adaptive memory (WM 1:1 → SM 8:1 → LM archival)
  3. Hierarchical skill library (primitives + composites, auto-composition)
  4. Reflective backtracking (RBS: fail → reflect → revise → retry)
  5. Curriculum learning with prioritized experience replay
  6. CPU-only edge execution with cloud API reasoning

Reference: SWAN (CoRL 2026) — Streaming World-Agent Nexus
=============================================================================
"""

from .agent import StreamMindAgent
from .config.agent_config import AgentConfig

__version__ = "1.0.0"
__all__ = ["StreamMindAgent", "AgentConfig"]
