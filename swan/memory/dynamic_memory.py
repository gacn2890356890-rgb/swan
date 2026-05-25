"""
=============================================================================
Dynamic Memory System — The Core of StreamMind
Inspired by: Generative Agents (Park et al.), Voyager (Wang et al.),
            Reflexion (Shinn et al.), RBS (Reflective Backtracking Search)

Three-tier memory architecture:
  1. Episodic Buffer  — Recent raw experiences (short-term)
  2. Semantic Memory   — Abstracted knowledge (long-term)
  3. Skill Library     — Executable, verified skill code (procedural)
=============================================================================
"""

import json
import time
import math
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import OrderedDict
from config.agent_config import MemoryConfig


@dataclass
class Episode:
    """Single episodic memory entry."""
    id: str
    timestamp: float
    task: str
    context: str  # Observation description
    plan: List[str]
    action: str
    outcome: str  # 'success', 'failure', 'partial'
    reward: float
    reflection: Optional[str] = None
    embedding: Optional[List[float]] = None
    access_count: int = 0
    last_accessed: float = 0.0

    def access(self):
        self.access_count += 1
        self.last_accessed = time.time()


@dataclass
class SemanticNode:
    """Abstract knowledge extracted from multiple episodes."""
    id: str
    concept: str  # e.g., "grasping_requires_alignment"
    description: str
    confidence: float  # 0-1
    supporting_episodes: List[str]  # Episode IDs
    embedding: Optional[List[float]] = None
    access_count: int = 0
    last_accessed: float = 0.0

    def access(self):
        self.access_count += 1
        self.last_accessed = time.time()


@dataclass
class SkillEntry:
    """A learned, verified skill in the skill library."""
    id: str
    name: str
    description: str
    code: str  # Executable Python code
    preconditions: List[str]
    postconditions: List[str]
    success_rate: float
    usage_count: int
    avg_reward: float
    embedding: Optional[List[float]] = None
    parent_skills: List[str] = field(default_factory=list)  # Composition hierarchy
    created_at: float = field(default_factory=time.time)
    last_used: float = 0.0


class DynamicMemory:
    """
    Three-tier memory for embodied agents.
    Combines streaming access patterns with persistent storage.
    """

    def __init__(self, config: MemoryConfig):
        self.config = config

        # Tier 1: Episodic Buffer (LRU eviction)
        self.episodes: OrderedDict[str, Episode] = OrderedDict()

        # Tier 2: Semantic Memory
        self.semantic_nodes: Dict[str, SemanticNode] = {}

        # Tier 3: Skill Library
        self.skills: Dict[str, SkillEntry] = {}

        # Statistics
        self.total_episodes = 0
        self.total_semantic = 0
        self.total_skills = 0

    # ====================================================================
    # EPISODIC MEMORY
    # ====================================================================

    def add_episode(
        self,
        task: str,
        context: str,
        plan: List[str],
        action: str,
        outcome: str,
        reward: float,
        reflection: Optional[str] = None,
        embedding: Optional[List[float]] = None
    ) -> str:
        """Add an episode with LRU eviction."""
        eid = f"ep_{self.total_episodes}"
        self.total_episodes += 1

        episode = Episode(
            id=eid,
            timestamp=time.time(),
            task=task,
            context=context,
            plan=plan,
            action=action,
            outcome=outcome,
            reward=reward,
            reflection=reflection,
            embedding=embedding
        )

        self.episodes[eid] = episode

        # LRU eviction
        if len(self.episodes) > self.config.episodic_capacity:
            # Remove least recently accessed (first in OrderedDict)
            oldest = next(iter(self.episodes))
            del self.episodes[oldest]

        return eid

    def query_episodic(
        self,
        query_embedding: List[float],
        k: Optional[int] = None,
        outcome_filter: Optional[str] = None
    ) -> List[Episode]:
        """Retrieve top-k similar episodes by embedding similarity."""
        k = k or self.config.top_k_episodic
        candidates = []

        for ep in self.episodes.values():
            if outcome_filter and ep.outcome != outcome_filter:
                continue
            if ep.embedding is None:
                continue
            sim = self._cosine_sim(query_embedding, ep.embedding)
            if sim >= self.config.similarity_threshold:
                candidates.append((sim, ep))

        candidates.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, ep in candidates[:k]:
            ep.access()
            results.append(ep)
        return results

    def get_recent_episodes(self, n: int = 10) -> List[Episode]:
        """Get n most recent episodes."""
        items = list(self.episodes.values())[-n:]
        for ep in items:
            ep.access()
        return list(reversed(items))

    # ====================================================================
    # SEMANTIC MEMORY
    # ====================================================================

    def add_semantic_node(
        self,
        concept: str,
        description: str,
        confidence: float,
        supporting_episodes: List[str],
        embedding: Optional[List[float]] = None
    ) -> str:
        """Add or update a semantic knowledge node."""

        # Check if concept already exists (merge/update)
        for existing_id, node in self.semantic_nodes.items():
            if node.concept == concept:
                node.description = description
                node.confidence = max(node.confidence, confidence)
                node.supporting_episodes = list(set(node.supporting_episodes + supporting_episodes))
                if embedding:
                    node.embedding = embedding
                return existing_id

        # New node
        nid = f"sem_{self.total_semantic}"
        self.total_semantic += 1

        node = SemanticNode(
            id=nid,
            concept=concept,
            description=description,
            confidence=confidence,
            supporting_episodes=supporting_episodes,
            embedding=embedding
        )
        self.semantic_nodes[nid] = node

        # Capacity management
        if len(self.semantic_nodes) > self.config.semantic_capacity:
            self._prune_semantic()

        return nid

    def query_semantic(
        self,
        query_embedding: List[float],
        k: Optional[int] = None
    ) -> List[SemanticNode]:
        """Retrieve top-k relevant semantic knowledge."""
        k = k or self.config.top_k_semantic
        candidates = []

        for node in self.semantic_nodes.values():
            if node.embedding is None:
                continue
            sim = self._cosine_sim(query_embedding, node.embedding)
            # Weight by confidence
            weighted_sim = sim * node.confidence
            if weighted_sim >= self.config.similarity_threshold * 0.5:
                candidates.append((weighted_sim, node))

        candidates.sort(key=lambda x: x[0], reverse=True)
        results = []
        for _, node in candidates[:k]:
            node.access()
            results.append(node)
        return results

    def _prune_semantic(self):
        """Remove least useful semantic nodes (low confidence × access_count)."""
        scores = []
        for nid, node in self.semantic_nodes.items():
            decay = self.config.decay_factor ** (time.time() - node.last_accessed) if node.last_accessed else 1.0
            score = node.confidence * node.access_count * decay
            scores.append((score, nid))

        scores.sort()
        # Remove bottom 10%
        remove_count = max(1, int(len(scores) * 0.1))
        for _, nid in scores[:remove_count]:
            del self.semantic_nodes[nid]

    # ====================================================================
    # SKILL LIBRARY
    # ====================================================================

    def add_skill(
        self,
        name: str,
        description: str,
        code: str,
        preconditions: List[str],
        postconditions: List[str],
        embedding: Optional[List[float]] = None,
        parent_skills: Optional[List[str]] = None
    ) -> str:
        """Add a new skill to the library."""

        # Check for duplicates
        for existing_id, skill in self.skills.items():
            if skill.name == name:
                # Update success rate based on new usage
                skill.usage_count += 1
                skill.last_used = time.time()
                return existing_id

        sid = f"skill_{self.total_skills}"
        self.total_skills += 1

        skill = SkillEntry(
            id=sid,
            name=name,
            description=description,
            code=code,
            preconditions=preconditions,
            postconditions=postconditions,
            success_rate=1.0,  # Initial optimism
            usage_count=0,
            avg_reward=1.0,
            embedding=embedding,
            parent_skills=parent_skills or []
        )
        self.skills[sid] = skill

        if len(self.skills) > self.config.skill_capacity:
            self._prune_skills()

        return sid

    def update_skill_result(self, skill_id: str, success: bool, reward: float):
        """Update skill statistics after execution."""
        if skill_id not in self.skills:
            return

        skill = self.skills[skill_id]
        skill.usage_count += 1
        skill.last_used = time.time()

        # Update success rate with exponential moving average
        alpha = 0.1
        skill.success_rate = (1 - alpha) * skill.success_rate + alpha * (1.0 if success else 0.0)

        # Update average reward
        skill.avg_reward = (1 - alpha) * skill.avg_reward + alpha * reward

    def query_skills(
        self,
        query_embedding: Optional[List[float]] = None,
        task_description: str = "",
        k: Optional[int] = None,
        min_success_rate: float = 0.3
    ) -> List[SkillEntry]:
        """Retrieve most relevant skills for a task."""
        k = k or self.config.top_k_skills

        if query_embedding is None:
            # Fall back to string matching
            candidates = []
            for skill in self.skills.values():
                if skill.success_rate < min_success_rate:
                    continue
                # Simple keyword overlap
                task_words = set(task_description.lower().split())
                skill_words = set(skill.description.lower().split())
                overlap = len(task_words & skill_words)
                candidates.append((overlap, skill))
        else:
            candidates = []
            for skill in self.skills.values():
                if skill.success_rate < min_success_rate or skill.embedding is None:
                    continue
                sim = self._cosine_sim(query_embedding, skill.embedding)
                candidates.append((sim * skill.success_rate, skill))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in candidates[:k]]

    def get_skill_composition(
        self,
        target_task: str,
        available_skills: List[str]
    ) -> List[List[str]]:
        """Find compositions of existing skills that achieve a target task.
        Uses topological sort over the skill dependency graph.
        """
        # Build dependency graph
        graph = {}
        for sid, skill in self.skills.items():
            if sid not in available_skills:
                continue
            graph[sid] = skill.parent_skills

        # Find compositions that include all required preconditions
        compositions = []

        def _dfs(current: str, path: List[str], visited: set):
            if current in visited:
                return
            visited.add(current)
            path.append(current)

            if current not in graph:
                compositions.append(list(path))
                path.pop()
                visited.discard(current)
                return

            for parent in graph.get(current, []):
                _dfs(parent, path, visited)

            if not graph.get(current):
                compositions.append(list(path))

            path.pop()
            visited.discard(current)

        for sid in available_skills:
            _dfs(sid, [], set())

        return compositions

    def _prune_skills(self):
        """Remove least useful skills."""
        scores = []
        for sid, skill in self.skills.items():
            recency = 1.0 / (1.0 + time.time() - skill.last_used) if skill.last_used else 0.0
            score = skill.success_rate * skill.usage_count * recency
            scores.append((score, sid))

        scores.sort()
        remove_count = max(1, int(len(scores) * 0.1))
        for _, sid in scores[:remove_count]:
            del self.skills[sid]

    # ====================================================================
    # UTILITY
    # ====================================================================

    @staticmethod
    def _cosine_sim(a: List[float], b: List[float]) -> float:
        """Cosine similarity between two vectors."""
        if not a or not b:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def get_stats(self) -> Dict[str, Any]:
        """Memory system statistics."""
        return {
            "episodic_count": len(self.episodes),
            "semantic_count": len(self.semantic_nodes),
            "skill_count": len(self.skills),
            "total_episodes": self.total_episodes,
            "total_semantic": self.total_semantic,
            "total_skills": self.total_skills,
            "avg_skill_success": (
                sum(s.success_rate for s in self.skills.values()) / len(self.skills)
                if self.skills else 0.0
            ),
            "most_used_skill": (
                max(self.skills.values(), key=lambda s: s.usage_count).name
                if self.skills else None
            ),
        }

    def save(self, path: str):
        """Persist memory to disk."""
        import pickle
        data = {
            "episodes": {k: v for k, v in self.episodes.items()},
            "semantic_nodes": self.semantic_nodes,
            "skills": self.skills,
            "total_episodes": self.total_episodes,
            "total_semantic": self.total_semantic,
            "total_skills": self.total_skills,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path: str):
        """Load memory from disk."""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.episodes = OrderedDict(data.get("episodes", {}))
        self.semantic_nodes = data.get("semantic_nodes", {})
        self.skills = data.get("skills", {})
        self.total_episodes = data.get("total_episodes", 0)
        self.total_semantic = data.get("total_semantic", 0)
        self.total_skills = data.get("total_skills", 0)
