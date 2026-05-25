"""
=============================================================================
StreamMind: Pure-API Embodied Agent for LeRobot SO-ARM101
Configuration & API Settings
=============================================================================
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class APIConfig:
    """SiliconFlow API configuration (pure API mode, no local GPU)."""
    provider: str = "siliconflow"
    endpoint: str = "https://api.siliconflow.cn/v1/chat/completions"
    api_key: str = os.environ.get("SILICONFLOW_API_KEY", "")

    # Primary models
    primary_model: str = "deepseek-ai/DeepSeek-V3.2"       # Main reasoning
    fast_model: str = "Qwen/Qwen3.5-122B-A10B"             # Fast responses
    vision_model: str = "deepseek-ai/DeepSeek-V3.2"        # Vision (multimodal)
    embedding_model: str = "BAAI/bge-m3"                   # Memory embeddings

    # Streaming
    stream_chunk_size: int = 1
    max_tokens: int = 4096
    temperature: float = 0.7

    # Rate limiting
    max_rpm: int = 60
    max_concurrent: int = 4

@dataclass
class RobotConfig:
    """LeRobot SO-ARM101 configuration."""
    arm_type: str = "so100"  # LeRobot identifier
    control_mode: str = "position"  # position or velocity
    control_freq: int = 50  # Hz
    gripper_type: str = "parallel_jaw"

    # Workspace bounds (meters, relative to base)
    workspace_x: tuple = (-0.3, 0.3)
    workspace_y: tuple = (-0.3, 0.3)
    workspace_z: tuple = (0.0, 0.4)

    # Safety limits
    max_velocity: float = 1.0
    max_acceleration: float = 2.0
    max_force: float = 50.0

@dataclass
class MemoryConfig:
    """Dynamic memory system configuration."""
    episodic_capacity: int = 1000       # Recent experiences
    semantic_capacity: int = 5000       # Abstracted knowledge
    skill_capacity: int = 500           # Learned skills
    embedding_dim: int = 1024           # bge-m3 dimension

    # Retrieval
    top_k_episodic: int = 5
    top_k_semantic: int = 3
    top_k_skills: int = 5
    similarity_threshold: float = 0.7

    # Forgetting
    decay_factor: float = 0.99
    min_access_count: int = 2

@dataclass
class SkillConfig:
    """Skill library configuration."""
    primitive_skills: List[str] = field(default_factory=lambda: [
        "move_to", "grasp", "release", "push", "pull",
        "rotate", "press", "pick_place", "sweep", "tap"
    ])
    max_composite_steps: int = 20
    verification_retries: int = 3

@dataclass
class AgentConfig:
    """Master agent configuration."""
    api: APIConfig = field(default_factory=APIConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    skill: SkillConfig = field(default_factory=SkillConfig)

    # Agent behavior
    max_planning_depth: int = 5
    reflection_threshold: float = 0.6  # Confidence below which to reflect
    exploration_rate: float = 0.15     # Epsilon for exploration
    stream_planning: bool = True       # Stream planning tokens
    auto_curriculum: bool = True       # Automatic task difficulty scaling

    # Logging
    log_dir: str = "./logs"
    save_memory_every: int = 50        # Steps between memory saves
