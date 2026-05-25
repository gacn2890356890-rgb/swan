"""
SWAN Composite Skills — Multi-step skills built from primitives.

Composite skills are assembled from primitive skills via composition.
The agent can also autonomously generate new composites via LLM code generation.
"""

from .pick_place import PickPlaceSkill

__all__ = ["PickPlaceSkill"]
