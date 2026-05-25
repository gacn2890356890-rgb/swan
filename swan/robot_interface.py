"""
=============================================================================
LeRobot SO-ARM101 Interface — Pure API Robot Control
Uses LeRobot's Python library for SO100/ARM101 arm control.
Supports both real hardware and simulated (mock) modes.
=============================================================================
"""

import asyncio
import time
import json
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from config.agent_config import RobotConfig


@dataclass
class RobotState:
    """Current robot state."""
    position: Tuple[float, float, float]  # x, y, z (meters)
    orientation: Tuple[float, float, float]  # roll, pitch, yaw (radians)
    gripper_position: float  # 0 = open, 1 = closed
    is_grasping: bool
    joint_positions: list
    joint_velocities: list
    timestamp: float


class RobotInterface:
    """
    Unified robot interface for LeRobot SO-ARM101.

    Two modes:
    - 'live': Real hardware via LeRobot library
    - 'mock': Simulated for testing/development (returns synthetic data)
    """

    def __init__(self, config: RobotConfig, mode: str = "mock"):
        self.config = config
        self.mode = mode
        self._robot = None
        self._state = RobotState(
            position=(0.0, 0.0, 0.1),
            orientation=(0.0, 0.0, 0.0),
            gripper_position=0.0,
            is_grasping=False,
            joint_positions=[0.0] * 6,
            joint_velocities=[0.0] * 6,
            timestamp=time.time()
        )

        if mode == "live":
            self._init_hardware()

    def _init_hardware(self):
        """Initialize LeRobot SO-ARM101 hardware."""
        try:
            from lerobot import Robot
            # LeRobot uses 'so100' as the identifier for SO-ARM101
            self._robot = Robot("so100")
            print("[RobotInterface] LeRobot SO-ARM101 initialized successfully")
        except ImportError:
            print("[RobotInterface] WARNING: lerobot not installed. Running in fallback mock mode.")
            self.mode = "mock"
        except Exception as e:
            print(f"[RobotInterface] WARNING: Hardware init failed ({e}). Running in mock mode.")
            self.mode = "mock"

    # ====================================================================
    # Robot Control API
    # ====================================================================

    async def move_to(
        self,
        x: float,
        y: float,
        z: float,
        orientation: Optional[list] = None,
        velocity: float = 0.5
    ) -> Dict[str, Any]:
        """Move end-effector to target position (absolute)."""
        # Safety checks
        x = max(self.config.workspace_x[0], min(self.config.workspace_x[1], x))
        y = max(self.config.workspace_y[0], min(self.config.workspace_y[1], y))
        z = max(self.config.workspace_z[0], min(self.config.workspace_z[1], z))
        velocity = min(velocity, self.config.max_velocity)

        if self.mode == "live" and self._robot:
            await self._robot.move_to_position(x, y, z, velocity=velocity)
        else:
            # Mock: simulate movement
            await asyncio.sleep(0.1)  # Simulate execution time

        # Update state
        self._state.position = (x, y, z)
        if orientation:
            self._state.orientation = tuple(orientation)
        self._state.timestamp = time.time()

        return {
            "success": True,
            "target": (x, y, z),
            "actual": self._state.position
        }

    async def close_gripper(self, force: float = 10.0) -> Dict[str, Any]:
        """Close gripper with specified force (Newtons)."""
        force = min(force, self.config.max_force)

        if self.mode == "live" and self._robot:
            await self._robot.close_gripper(force=force)
        else:
            await asyncio.sleep(0.05)

        self._state.gripper_position = 1.0
        self._state.is_grasping = True
        self._state.timestamp = time.time()

        return {"success": True, "gripper_state": "closed", "force": force}

    async def open_gripper(self) -> Dict[str, Any]:
        """Open gripper fully."""
        if self.mode == "live" and self._robot:
            await self._robot.open_gripper()
        else:
            await asyncio.sleep(0.05)

        self._state.gripper_position = 0.0
        self._state.is_grasping = False
        self._state.timestamp = time.time()

        return {"success": True, "gripper_state": "open"}

    async def push(
        self,
        direction: list,
        distance: float = 0.05,
        velocity: float = 0.3
    ) -> Dict[str, Any]:
        """Push in a given direction (relative move while maintaining contact)."""
        current = self._state.position
        dx, dy = direction[0] * distance, direction[1] * distance
        return await self.move_to(
            current[0] + dx,
            current[1] + dy,
            current[2],
            velocity=velocity
        )

    # ====================================================================
    # Sensing API
    # ====================================================================

    async def get_pose(self) -> Dict[str, float]:
        """Get current end-effector pose."""
        if self.mode == "live" and self._robot:
            pose = await self._robot.get_ee_pose()
            return {
                "x": pose[0], "y": pose[1], "z": pose[2],
                "rx": pose[3], "ry": pose[4], "rz": pose[5]
            }
        return {
            "x": self._state.position[0],
            "y": self._state.position[1],
            "z": self._state.position[2],
            "rx": self._state.orientation[0],
            "ry": self._state.orientation[1],
            "rz": self._state.orientation[2]
        }

    async def get_image(self) -> str:
        """
        Get current camera image as base64 JPEG.
        In mock mode, returns empty placeholder.
        """
        if self.mode == "live" and self._robot:
            img = await self._robot.get_camera_image()
            import base64
            return base64.b64encode(img).decode('utf-8')
        return ""  # Mock: no image

    async def is_grasping(self) -> bool:
        """Check if gripper is holding an object."""
        if self.mode == "live" and self._robot:
            return await self._robot.is_grasping()
        return self._state.is_grasping

    async def get_state(self) -> RobotState:
        """Get full robot state."""
        pose = await self.get_pose()
        self._state.position = (pose["x"], pose["y"], pose["z"])
        self._state.orientation = (pose["rx"], pose["ry"], pose["rz"])
        self._state.timestamp = time.time()
        return self._state

    # ====================================================================
    # Safety
    # ====================================================================

    async def emergency_stop(self):
        """Immediate stop of all motion."""
        if self.mode == "live" and self._robot:
            await self._robot.stop()
        print("[RobotInterface] EMERGENCY STOP")

    async def home(self):
        """Return to home position."""
        await self.move_to(0.0, 0.0, 0.15)
        await self.open_gripper()

    def is_in_workspace(self, x: float, y: float, z: float) -> bool:
        """Check if a point is within the robot's workspace."""
        return (
            self.config.workspace_x[0] <= x <= self.config.workspace_x[1] and
            self.config.workspace_y[0] <= y <= self.config.workspace_y[1] and
            self.config.workspace_z[0] <= z <= self.config.workspace_z[1]
        )

    async def close(self):
        """Clean shutdown."""
        if self._robot:
            await self.home()
