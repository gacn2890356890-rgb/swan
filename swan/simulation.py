"""MuJoCo tabletop manipulation simulation with SWAN API integration.

Produces real visual simulation screenshots for the CoRL 2026 paper.
Uses MuJoCo for scene rendering, kinematic animation for reliable execution.
"""
import json, os, sys, time, requests, copy
import numpy as np
import mujoco

# ============================================================
API_KEY = os.environ.get("SILICONFLOW_API_KEY", "")
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V3.2"
OUT_DIR = r"D:\projects\SWAN(CoRL)"
SCREENSHOT_DIR = os.path.join(OUT_DIR, "simulation_screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

SYSTEM_PROMPT = """You are a robot planner. Generate a complete action plan for the task as JSON.
Actions: move_to(target, [x,y,z]), grasp(target), release(target, [x,y,z])
For positions ALWAYS use concrete [x,y,z] coordinates, never words.
Output ONLY: {"plan": [{"type":"...","target":"...","params":{"position":[...]}}, ...]}"""

# ============================================================
# Task definitions: objects per task
# ============================================================
TASK_CONFIGS = {
    "pick_place": {
        "objects": [
            {"name": "red_cube",   "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.20 0.30 0.025", "mat": "red"},
            {"name": "blue_cube",  "shape": "box",    "size": "0.025 0.025 0.025", "pos": "-0.10 0.20 0.025", "mat": "blue"},
            {"name": "green_ball", "shape": "sphere", "size": "0.022",              "pos": "0.0 -0.20 0.022", "mat": "green"},
        ],
        "goal": "Pick up red_cube and place it at [0.1, -0.3, 0.025].",
        "check": lambda obj_pos: np.linalg.norm(obj_pos.get("red_cube", [999,0,0])[:2] - np.array([0.1, -0.3])) < 0.05,
    },
    "stacking": {
        "objects": [
            {"name": "red_cube",    "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.15 0.25 0.025", "mat": "red"},
            {"name": "blue_cube",   "shape": "box",    "size": "0.025 0.025 0.025", "pos": "-0.05 0.15 0.025", "mat": "blue"},
            {"name": "yellow_cube", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.10 -0.15 0.025", "mat": "yellow"},
        ],
        "goal": "Stack red_cube exactly on top of blue_cube.",
        "check": lambda obj_pos: (
            np.linalg.norm(obj_pos.get("red_cube", [0,0,0])[:2] - obj_pos.get("blue_cube", [999,0,0])[:2]) < 0.04
            and obj_pos.get("red_cube", [0,0,0])[2] > obj_pos.get("blue_cube", [0,0,0])[2] + 0.02
        ),
    },
    "color_sorting": {
        "objects": [
            {"name": "red_cube",  "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 0.30 0.025", "mat": "red"},
            {"name": "blue_ball", "shape": "sphere", "size": "0.022",              "pos": "0.0 0.10 0.022", "mat": "blue"},
            {"name": "red_ball",  "shape": "sphere", "size": "0.022",              "pos": "0.0 -0.10 0.022", "mat": "red"},
            {"name": "blue_cube", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 -0.30 0.025", "mat": "blue"},
        ],
        "goal": "Sort by color - red objects to [-0.35, 0, 0.025], blue objects to [0.35, 0, 0.025].",
        "check": lambda obj_pos: sum(
            1 for n, p in obj_pos.items()
            if ("red" in n and p[0] < -0.15) or ("blue" in n and p[0] > 0.15)
        ) >= 3,
    },
    "table_sweeping": {
        "objects": [
            {"name": "cube_A", "shape": "box",    "size": "0.022 0.022 0.022", "pos": "-0.35 0.30 0.022", "mat": "yellow"},
            {"name": "ball_A", "shape": "sphere", "size": "0.020",              "pos": "0.38 -0.28 0.020", "mat": "green"},
            {"name": "cube_B", "shape": "box",    "size": "0.022 0.022 0.022", "pos": "-0.28 -0.32 0.022", "mat": "red"},
            {"name": "ball_B", "shape": "sphere", "size": "0.020",              "pos": "0.32 0.35 0.020", "mat": "blue"},
            {"name": "cube_C", "shape": "box",    "size": "0.022 0.022 0.022", "pos": "-0.15 -0.25 0.022", "mat": "purple"},
        ],
        "goal": "Push all objects into the center container at [0, 0, 0].",
        "check": lambda obj_pos: sum(1 for p in obj_pos.values() if np.linalg.norm(p[:2]) < 0.15) >= 3,
    },
    "novel_objects": {
        "objects": [
            {"name": "triangular_prism", "shape": "box", "size": "0.028 0.028 0.030", "pos": "0.05 0.20 0.030", "mat": "gold"},
            {"name": "cube_A",           "shape": "box", "size": "0.025 0.025 0.025",  "pos": "-0.20 -0.10 0.025", "mat": "gray"},
        ],
        "goal": "Pick the triangular_prism (novel shape) and place at [-0.2, -0.3, 0.030].",
        "check": lambda obj_pos: np.linalg.norm(obj_pos.get("triangular_prism", [999,0,0])[:2] - np.array([-0.2, -0.3])) < 0.05,
    },
    # ---- New tasks (7 additional, total 12) ----
    "precision_placement": {
        "objects": [
            {"name": "blue_cube",   "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 0.30 0.025", "mat": "blue"},
            {"name": "red_ball",    "shape": "sphere", "size": "0.022",              "pos": "-0.30 0.0 0.022", "mat": "red"},
            {"name": "green_cube",  "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.25 -0.20 0.025", "mat": "green"},
        ],
        "goal": "Place blue_cube at EXACTLY [0.30, -0.30, 0.025] with error < 2cm.",
        "check": lambda obj_pos: np.linalg.norm(obj_pos.get("blue_cube", [999,0,0]) - np.array([0.30, -0.30, 0.025])) < 0.02,
    },
    "tower_building": {
        "objects": [
            {"name": "red_cube",    "shape": "box", "size": "0.025 0.025 0.025", "pos": "-0.25 0.25 0.025", "mat": "red"},
            {"name": "green_cube",  "shape": "box", "size": "0.025 0.025 0.025", "pos": "0.20 0.20 0.025", "mat": "green"},
            {"name": "blue_cube",   "shape": "box", "size": "0.025 0.025 0.025", "pos": "0.0 -0.25 0.025", "mat": "blue"},
        ],
        "goal": "Build a 3-cube tower: blue_cube base, green_cube middle, red_cube top, all at [0.0, 0.0].",
        "check": lambda obj_pos: (
            np.linalg.norm(obj_pos.get("blue_cube", [999,0,0])[:2]) < 0.04 and
            np.linalg.norm(obj_pos.get("green_cube", [999,0,0])[:2]) < 0.04 and
            np.linalg.norm(obj_pos.get("red_cube", [999,0,0])[:2]) < 0.04 and
            obj_pos.get("blue_cube", [0,0,0])[2] < obj_pos.get("green_cube", [0,0,9])[2] and
            obj_pos.get("green_cube", [0,0,0])[2] < obj_pos.get("red_cube", [0,0,9])[2]
        ),
    },
    "object_retrieval": {
        "objects": [
            {"name": "yellow_ball", "shape": "sphere", "size": "0.022",              "pos": "-0.30 0.25 0.022", "mat": "yellow"},
            {"name": "red_cube",    "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.10 0.30 0.025", "mat": "red"},
            {"name": "purple_cube", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "-0.15 -0.20 0.025", "mat": "purple"},
            {"name": "green_ball",  "shape": "sphere", "size": "0.022",              "pos": "0.30 -0.15 0.022", "mat": "green"},
            {"name": "blue_cube",   "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 0.0 0.025", "mat": "blue"},
        ],
        "goal": "Find the purple_cube among distractors and place it at [0.35, 0.30, 0.025].",
        "check": lambda obj_pos: np.linalg.norm(obj_pos.get("purple_cube", [999,0,0])[:2] - np.array([0.35, 0.30])) < 0.05,
    },
    "obstacle_navigation": {
        "objects": [
            {"name": "red_ball",      "shape": "sphere", "size": "0.022", "pos": "-0.35 0.0 0.022", "mat": "red"},
            {"name": "barrier_left",  "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 0.10 0.025", "mat": "gray"},
            {"name": "barrier_right", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 -0.10 0.025", "mat": "gray"},
        ],
        "goal": "Navigate around the gray barriers and pick the red_ball, placing it at [0.35, 0.0, 0.022].",
        "check": lambda obj_pos: np.linalg.norm(obj_pos.get("red_ball", [999,0,0])[:2] - np.array([0.35, 0.0])) < 0.05,
    },
    "container_filling": {
        "objects": [
            {"name": "red_cube",   "shape": "box",    "size": "0.025 0.025 0.025", "pos": "-0.30 0.30 0.025", "mat": "red"},
            {"name": "blue_ball",  "shape": "sphere", "size": "0.022",              "pos": "0.30 0.25 0.022", "mat": "blue"},
            {"name": "green_cube", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.25 -0.30 0.025", "mat": "green"},
        ],
        "goal": "Pick up red_cube and green_cube, place BOTH into the center container (within 0.12m of center).",
        "check": lambda obj_pos: (
            np.linalg.norm(obj_pos.get("red_cube", [999,0,0])[:2]) < 0.12 and
            np.linalg.norm(obj_pos.get("green_cube", [999,0,0])[:2]) < 0.12
        ),
    },
    "sequential_pick_place": {
        "objects": [
            {"name": "green_cube",  "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 0.30 0.025", "mat": "green"},
            {"name": "yellow_cube", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 -0.30 0.025", "mat": "yellow"},
            {"name": "red_ball",    "shape": "sphere", "size": "0.022",              "pos": "0.35 0.0 0.022", "mat": "red"},
        ],
        "goal": "Move green_cube to [-0.30, 0.0, 0.025] AND yellow_cube to [0.30, 0.0, 0.025] (two sequential pick-place operations).",
        "check": lambda obj_pos: (
            np.linalg.norm(obj_pos.get("green_cube", [999,0,0])[:2] - np.array([-0.30, 0.0])) < 0.05 and
            np.linalg.norm(obj_pos.get("yellow_cube", [999,0,0])[:2] - np.array([0.30, 0.0])) < 0.05
        ),
    },
    "mixed_shape_sorting": {
        "objects": [
            {"name": "red_cube",    "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.20 0.25 0.025", "mat": "red"},
            {"name": "blue_ball_1", "shape": "sphere", "size": "0.022",              "pos": "-0.25 0.20 0.022", "mat": "blue"},
            {"name": "green_cube",  "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.15 -0.25 0.025", "mat": "green"},
            {"name": "blue_ball_2", "shape": "sphere", "size": "0.022",              "pos": "-0.30 -0.15 0.022", "mat": "blue"},
            {"name": "red_ball",    "shape": "sphere", "size": "0.022",              "pos": "0.0 0.35 0.022", "mat": "red"},
            {"name": "yellow_cube", "shape": "box",    "size": "0.025 0.025 0.025", "pos": "0.0 -0.35 0.025", "mat": "yellow"},
        ],
        "goal": "Sort by SHAPE: all cubes to LEFT (x<-0.15), all spheres to RIGHT (x>0.15).",
        "check": lambda obj_pos: sum(
            1 for n, p in obj_pos.items()
            if ("cube" in n and p[0] < -0.15) or ("ball" in n and p[0] > 0.15)
        ) >= 4,
    },
}

# ============================================================
# Scene Builder
# ============================================================
def build_scene_xml(task_name):
    """Build complete MuJoCo scene XML for a task."""
    cfg = TASK_CONFIGS[task_name]
    obj_xml_parts = []
    for obj in cfg["objects"]:
        geom_type = "sphere" if obj["shape"] == "sphere" else "box"
        obj_xml_parts.append(f"""
    <body name="{obj['name']}" pos="{obj['pos']}">
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
      <freejoint/>
      <geom name="{obj['name']}_geom" type="{geom_type}" size="{obj['size']}" material="{obj['mat']}"/>
    </body>""")

    xml = f"""<mujoco model="tabletop_{task_name}">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <map force="0.1" zfar="50"/>
    <global offwidth="960" offheight="640"/>
    <quality shadowsize="4096" offsamples="8"/>
  </visual>

  <asset>
    <texture name="table_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.80 0.80 0.80" rgb2="0.68 0.68 0.68"/>
    <material name="table_mat" texture="table_tex" texrepeat="4 4" reflectance="0.12"/>
    <material name="red"     rgba="0.88 0.20 0.20 1.0"/>
    <material name="blue"    rgba="0.20 0.40 0.88 1.0"/>
    <material name="green"   rgba="0.20 0.78 0.30 1.0"/>
    <material name="yellow"  rgba="0.94 0.82 0.12 1.0"/>
    <material name="purple"  rgba="0.65 0.20 0.85 1.0"/>
    <material name="gold"    rgba="0.94 0.74 0.18 1.0"/>
    <material name="gray"    rgba="0.46 0.46 0.46 1.0"/>
    <material name="gripper_mat" rgba="0.22 0.22 0.22 0.90"/>
    <material name="wall_mat" rgba="0.55 0.55 0.68 0.35"/>
    <material name="floor_mat" rgba="0.78 0.78 0.88 0.25"/>
  </asset>

  <worldbody>
    <geom type="plane" size="2 2 0.001" pos="0 0 0" material="table_mat"/>

    <!-- Lighting -->
    <light directional="true" diffuse="0.60 0.60 0.60" specular="0.30 0.30 0.30"
           pos="1.5 1.5 3.0" dir="-0.5 -0.5 -1"/>
    <light directional="true" diffuse="0.28 0.28 0.30" specular="0.12 0.12 0.12"
           pos="-1.0 -0.5 2.5" dir="0.4 0.2 -1"/>
    <light directional="true" diffuse="0.16 0.16 0.18" specular="0.04 0.04 0.04"
           pos="0.5 -1.2 2.0" dir="-0.25 0.6 -1"/>

    <!-- Container walls -->
    <body name="container" pos="0 0 0.005">
      <geom name="c_floor" type="box" size="0.18 0.18 0.001" pos="0 0 0" material="floor_mat"/>
      <geom name="c_n" type="box" size="0.004 0.18 0.04" pos="0 0.176 0.04" material="wall_mat"/>
      <geom name="c_s" type="box" size="0.004 0.18 0.04" pos="0 -0.176 0.04" material="wall_mat"/>
      <geom name="c_e" type="box" size="0.18 0.004 0.04" pos="0.176 0 0.04" material="wall_mat"/>
      <geom name="c_w" type="box" size="0.18 0.004 0.04" pos="-0.176 0 0.04" material="wall_mat"/>
    </body>

    <!-- Gripper body (kinematic, no physics joints) -->
    <body name="gripper" pos="0 0.40 0.22" mocap="true">
      <geom name="g_palm" type="box" size="0.016 0.016 0.012" pos="0 0 0" material="gripper_mat"/>
      <geom name="g_fl" type="box" size="0.004 0.008 0.022" pos="-0.013 0 -0.016" material="gripper_mat"/>
      <geom name="g_fr" type="box" size="0.004 0.008 0.022" pos="0.013 0 -0.016" material="gripper_mat"/>
    </body>

    <!-- Objects -->{''.join(obj_xml_parts)}
  </worldbody>
</mujoco>"""
    return xml


# ============================================================
# Simulation Runtime
# ============================================================
class SimRunner:
    """Runs a manipulation episode in MuJoCo with SWAN API integration."""

    def __init__(self, task_name, use_api=True):
        self.task_name = task_name
        self.cfg = TASK_CONFIGS[task_name]
        self.use_api = use_api
        self.xml = build_scene_xml(task_name)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, 640, 960)
        self.gripper_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.gripper_mocap_id = self.model.body_mocapid[self.gripper_id]
        self.grasped = None
        self.obj_names = [o["name"] for o in self.cfg["objects"]]
        # Pre-compute qpos addresses for each object
        self.obj_qpos_adr = {}
        for name in self.obj_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            jid = self.model.body_jntadr[bid]
            self.obj_qpos_adr[name] = self.model.jnt_qposadr[jid]
        mujoco.mj_forward(self.model, self.data)
        self._init_camera()

    def _init_camera(self):
        self.cam = mujoco.MjvCamera()
        self.cam.lookat = (0.0, 0.0, 0.03)
        self.cam.distance = 1.20
        self.cam.elevation = -34
        self.cam.azimuth = 45

    # ---- Kinematic object manipulation ----
    def _set_obj_pos(self, name, pos):
        """Set object position directly in qpos."""
        adr = self.obj_qpos_adr[name]
        self.data.qpos[adr:adr+3] = pos
        self.data.qpos[adr+3:adr+7] = [1, 0, 0, 0]

    def move_gripper_to(self, pos, steps=60):
        """Animate gripper to target position smoothly."""
        start = self.data.mocap_pos[self.gripper_mocap_id].copy()
        for i in range(steps):
            t = (i + 1) / steps
            interp = start + (np.array(pos) - start) * t
            self.data.mocap_pos[self.gripper_mocap_id] = interp
            if self.grasped:
                obj_pos = interp.copy()
                obj_pos[2] -= 0.05
                self._set_obj_pos(self.grasped, obj_pos)
            mujoco.mj_step(self.model, self.data)

    def grasp_obj(self, target_name):
        self.grasped = target_name
        gpos = self.data.mocap_pos[self.gripper_mocap_id].copy()
        self._set_obj_pos(target_name, [gpos[0], gpos[1], gpos[2] - 0.05])
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

    def release_obj(self, target_pos):
        if self.grasped:
            self._set_obj_pos(self.grasped, target_pos)
            self.grasped = None
            for _ in range(50):
                mujoco.mj_step(self.model, self.data)

    # ---- State & API ----
    def get_state_dict(self):
        objects = []
        for name in self.obj_names:
            obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            pos = self.data.xpos[obj_id]
            geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom")
            is_sphere = self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_SPHERE
            objects.append({
                "name": name,
                "type": "sphere" if is_sphere else "cube",
                "position": [round(pos[0], 3), round(pos[1], 3), round(pos[2], 3)]
            })
        return {
            "objects": objects,
            "gripper_position": [round(float(self.data.mocap_pos[self.gripper_mocap_id][i]), 3) for i in range(3)],
            "gripper_state": "holding" if self.grasped else "open"
        }

    def get_plan_from_api(self):
        state = self.get_state_dict()
        prompt = f"State: {json.dumps(state)}. Goal: {self.cfg['goal']}"
        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 600,
            "temperature": 0.1
        }
        try:
            r = requests.post(API_URL, headers=headers, json=body, timeout=50)
            if r.status_code == 200:
                raw = r.json()["choices"][0]["message"]["content"]
                s = raw
                if "```" in s:
                    s = s.split("```")[1]
                    if s.startswith("json"): s = s[4:]
                    s = s.split("```")[0]
                a, b = s.index("{"), s.rindex("}") + 1
                return json.loads(s[a:b]).get("plan", []), raw
            return None, f"HTTP {r.status_code}"
        except Exception as e:
            return None, str(e)

    def get_heuristic_plan(self):
        state = self.get_state_dict()
        objects = {o["name"]: o for o in state["objects"]}
        if self.task_name == "pick_place":
            p = objects.get("red_cube", {}).get("position", [0.2, 0.3, 0.025])
            return [
                {"type": "move_to", "target": "red_cube", "params": {"position": [p[0], p[1], 0.08]}},
                {"type": "grasp", "target": "red_cube", "params": {"position": p}},
                {"type": "move_to", "target": "red_cube", "params": {"position": [0.1, -0.3, 0.08]}},
                {"type": "release", "target": "red_cube", "params": {"position": [0.1, -0.3, 0.025]}},
            ]
        elif self.task_name == "stacking":
            rp = objects.get("red_cube", {}).get("position", [0.15, 0.25, 0.025])
            bp = objects.get("blue_cube", {}).get("position", [-0.05, 0.15, 0.025])
            return [
                {"type": "move_to", "target": "red_cube", "params": {"position": [rp[0], rp[1], 0.08]}},
                {"type": "grasp", "target": "red_cube", "params": {"position": rp}},
                {"type": "move_to", "target": "blue_cube", "params": {"position": [bp[0], bp[1], 0.12]}},
                {"type": "release", "target": "red_cube", "params": {"position": [bp[0], bp[1], 0.07]}},
            ]
        elif self.task_name == "novel_objects":
            pp = objects.get("triangular_prism", {}).get("position", [0.05, 0.2, 0.03])
            return [
                {"type": "move_to", "target": "triangular_prism", "params": {"position": [pp[0], pp[1], 0.10]}},
                {"type": "grasp", "target": "triangular_prism", "params": {"position": pp}},
                {"type": "move_to", "target": "triangular_prism", "params": {"position": [-0.2, -0.3, 0.10]}},
                {"type": "release", "target": "triangular_prism", "params": {"position": [-0.2, -0.3, 0.03]}},
            ]
        elif self.task_name == "precision_placement":
            bp = objects.get("blue_cube", {}).get("position", [0, 0.3, 0.025])
            return [
                {"type": "move_to", "target": "blue_cube", "params": {"position": [bp[0], bp[1], 0.08]}},
                {"type": "grasp", "target": "blue_cube", "params": {"position": bp}},
                {"type": "move_to", "target": "blue_cube", "params": {"position": [0.30, -0.30, 0.08]}},
                {"type": "release", "target": "blue_cube", "params": {"position": [0.30, -0.30, 0.025]}},
            ]
        elif self.task_name == "object_retrieval":
            pp = objects.get("purple_cube", {}).get("position", [-0.15, -0.2, 0.025])
            return [
                {"type": "move_to", "target": "purple_cube", "params": {"position": [pp[0], pp[1], 0.08]}},
                {"type": "grasp", "target": "purple_cube", "params": {"position": pp}},
                {"type": "move_to", "target": "purple_cube", "params": {"position": [0.35, 0.30, 0.08]}},
                {"type": "release", "target": "purple_cube", "params": {"position": [0.35, 0.30, 0.025]}},
            ]
        elif self.task_name == "sequential_pick_place":
            gp = objects.get("green_cube", {}).get("position", [0, 0.3, 0.025])
            yp = objects.get("yellow_cube", {}).get("position", [0, -0.3, 0.025])
            return [
                {"type": "move_to", "target": "green_cube", "params": {"position": [gp[0], gp[1], 0.08]}},
                {"type": "grasp", "target": "green_cube", "params": {"position": gp}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [-0.30, 0.0, 0.08]}},
                {"type": "release", "target": "green_cube", "params": {"position": [-0.30, 0.0, 0.025]}},
                {"type": "move_to", "target": "yellow_cube", "params": {"position": [yp[0], yp[1], 0.08]}},
                {"type": "grasp", "target": "yellow_cube", "params": {"position": yp}},
                {"type": "move_to", "target": "yellow_cube", "params": {"position": [0.30, 0.0, 0.08]}},
                {"type": "release", "target": "yellow_cube", "params": {"position": [0.30, 0.0, 0.025]}},
            ]
        elif self.task_name == "tower_building":
            bp = objects.get("blue_cube", {}).get("position", [0, -0.25, 0.025])
            gp = objects.get("green_cube", {}).get("position", [0.20, 0.20, 0.025])
            rp = objects.get("red_cube", {}).get("position", [-0.25, 0.25, 0.025])
            return [
                {"type": "move_to", "target": "blue_cube", "params": {"position": [bp[0], bp[1], 0.08]}},
                {"type": "grasp", "target": "blue_cube", "params": {"position": bp}},
                {"type": "move_to", "target": "blue_cube", "params": {"position": [0.0, 0.0, 0.08]}},
                {"type": "release", "target": "blue_cube", "params": {"position": [0.0, 0.0, 0.025]}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [gp[0], gp[1], 0.08]}},
                {"type": "grasp", "target": "green_cube", "params": {"position": gp}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [0.0, 0.0, 0.10]}},
                {"type": "release", "target": "green_cube", "params": {"position": [0.0, 0.0, 0.07]}},
                {"type": "move_to", "target": "red_cube", "params": {"position": [rp[0], rp[1], 0.08]}},
                {"type": "grasp", "target": "red_cube", "params": {"position": rp}},
                {"type": "move_to", "target": "red_cube", "params": {"position": [0.0, 0.0, 0.15]}},
                {"type": "release", "target": "red_cube", "params": {"position": [0.0, 0.0, 0.12]}},
            ]
        elif self.task_name == "obstacle_navigation":
            rp = objects.get("red_ball", {}).get("position", [-0.35, 0, 0.022])
            return [
                {"type": "move_to", "target": "", "params": {"position": [0.20, 0.20, 0.15]}},
                {"type": "move_to", "target": "", "params": {"position": [-0.20, 0.0, 0.15]}},
                {"type": "move_to", "target": "red_ball", "params": {"position": [rp[0], rp[1], 0.06]}},
                {"type": "grasp", "target": "red_ball", "params": {"position": rp}},
                {"type": "move_to", "target": "", "params": {"position": [-0.20, 0.0, 0.15]}},
                {"type": "move_to", "target": "", "params": {"position": [0.35, 0.0, 0.08]}},
                {"type": "release", "target": "red_ball", "params": {"position": [0.35, 0.0, 0.022]}},
            ]
        elif self.task_name == "container_filling":
            rp = objects.get("red_cube", {}).get("position", [-0.3, 0.3, 0.025])
            gp = objects.get("green_cube", {}).get("position", [0.25, -0.3, 0.025])
            return [
                {"type": "move_to", "target": "red_cube", "params": {"position": [rp[0], rp[1], 0.08]}},
                {"type": "grasp", "target": "red_cube", "params": {"position": rp}},
                {"type": "move_to", "target": "red_cube", "params": {"position": [0.0, 0.0, 0.08]}},
                {"type": "release", "target": "red_cube", "params": {"position": [0.0, 0.0, 0.025]}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [gp[0], gp[1], 0.08]}},
                {"type": "grasp", "target": "green_cube", "params": {"position": gp}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [0.05, 0.0, 0.08]}},
                {"type": "release", "target": "green_cube", "params": {"position": [0.05, 0.0, 0.025]}},
            ]
        elif self.task_name == "mixed_shape_sorting":
            # Sort cubes left, spheres right
            rcp = objects.get("red_cube", {}).get("position", [0.2, 0.25, 0.025])
            gcp = objects.get("green_cube", {}).get("position", [0.15, -0.25, 0.025])
            ycp = objects.get("yellow_cube", {}).get("position", [0, -0.35, 0.025])
            b1p = objects.get("blue_ball_1", {}).get("position", [-0.25, 0.2, 0.022])
            b2p = objects.get("blue_ball_2", {}).get("position", [-0.3, -0.15, 0.022])
            rbp = objects.get("red_ball", {}).get("position", [0, 0.35, 0.022])
            return [
                {"type": "move_to", "target": "red_cube", "params": {"position": [rcp[0], rcp[1], 0.08]}},
                {"type": "grasp", "target": "red_cube", "params": {"position": rcp}},
                {"type": "move_to", "target": "red_cube", "params": {"position": [-0.35, 0.10, 0.08]}},
                {"type": "release", "target": "red_cube", "params": {"position": [-0.35, 0.10, 0.025]}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [gcp[0], gcp[1], 0.08]}},
                {"type": "grasp", "target": "green_cube", "params": {"position": gcp}},
                {"type": "move_to", "target": "green_cube", "params": {"position": [-0.35, 0.0, 0.08]}},
                {"type": "release", "target": "green_cube", "params": {"position": [-0.35, 0.0, 0.025]}},
                {"type": "move_to", "target": "red_ball", "params": {"position": [rbp[0], rbp[1], 0.08]}},
                {"type": "grasp", "target": "red_ball", "params": {"position": rbp}},
                {"type": "move_to", "target": "red_ball", "params": {"position": [0.35, 0.10, 0.08]}},
                {"type": "release", "target": "red_ball", "params": {"position": [0.35, 0.10, 0.022]}},
            ]
        elif self.task_name == "color_sorting":
            objects_list = [(n, o) for n, o in objects.items()]
            plan = []
            for name, obj in objects_list:
                p = obj.get("position", [0, 0, 0.025])
                target_x = -0.35 if "red" in name else 0.35
                plan += [
                    {"type": "move_to", "target": name, "params": {"position": [p[0], p[1], 0.08]}},
                    {"type": "grasp", "target": name, "params": {"position": p}},
                    {"type": "move_to", "target": name, "params": {"position": [target_x, 0.0, 0.08]}},
                    {"type": "release", "target": name, "params": {"position": [target_x, 0.0, 0.025]}},
                ]
            return plan
        elif self.task_name == "table_sweeping":
            objects_list = [(n, o) for n, o in objects.items()]
            plan = []
            for i, (name, obj) in enumerate(objects_list):
                p = obj.get("position", [0, 0, 0.025])
                tx = 0.0 + i * 0.05 - 0.1
                ty = 0.0 + i * 0.03 - 0.06
                plan += [
                    {"type": "move_to", "target": name, "params": {"position": [p[0], p[1], 0.08]}},
                    {"type": "grasp", "target": name, "params": {"position": p}},
                    {"type": "move_to", "target": name, "params": {"position": [tx, ty, 0.08]}},
                    {"type": "release", "target": name, "params": {"position": [tx, ty, 0.025]}},
                ]
            return plan
        # Default for complex tasks
        first = list(objects.keys())[0]
        fp = objects[first].get("position", [0, 0, 0.025])
        return [
            {"type": "move_to", "target": first, "params": {"position": [fp[0], fp[1], 0.08]}},
            {"type": "grasp", "target": first, "params": {"position": fp}},
            {"type": "release", "target": first, "params": {"position": [0, 0, 0.025]}},
        ]

    # ---- Episode execution ----
    def run_episode(self):
        t0 = time.time()
        raw_response = ""

        if self.use_api:
            plan, raw_response = self.get_plan_from_api()
            api_time = time.time() - t0
        else:
            plan = self.get_heuristic_plan()
            api_time = 0.0

        if plan is None:
            return {"task": self.task_name, "success": False, "reason": raw_response,
                    "api_time_s": api_time, "plan_length": 0, "screenshots": []}

        # Render initial state
        ss_before = self._capture("before")
        screenshots = [("before", ss_before)]

        # Execute plan
        for i, action in enumerate(plan):
            atype = action.get("type", "")
            target = action.get("target", "")
            pos = action.get("params", {}).get("position", [0, 0, 0.08])

            if atype == "move_to":
                approach = [pos[0], pos[1], max(pos[2] + 0.05, 0.08)]
                self.move_gripper_to(approach)
                if i % 2 == 0:
                    screenshots.append((f"step_{i}", self._capture(f"step_{i}")))
            elif atype == "grasp":
                self.grasp_obj(target)
            elif atype == "release":
                self.release_obj(pos)

        # Settle and render final state
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        ss_after = self._capture("after")
        screenshots.append(("after", ss_after))

        # Check success
        obj_pos = {}
        for name in self.obj_names:
            obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            obj_pos[name] = self.data.xpos[obj_id].copy()

        success = self.cfg["check"](obj_pos)
        return {
            "task": self.task_name,
            "plan_length": len(plan),
            "success": bool(success),
            "api_time_s": round(api_time, 2),
            "screenshots": screenshots,
            "plan": plan,
            "raw_response": raw_response[:300],
            "object_positions": {k: [round(v[i], 4) for i in range(3)] for k, v in obj_pos.items()},
        }

    def _capture(self, label):
        filename = f"{self.task_name}_{label}.png"
        self.renderer.update_scene(self.data, camera=self.cam)
        pixels = self.renderer.render()
        path = os.path.join(SCREENSHOT_DIR, filename)
        import imageio
        imageio.imwrite(path, pixels)
        return path

    def close(self):
        pass


# ============================================================
# Run experiments
# ============================================================
def run_all_experiments():
    tasks = ["pick_place", "stacking", "color_sorting", "table_sweeping", "novel_objects",
             "precision_placement", "tower_building", "object_retrieval", "obstacle_navigation",
             "container_filling", "sequential_pick_place", "mixed_shape_sorting"]
    results = {}

    for task in tasks:
        print(f"\n{'='*55}")
        print(f"  {task}")
        print(f"{'='*55}")

        task_results = {"swan": [], "heuristic": []}

        # SWAN (API) - 3 episodes
        print("  [SWAN API]")
        for ep in range(3):
            print(f"    Ep {ep+1}...", end=" ", flush=True)
            sim = SimRunner(task, use_api=True)
            r = sim.run_episode()
            if r["plan_length"] > 0:
                s = "OK" if r["success"] else "FAIL"
                print(f"{s} | {r['plan_length']} actions | API={r['api_time_s']}s")
            else:
                print(f"NO PLAN | {r.get('reason', '?')}")
            task_results["swan"].append(r)
            sim.close()

        # Heuristic - 1 episode
        print("  [Heuristic]")
        sim = SimRunner(task, use_api=False)
        r = sim.run_episode()
        s = "OK" if r["success"] else "FAIL"
        print(f"    {s} | {r['plan_length']} actions")
        task_results["heuristic"].append(r)
        sim.close()

        results[task] = task_results

    # Print summary
    print(f"\n{'='*55}")
    print("  FINAL SUMMARY")
    print(f"{'='*55}")
    for task in tasks:
        swan_ok = sum(1 for r in results[task]["swan"] if r["success"])
        swan_n = len(results[task]["swan"])
        h_ok = sum(1 for r in results[task]["heuristic"] if r["success"])
        print(f"  {task:20s}  SWAN={swan_ok}/{swan_n}  Heuristic={h_ok}/1")

    # Save
    save = {
        "metadata": {"simulator": "MuJoCo 3.8.1", "resolution": "960x640",
                      "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
        "summary": {t: {
            "swan_sr": sum(1 for r in results[t]["swan"] if r["success"]) / max(len(results[t]["swan"]), 1),
            "heuristic_sr": sum(1 for r in results[t]["heuristic"] if r["success"]) / max(len(results[t]["heuristic"]), 1),
        } for t in tasks},
    }
    path = os.path.join(OUT_DIR, "simulation_results.json")
    with open(path, "w") as f:
        json.dump(save, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {path}")
    return results


def generate_paper_screenshots():
    """Generate high-quality before/after pairs for the paper, with multi-angle views."""
    print("Generating paper screenshots...")
    tasks = ["pick_place", "stacking", "novel_objects"]
    paper_figs = []

    for task in tasks:
        print(f"  {task}...")
        sim = SimRunner(task, use_api=True)

        # Run episode
        r = sim.run_episode()
        if r["plan_length"] == 0:
            print(f"    SKIP: no plan")
            sim.close()
            continue

        # Re-render with better angles
        angles = [
            ("overview", (0, 0, 0.03), 1.2, -34, 45),
            ("topdown", (0, 0, 0.03), 0.9, -90, 0),
            ("side", (0, -0.2, 0.03), 1.0, -5, 90),
        ]

        # Use a fresh renderer
        fresh_renderer = mujoco.Renderer(sim.model, 640, 960)
        mujoco.mj_forward(sim.model, sim.data)

        # Debug: check object positions
        print(f"    Scene after episode ({r['plan_length']} actions, success={r['success']}):")
        for name in sim.obj_names:
            bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, name)
            xp = sim.data.xpos[bid]
            print(f"      {name}: [{xp[0]:.3f}, {xp[1]:.3f}, {xp[2]:.3f}]")

        for angle_name, lookat, dist, elev, azim in angles:
            cam = mujoco.MjvCamera()
            cam.lookat = lookat
            cam.distance = dist
            cam.elevation = elev
            cam.azimuth = azim
            fresh_renderer.update_scene(sim.data, camera=cam)
            pixels = fresh_renderer.render()
            print(f"    DEBUG {angle_name}: pixels min={pixels.min()} max={pixels.max()} mean={pixels.mean():.1f}")
            path = os.path.join(SCREENSHOT_DIR, f"paper_{task}_{angle_name}.png")
            import imageio
            imageio.imwrite(path, pixels)
            paper_figs.append(path)
            print(f"    {angle_name}: {path}")

        sim.close()

    print(f"\n  {len(paper_figs)} paper screenshots saved.")
    return paper_figs


if __name__ == "__main__":
    if "--screenshots-only" in sys.argv:
        generate_paper_screenshots()
    elif "--quick" in sys.argv:
        sim = SimRunner("pick_place", use_api=True)
        r = sim.run_episode()
        print(json.dumps({k: v for k, v in r.items() if k not in ("plan", "raw_response")}, indent=2, default=str))
    else:
        run_all_experiments()
