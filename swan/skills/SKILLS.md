# SWAN Skill Library / SWAN 技能库

<div align="center">

**[English](#english) | [中文](#中文)**

**Complete reference for all atomic actions and composite skills in SWAN.**

</div>

---

## English

### Overview

The SWAN skill library provides a **hierarchical manipulation action space** for the LeRobot SO-ARM101 robotic arm. Every skill adheres to a strict contract:

```python
class PrimitiveSkill:
    def check_preconditions(params) → (bool, reason)   # Safety gate
    async def execute(params) → SkillResult            # Core action
    def check_postconditions(params, result) → (bool, reason)  # Verification
```

This three-phase design ensures **every action is safe, verifiable, and traceable** — critical for autonomous embodied agents operating in open-world environments.

### Skill Taxonomy

```
Skill Library (10 total)
├── Primitives (9)          Atomic, single-purpose actions
│   ├── move_to             Fundamental motion primitive
│   ├── grasp               Gripper control
│   ├── release             Gripper control
│   ├── push                Object interaction
│   ├── pull                Object interaction
│   ├── rotate              Object interaction
│   ├── press               Contact interaction
│   ├── sweep               Area interaction
│   └── tap                 Contact interaction (light)
└── Composites (1+)         Multi-step assembled skills
    └── pick_place          move_to → grasp → move_to → release
```

### Primitive Skills Reference

#### 1. `move_to` — Move End-Effector

| Attribute | Value |
|-----------|-------|
| **Category** | Motion |
| **Priority** | ⭐⭐⭐⭐⭐ (fundamental — all others depend on it) |
| **Execution time** | ~100–300ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `x` | float | ✅ | — | [-0.3, 0.3] | Target X (meters) |
| `y` | float | ✅ | — | [-0.3, 0.3] | Target Y (meters) |
| `z` | float | ✅ | — | [0.0, 0.4] | Target Z (meters) |
| `orientation` | list[float] | ❌ | [0,0,0] | — | [roll, pitch, yaw] in radians |
| `velocity` | float | ❌ | 0.5 | (0, 1.0] | Movement speed (m/s) |

**Preconditions:**
- Target (x, y, z) must be within workspace bounds
- Velocity must not exceed `max_velocity` (1.0 m/s)

**Postconditions:**
- End-effector at target position ± 2mm

**Example:**
```python
await move_to.execute({"x": 0.1, "y": -0.2, "z": 0.15, "velocity": 0.3})
# → SkillResult(success=True, message="Moved to (0.100, -0.200, 0.150)")
```

---

#### 2. `grasp` — Close Gripper

| Attribute | Value |
|-----------|-------|
| **Category** | Gripper Control |
| **Execution time** | ~50–100ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `force` | float | ❌ | 10.0 | (0, 50] | Grasping force (Newtons) |

**Preconditions:**
- Gripper must be open
- Force within safe range

**Postconditions:**
- Gripper closed
- Object held (if within grasp range)

**Example:**
```python
await grasp.execute({"force": 15.0})
# → SkillResult(success=True, message="Grasped with force 15.0N")
```

---

#### 3. `release` — Open Gripper

| Attribute | Value |
|-----------|-------|
| **Category** | Gripper Control |
| **Execution time** | ~50ms |

**Parameters:** *(none)*

**Preconditions:** *(none — always safe to open)*

**Postconditions:**
- Gripper fully open
- Object released

**Example:**
```python
await release.execute({})
# → SkillResult(success=True, message="Released object")
```

---

#### 4. `push` — Push Object

| Attribute | Value |
|-----------|-------|
| **Category** | Object Interaction |
| **Execution time** | ~200–500ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `direction` | list[float] | ✅ | — | 2D vector | Push direction [dx, dy] |
| `distance` | float | ❌ | 0.05 | (0, 0.3] | Push distance (meters) |
| `velocity` | float | ❌ | 0.3 | (0, 1.0] | Push speed (m/s) |

**Preconditions:**
- Direction must be non-zero 2D vector
- Distance within safe range

**Postconditions:**
- Object displaced by ~distance in direction

**Example:**
```python
await push.execute({"direction": [0.1, 0], "distance": 0.08})
# → SkillResult(success=True, message="Pushed 0.080m in [0.10, 0.00]")
```

---

#### 5. `pull` — Pull Object

| Attribute | Value |
|-----------|-------|
| **Category** | Object Interaction |
| **Execution time** | ~300–800ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `direction` | list[float] | ❌ | [0, -1] | 2D vector | Pull direction [dx, dy] |
| `distance` | float | ❌ | 0.05 | (0, 0.3] | Pull distance (meters) |
| `force` | float | ❌ | 10.0 | (0, 50] | Grasping force before pull |

**Preconditions:**
- Object must be reachable
- Direction must be valid 2D vector

**Postconditions:**
- Object displaced toward pull direction

**Example:**
```python
await pull.execute({"direction": [0, -1], "distance": 0.10})
# → SkillResult(success=True, message="Pulled 0.100m in [0.00, -1.00]")
```

---

#### 6. `rotate` — Rotate Object

| Attribute | Value |
|-----------|-------|
| **Category** | Object Interaction |
| **Execution time** | ~200–600ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `angle` | float | ✅ | — | [-180, 180] | Rotation angle (degrees, + = CCW) |
| `velocity` | float | ❌ | 0.5 | (0, 1.0] | Rotation speed (rad/s) |

**Preconditions:**
- Object must be grasped
- Angle within [-180°, 180°]

**Postconditions:**
- Object orientation changed by specified angle
- Grasp maintained

**Example:**
```python
await rotate.execute({"angle": 90.0})
# → SkillResult(success=True, message="Rotated 90.0° CCW")
```

---

#### 7. `press` — Apply Downward Force

| Attribute | Value |
|-----------|-------|
| **Category** | Contact Interaction |
| **Execution time** | ~500–1500ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `force` | float | ❌ | 10.0 | (0, 50] | Downward force (Newtons) |
| `duration` | float | ❌ | 0.5 | (0, 10] | Hold duration (seconds) |
| `depth` | float | ❌ | 0.02 | (0, 0.1] | Press depth from current Z |

**Preconditions:**
- Target must be below end-effector
- Force within safe range

**Postconditions:**
- End-effector returned to original Z
- Force applied for specified duration

**Example:**
```python
await press.execute({"force": 20.0, "duration": 1.0, "depth": 0.03})
# → SkillResult(success=True, message="Pressed with 20.0N for 1.0s (depth=0.030m)")
```

---

#### 8. `sweep` — Sweep Area

| Attribute | Value |
|-----------|-------|
| **Category** | Area Interaction |
| **Execution time** | ~1000–5000ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `area_start` | list[float] | ✅ | — | Within workspace | Starting corner [x, y] |
| `area_end` | list[float] | ✅ | — | Within workspace | Ending corner [x, y] |
| `z_height` | float | ❌ | 0.05 | [0.01, 0.2] | Height above table |
| `passes` | int | ❌ | 1 | [1, 10] | Number of sweep passes |
| `velocity` | float | ❌ | 0.3 | (0, 1.0] | Sweep speed |

**Preconditions:**
- Area bounds within workspace
- At least one axis has positive area

**Postconditions:**
- Objects within area displaced toward area_end

**Example:**
```python
await sweep.execute({"area_start": [-0.2, -0.2], "area_end": [0.2, 0.2], "passes": 2})
# → SkillResult(success=True, message="Swept area [-0.20,-0.20] → [0.20,0.20] × 2 passes")
```

---

#### 9. `tap` — Light Tap

| Attribute | Value |
|-----------|-------|
| **Category** | Contact Interaction (Light) |
| **Execution time** | ~100–500ms |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `force` | float | ❌ | 2.0 | (0, 20] | Tap force (Newtons) — use `press` for >20N |
| `depth` | float | ❌ | 0.005 | (0, 0.02] | Tap depth (meters) |
| `repetitions` | int | ❌ | 1 | [1, 20] | Number of taps |

**Preconditions:**
- Force ≤ 20N (light contact only; use `press` for higher forces)
- Depth ≤ 20mm

**Postconditions:**
- End-effector at original position
- Brief contact made with target

**Example:**
```python
await tap.execute({"force": 3.0, "repetitions": 3})
# → SkillResult(success=True, message="Tapped 3 times with 3.0N (depth=5.0mm)")
```

---

### Composite Skill

#### 10. `pick_place` — Full Pick-and-Place

| Attribute | Value |
|-----------|-------|
| **Category** | Composite (move_to + grasp + move_to + release) |
| **Execution time** | ~800–2000ms |
| **Sub-skills** | 7 individual primitive calls |

**Parameters:**

| Param | Type | Required | Default | Range | Description |
|-------|------|----------|---------|-------|-------------|
| `from_pos` | list[float] | ✅ | — | Within workspace | Pick location [x, y, z] |
| `to_pos` | list[float] | ✅ | — | Within workspace | Place location [x, y, z] |
| `force` | float | ❌ | 10.0 | (0, 50] | Grasping force |

**Execution Flow:**
```
1. move_to(above from_pos)     Approach from 5cm above
2. move_to(at from_pos)        Descend to object
3. grasp(object)               Close gripper
4. move_to(above from_pos)     Lift 10cm
5. move_to(above to_pos)       Transport to destination
6. move_to(at to_pos)          Descend to surface
7. release()                   Open gripper, place object
8. move_to(above to_pos)       Retract 10cm
```

**Example:**
```python
await pick_place.execute({
    "from_pos": [0.10, 0.20, 0.05],
    "to_pos": [-0.10, -0.20, 0.05],
    "force": 12.0
})
# → SkillResult(success=True, message="Picked from [0.10,0.20,0.05] → placed at [-0.10,-0.20,0.05]")
```

---

### Skill Composition Graph

```
                              pick_place
                              (composite)
                            ┌──────┼──────┐
                            │      │      │
                         move_to grasp release
                            │
              ┌─────────────┼─────────────┐
              │             │             │
            pull          sweep         press
           (needs        (needs        (needs
          grasp too)    move_to)      move_to)
              │
           release
              │
           move_to

   rotate — standalone (needs object grasped first)
   push   — standalone (makes contact, moves object)
   tap    — standalone (brief light contact)
```

### Adding New Skills

#### Method 1: Manual (Python)

```python
from swan.skills.base import PrimitiveSkill, SkillResult

class AlignSkill(PrimitiveSkill):
    def __init__(self, robot=None):
        super().__init__("align", "Align object with target marker", robot)

    def check_preconditions(self, params):
        if "target_marker" not in params:
            return False, "target_marker required"
        return True, ""

    async def execute(self, params):
        # Your alignment logic here
        return SkillResult(True, "Aligned to marker")

# Register
skill_manager.primitives["align"] = AlignSkill(robot)
```

#### Method 2: LLM-Generated (Autonomous)

The agent can autonomously discover new composite skills:

```python
code_prompt = skill_manager.generate_composite_skill_code(
    skill_name="stack_blocks",
    description="Stack one block on top of another",
    example_usage='await stack_blocks.execute({"bottom": "blue_cube", "top": "red_cube"})'
)
# Send code_prompt to LLM → receive Python code → register
skill_manager.register_composite("stack_blocks", llm_response_code)
```

---

## 中文

### 概述

SWAN技能库为LeRobot SO-ARM101机械臂提供**分层操作动作空间**。每个技能遵循严格的契约：

```python
class PrimitiveSkill:
    def check_preconditions(params) → (bool, reason)   # 安全门
    async def execute(params) → SkillResult            # 核心动作
    def check_postconditions(params, result) → (bool, reason)  # 验证
```

这种三相设计确保**每个动作安全、可验证、可追溯**——对于在开放世界环境中运行的自主具身智能体至关重要。

### 技能分类

```
技能库（共10个）
├── 原子技能 (9)        单一目的的基本动作
│   ├── move_to         基础运动原语
│   ├── grasp           夹爪控制
│   ├── release          夹爪控制
│   ├── push            物体交互
│   ├── pull            物体交互
│   ├── rotate           物体交互
│   ├── press           接触交互
│   ├── sweep           区域交互
│   └── tap             接触交互（轻触）
└── 复合技能 (1+)        多步组合技能
    └── pick_place       move_to → grasp → move_to → release
```

### 原子技能速查表

| # | 技能 | 类别 | 参数 | 执行时间 | 依赖 |
|---|------|------|------|----------|------|
| 1 | `move_to` | 运动 | x, y, z, [orientation], [velocity] | ~100-300ms | 无 |
| 2 | `grasp` | 夹爪 | [force] | ~50-100ms | 无 |
| 3 | `release` | 夹爪 | *(无)* | ~50ms | 无 |
| 4 | `push` | 物体交互 | direction, [distance], [velocity] | ~200-500ms | 无 |
| 5 | `pull` | 物体交互 | [direction], [distance], [force] | ~300-800ms | grasp, release, move_to |
| 6 | `rotate` | 物体交互 | angle, [velocity] | ~200-600ms | 需先grasp |
| 7 | `press` | 接触 | [force], [duration], [depth] | ~500-1500ms | move_to |
| 8 | `sweep` | 区域 | area_start, area_end, [z_height], [passes] | ~1000-5000ms | move_to |
| 9 | `tap` | 轻触 | [force], [depth], [repetitions] | ~100-500ms | move_to |
| 10 | `pick_place` | 复合 | from_pos, to_pos, [force] | ~800-2000ms | move_to, grasp, release |

### 添加新技能

#### 方法1：手动编写

```python
from swan.skills.base import PrimitiveSkill, SkillResult

class AlignSkill(PrimitiveSkill):
    def __init__(self, robot=None):
        super().__init__("align", "将物体与目标标记对齐", robot)

    def check_preconditions(self, params):
        if "target_marker" not in params:
            return False, "需要target_marker参数"
        return True, ""

    async def execute(self, params):
        # 你的对齐逻辑
        return SkillResult(True, "已对齐到标记")

# 注册
skill_manager.primitives["align"] = AlignSkill(robot)
```

#### 方法2：LLM自动生成

```python
code_prompt = skill_manager.generate_composite_skill_code(
    skill_name="stack_blocks",
    description="将一个积木堆叠到另一个上面",
    example_usage='await stack_blocks.execute({"bottom": "blue_cube", "top": "red_cube"})'
)
# 发送code_prompt给LLM → 接收Python代码 → 注册
skill_manager.register_composite("stack_blocks", llm_response_code)
```

---

<div align="center">

**9 Primitives + 1 Composite = Complete Desktop Manipulation Vocabulary**

</div>
