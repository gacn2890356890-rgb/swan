# SWAN: A Streaming World-Agent Nexus for API-Driven Embodied Manipulation

<div align="center">

<img src="assets/swan_logo.jpeg" alt="SWAN Logo" width="200"/>

**[English](#english) | [中文](#中文)**

**Pure-API Embodied Manipulation Agent with Streaming Reasoning and Adaptive Memory**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![No GPU Required](https://img.shields.io/badge/GPU-Not%20Required-brightgreen.svg)](#)
[![API: SiliconFlow](https://img.shields.io/badge/API-SiliconFlow-orange.svg)](https://siliconflow.cn)
[![Robot: LeRobot](https://img.shields.io/badge/Robot-LeRobot%20SO--ARM101-purple.svg)](https://github.com/huggingface/lerobot)

</div>

---

## English

### Overview

**SWAN** (Streaming World-Agent Nexus) is the first **pure-API-driven World Action Model (WAM)** for embodied manipulation. It decouples cloud-scale LLM reasoning from edge-side execution: the cloud provides streaming world prediction and action generation via pure API calls (SiliconFlow), while the edge executes actions on a **CPU-only** LeRobot SO-ARM101 arm — **no GPU required**.

![SWAN Framework](assets/swan.png)

### Key Features

| Feature | Description |
|---------|-------------|
| 🚀 **Streaming Reasoning** | Token-level real-time planning — acts on partial predictions as tokens arrive. Time-to-first-action: **3.3–5.4s** (1.4–2.4× faster than non-streaming) |
| 🧠 **Three-Tier Dynamic Memory** | Working Memory (1:1) → Short-Term Memory (8:1 compression) → Long-Term Memory (archival). **80%** memory footprint reduction |
| 🔧 **Hierarchical Skill Library** | 10 primitive skills + auto-composed composite skills with pre/post-condition verification. Autonomous skill discovery via code generation |
| 🔄 **Reflective Backtracking (RBS)** | Fail → Reflect → Revise → Retry loop inspired by Reflective Backtracking Search. Entropy-guided backtracking with dual-space measurement |
| 📈 **Curriculum Learning** | Automatic difficulty scaling across 8 levels, prioritized experience replay, cross-task generalization |
| ☁️ **100% API-Driven** | All neural computation via SiliconFlow API (DeepSeek-V3.2, Qwen3.5, BAAI/bge-m3). Zero local GPU |
| 🦾 **LeRobot Compatible** | Unified interface for LeRobot SO-ARM101. Supports both real hardware and simulated (mock) modes |
| ✅ **Formal Verification** | Pre/post-condition checking on every action. Safety bounds enforced in hardware layer |

### Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         CLOUD (API)                               │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐  │
│  │ DeepSeek-V3.2│   │  Qwen3.5     │   │  BAAI/bge-m3         │  │
│  │  (Planning)  │   │  (Fast Resp) │   │  (Embeddings)        │  │
│  └──────┬───────┘   └──────┬───────┘   └──────────┬───────────┘  │
│         └──────────────────┼──────────────────────┘              │
│                            │ API Calls                            │
├────────────────────────────┼──────────────────────────────────────┤
│                         EDGE (CPU)                                │
│  ┌─────────────────────────▼──────────────────────────────────┐   │
│  │                  SWAN Agent Core                            │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────┐ │   │
│  │  │ Streaming│  │ 3-Tier   │  │ Skill    │  │ Reflection │ │   │
│  │  │ Planner  │  │ Memory   │  │ Library  │  │ Module     │ │   │
│  │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └─────┬──────┘ │   │
│  │       └──────────────┴────────────┴──────────────┘         │   │
│  └─────────────────────────┬──────────────────────────────────┘   │
│                            │                                      │
│  ┌─────────────────────────▼──────────────────────────────────┐   │
│  │            LeRobot SO-ARM101 Interface                      │   │
│  │  move_to │ grasp │ release │ push │ pick_place │ ...        │   │
│  └─────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

### Project Structure

```
swan/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── swan/                              # Core Python package
│   ├── __init__.py                    # Package entry
│   ├── agent.py                       # Main agent orchestrator (StreamMindAgent)
│   ├── planner.py                     # Streaming hierarchical task planner
│   ├── reflection.py                  # RBS reflection & self-learning module
│   ├── streaming_llm.py               # Pure-API streaming LLM client
│   ├── robot_interface.py             # LeRobot SO-ARM101 interface
│   ├── experience.py                  # Curriculum learning + prioritized replay
│   ├── simulation.py                  # MuJoCo state simulation engine
│   ├── config/
│   │   └── agent_config.py            # Full configuration (API, Robot, Memory, Skill)
│   ├── memory/
│   │   └── dynamic_memory.py          # 3-tier memory system (Episodic/Semantic/Skill)
│   └── skills/
│       └── skill_manager.py           # Primitive & composite skill library
├── experiments/                       # Experiment scripts
│   ├── swan_experiment.py             # SWAN benchmark suite (5 tasks × 6 agents)
│   ├── swan_vlm_experiment.py         # VLM streaming validation (MuJoCo)
│   ├── run_experiments.py             # Experiment runner
│   ├── generate_results.py            # Results visualization
│   ├── generate_streaming_timeline.py # Streaming timeline figures
│   ├── generate_vlm_figures.py        # VLM analysis figures
│   ├── render_paper_shot.py           # Paper-quality rendering
│   └── get_real_plans.py              # Real plan extraction
├── assets/                            # Images & diagrams
│   ├── swan.png                       # SWAN framework diagram
│   └── swan_logo.jpeg                 # SWAN logo
├── tests/
│   └── test_cases.json                # Test case definitions
└── scripts/
    └── run_tests.ps1                  # Test runner (PowerShell)
```

### Quick Start

#### Installation

```bash
pip install -r requirements.txt
```

**Dependencies**: `aiohttp`, `numpy`, `requests`, `matplotlib` (for figures only), `lerobot` (for real hardware only)

#### Configuration

Edit `swan/config/agent_config.py` or set environment variables:

```python
from swan.config.agent_config import AgentConfig

config = AgentConfig()
config.api.api_key = "your-siliconflow-api-key"
config.api.primary_model = "deepseek-ai/DeepSeek-V3.2"
```

#### Basic Usage (Mock Mode — No Hardware Required)

```python
import asyncio
from swan import StreamMindAgent

async def main():
    agent = StreamMindAgent(robot_mode="mock")

    result = await agent.run("Pick up the red block and place it on the blue plate")
    print(f"Success: {result['success']}")
    print(f"Steps: {result['memory_stats']}")

    await agent.shutdown()

asyncio.run(main())
```

#### Run Experiments

```bash
# Full benchmark suite (5 tasks, 6 agent variants)
python experiments/swan_experiment.py

# Quick test (2 episodes per task)
python experiments/swan_experiment.py --quick

# Generate figures from saved results
python experiments/swan_experiment.py --figures-only
```

### Skill Library (Atomic Actions)

SWAN provides a hierarchical skill library with 10 primitive skills and automatic composite skill composition.

#### Primitive Skills

| Skill | Signature | Description | Preconditions |
|-------|-----------|-------------|---------------|
| `move_to` | `(x, y, z, orientation?, velocity?)` | Move end-effector to target 3D position | Target within workspace bounds (±0.3m xy, 0–0.4m z) |
| `grasp` | `(object, force?)` | Close gripper to grasp an object | Gripper open, object within reach |
| `release` | `()` | Open gripper to release object | Gripper holding object |
| `push` | `(object, direction, distance?)` | Push object in direction | Object on table surface |
| `pull` | `(object, direction, distance?)` | Pull object toward gripper | Object reachable |
| `rotate` | `(object, angle)` | Rotate object about vertical axis | Object grasped |
| `press` | `(object, force)` | Press down on object | Object below gripper |
| `pick_place` | `(object, from_pos, to_pos)` | Composite: move+grasp+move+release | — |
| `sweep` | `(area_start, area_end)` | Sweep across an area | Clear path |
| `tap` | `(object, force)` | Tap object lightly | Object within reach |

#### Composite Skills (Auto-Generated)

The agent can autonomously generate new composite skills via LLM code generation. For example, `pick_place` is a built-in composite:

```python
# Auto-composed from primitives: move_to + grasp + move_to + release
async def pick_place(obj, from_pos, to_pos):
    await move_to(from_pos[0], from_pos[1], from_pos[2] + 0.05)
    await move_to(from_pos[0], from_pos[1], from_pos[2])
    await grasp(obj)
    await move_to(from_pos[0], from_pos[1], from_pos[2] + 0.1)
    await move_to(to_pos[0], to_pos[1], to_pos[2] + 0.05)
    await release()
```

### Memory System

SWAN's three-tier memory is the core innovation enabling long-horizon reasoning:

| Tier | Analog | Capacity | Compression | Access Pattern |
|------|--------|----------|-------------|----------------|
| **Working Memory (WM)** | Human working memory | Last 5 steps | 1:1 (lossless) | Most recent, always loaded |
| **Short-Term Memory (SM)** | Recent summaries | Last 10 segments | 8:1 (compressed) | Segment-level retrieval |
| **Long-Term Memory (LM)** | Archived knowledge | Unlimited | Semantic index | Cosine similarity retrieval |

**Memory Efficiency**: SWAN achieves **80% reduction** in memory footprint compared to full-history approaches, enabling 200+ step reasoning chains without context overflow.

### Agent Loop

```
┌──────────────────────────────────────────────────────────┐
│                  MAIN AGENT LOOP                          │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  Phase 1: OBSERVE                                        │
│    └─ Get robot pose, gripper state, workspace view       │
│                                                           │
│  Phase 2: RETRIEVE                                       │
│    └─ Query 3-tier memory for relevant experiences        │
│                                                           │
│  Phase 3: STREAM PLAN                                    │
│    └─ Generate plan token-by-token via API               │
│    └─ Act on partial plan as confidence reaches threshold  │
│                                                           │
│  Phase 4: EXECUTE with REFLECTION                        │
│    └─ For each step:                                      │
│       ├─ Check preconditions                              │
│       ├─ Execute skill                                    │
│       ├─ Observe outcome                                  │
│       ├─ Evaluate success                                 │
│       └─ If failed: reflect → revise → retry/abort        │
│                                                           │
│  Phase 5: LEARN                                          │
│    └─ Record episode in memory                            │
│    └─ Abstract semantic knowledge                         │
│    └─ Update skill statistics                             │
│    └─ Suggest next curriculum task                        │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

### Experiment Benchmarks

SWAN is evaluated on 5 embodied manipulation tasks:

| Task | Steps Required | Description |
|------|---------------|-------------|
| **Pick and Place** | 4 | Pick target object, place at goal location |
| **Block Stacking** | 6 | Stack one cube on top of another |
| **Color Sorting** | 8 | Sort objects by color into left/right bins |
| **Table Sweeping** | 10 | Sweep scattered objects into center container |
| **Novel Object** | 5 | Manipulate unseen object shapes (triangular prism) |

**Agent Variants Evaluated**:
- **SWAN (Full)**: All components enabled
- **SWAN w/o Memory**: No memory system
- **SWAN w/o Streaming**: Non-streaming plan generation
- **SWAN w/o Beam**: No beam search alternatives
- **Heuristic (Open-Loop)**: Scripted policy baseline
- **Random Policy**: Random action baseline

### API Configuration

SWAN uses **SiliconFlow** (硅基流动) as the API provider:

| Component | Model | Purpose |
|-----------|-------|---------|
| Primary Reasoning | `deepseek-ai/DeepSeek-V3.2` | Plan generation, reflection, code generation |
| Fast Responses | `Qwen/Qwen3.5-122B-A10B` | Quick decisions, simple queries |
| Embeddings | `BAAI/bge-m3` | Memory retrieval, semantic similarity |

**Cost Estimate**: Running the full benchmark suite (5 tasks × 8 episodes × 6 agents) costs approximately **¥50–100** in API fees — less than a single GPU-hour rental.

### Citation

```bibtex
@inproceedings{swan2026corl,
  title     = {SWAN: A Streaming World-Agent Nexus for API-Driven Embodied Manipulation},
  author    = {Anonymous},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026}
}
```

### License

MIT License. See [LICENSE](LICENSE) for details.

### Acknowledgments

- **LeRobot** (HuggingFace) for the SO-ARM101 robot interface
- **SiliconFlow** (硅基流动) for API infrastructure
- Inspired by: AlphaGeometry (DeepMind), Voyager (Wang et al.), Reflexion (Shinn et al.), Generative Agents (Park et al.), Code-as-Policies (Liang et al.), ReKep (Huang et al.)

---

## 中文

### 概述

**SWAN**（Streaming World-Agent Nexus，流式世界-智能体联结）是首个**纯API驱动的世界动作模型（WAM）**，面向具身操作任务。它将云端大规模LLM推理与边缘端执行解耦：云端通过纯API调用（硅基流动）提供流式世界预测和动作生成，边缘端在**仅CPU**的LeRobot SO-ARM101机械臂上执行——**无需GPU**。

### 核心特性

| 特性 | 说明 |
|------|------|
| 🚀 **流式推理** | Token级实时规划——在token到达时即可开始行动。首次动作时间：**3.3–5.4秒**（比非流式快1.4–2.4倍） |
| 🧠 **三层动态记忆** | 工作记忆(1:1) → 短期记忆(8:1压缩) → 长期记忆(归档)。**80%** 内存占用减少 |
| 🔧 **分层技能库** | 10个原子技能 + 自动组合的复合技能，带前置/后置条件验证。支持通过代码生成自主发现新技能 |
| 🔄 **反思回溯(RBS)** | 失败→反思→修正→重试循环。熵引导的双空间回溯搜索 |
| 📈 **课程学习** | 8级自动难度缩放，优先级经验回放，跨任务泛化 |
| ☁️ **100% API驱动** | 所有神经网络计算通过硅基流动API（DeepSeek-V3.2, Qwen3.5, BAAI/bge-m3）。零本地GPU |
| 🦾 **LeRobot兼容** | 统一的LeRobot SO-ARM101接口。支持真实硬件和模拟(mock)两种模式 |
| ✅ **形式化验证** | 每个动作执行前置/后置条件检查。硬件层强制执行安全边界 |

### 快速开始

#### 安装

```bash
pip install -r requirements.txt
```

#### 基础使用（Mock模式——无需硬件）

```python
import asyncio
from swan import StreamMindAgent

async def main():
    agent = StreamMindAgent(robot_mode="mock")
    result = await agent.run("把红色积木捡起来放到蓝色盘子上")
    print(f"成功: {result['success']}")
    await agent.shutdown()

asyncio.run(main())
```

### 技能库（原子动作）

SWAN提供分层技能库，包含10个原子技能和自动复合技能组合。

| 技能 | 函数签名 | 描述 |
|------|---------|------|
| `move_to` | `(x, y, z, orientation?, velocity?)` | 移动末端执行器到目标3D位置 |
| `grasp` | `(object, force?)` | 闭合夹爪抓取物体 |
| `release` | `()` | 打开夹爪释放物体 |
| `push` | `(object, direction, distance?)` | 沿方向推动物体 |
| `pull` | `(object, direction, distance?)` | 拉动物体靠近夹爪 |
| `rotate` | `(object, angle)` | 绕垂直轴旋转物体 |
| `press` | `(object, force)` | 向下按压物体 |
| `pick_place` | `(object, from_pos, to_pos)` | 复合技能：移动+抓取+移动+释放 |
| `sweep` | `(area_start, area_end)` | 清扫一个区域 |
| `tap` | `(object, force)` | 轻触物体 |

### 记忆系统

| 层级 | 类比 | 容量 | 压缩比 | 访问模式 |
|------|------|------|--------|----------|
| **工作记忆(WM)** | 人类工作记忆 | 最近5步 | 1:1（无损） | 始终加载 |
| **短期记忆(SM)** | 近期摘要 | 最近10段 | 8:1（压缩） | 段级检索 |
| **长期记忆(LM)** | 归档知识 | 无限制 | 语义索引 | 余弦相似度检索 |

### 智能体主循环

```
┌──────────────────────────────────────────────────────────┐
│                  智能体主循环                              │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  阶段1: 观察 (OBSERVE)                                    │
│    └─ 获取机械臂位姿、夹爪状态、工作空间视图               │
│                                                           │
│  阶段2: 检索 (RETRIEVE)                                   │
│    └─ 查询三层记忆，获取相关经验                           │
│                                                           │
│  阶段3: 流式规划 (STREAM PLAN)                            │
│    └─ 通过API逐token生成计划                              │
│    └─ 置信度达阈值时立即行动（不等完整计划）               │
│                                                           │
│  阶段4: 执行与反思 (EXECUTE + REFLECT)                    │
│    └─ 对每个步骤:                                         │
│       ├─ 检查前置条件                                     │
│       ├─ 执行技能                                         │
│       ├─ 观察结果                                         │
│       ├─ 评估成功                                         │
│       └─ 失败时: 反思 → 修正 → 重试/中止                  │
│                                                           │
│  阶段5: 学习 (LEARN)                                      │
│    └─ 记录经验到记忆                                      │
│    └─ 抽象语义知识                                        │
│    └─ 更新技能统计                                        │
│    └─ 建议下一课程任务                                    │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

### 实验基准

SWAN在5个具身操作任务上评估：

| 任务 | 所需步数 | 描述 |
|------|---------|------|
| **取放(Pick and Place)** | 4 | 拾取目标物体，放置到目标位置 |
| **堆叠(Block Stacking)** | 6 | 将一个立方体堆叠到另一个上面 |
| **颜色分类(Color Sorting)** | 8 | 按颜色将物体分类到左/右容器 |
| **桌面清扫(Table Sweeping)** | 10 | 将散落物体扫入中央容器 |
| **新物体(Novel Object)** | 5 | 操作未见过的物体形状（三棱柱） |

### API配置

SWAN使用**硅基流动(SiliconFlow)**作为API提供商：

| 组件 | 模型 | 用途 |
|------|------|------|
| 主推理 | `deepseek-ai/DeepSeek-V3.2` | 计划生成、反思、代码生成 |
| 快速响应 | `Qwen/Qwen3.5-122B-A10B` | 快速决策、简单查询 |
| 嵌入向量 | `BAAI/bge-m3` | 记忆检索、语义相似度 |

---

<div align="center">

**SWAN: Decouple Cloud Reasoning from Edge Execution**

*"The cloud thinks. The edge acts. Streaming connects them."*

</div>
