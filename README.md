# SWAN 2.0: Skill World Agent Network

<div align="center">

<img src="assets/swan_logo.jpeg" alt="SWAN Logo" width="200"/>

**[English](#english) | [中文](#中文)**

**A Skill-Centric Executable World Model for Evolving Long-Horizon Embodied Intelligence**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![No GPU Required](https://img.shields.io/badge/GPU-Not%20Required-brightgreen.svg)](#)
[![Robot: LeRobot](https://img.shields.io/badge/Robot-LeRobot%20SO--ARM101-purple.svg)](https://github.com/huggingface/lerobot)

</div>

---

## English

### SWAN Redefined

SWAN has evolved from its original meaning:

| Era | Definition | Focus |
|-----|-----------|-------|
| **SWAN 1.0** | Streaming World-Agent Nexus | API-driven embodied manipulation |
| **SWAN 2.0** | **Skill World Agent Network** | Skill-centric executable world model |

SWAN 2.0 is built on a single core insight:

> **Skills — not actions — are the fundamental units of world dynamics. A robot's world model should predict skill effects, not pixels. A robot's behavioral repertoire should evolve like an ecosystem, not a static library.**

### Three Core Abstractions

```
┌──────────────────────────────────────────────────────────────────┐
│                        SWAN 2.0                                   │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                   SKILL ECOLOGY                              │ │
│  │  ┌──────────┐   ┌──────────┐   ┌──────────┐                │ │
│  │  │  Split   │   │  Merge   │   │  Retire  │  … evolves!    │ │
│  │  └──────────┘   └──────────┘   └──────────┘                │ │
│  │  Grasp → BottleGrasp → DryBottleGrasp / WetBottleGrasp     │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                            │                                      │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │              EXECUTABLE WORLD MODEL (EWM)                    │ │
│  │  Predicts: skill preconditions + effects + affordance Δ     │ │
│  │  NOT pixels. NOT action sequences. Skill dynamics.          │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                            │                                      │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                   HARNESS RUNTIME                            │ │
│  │  Register → Select → Verify(pre) → Execute → Verify(post)   │ │
│  │  → Update Stats → Trigger Evolution → Loop                  │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                            │                                      │
│               API Backend (backend-agnostic)                      │
│          ROS / MoveIt / Isaac / OpenVLA / …                      │
└──────────────────────────────────────────────────────────────────┘
```

### Triple-Graph Architecture

SWAN 2.0 maintains three complementary graphs:

| Graph | Encodes | Example Edges |
|-------|---------|---------------|
| **Skill Graph** $\mathcal{G}_S$ | Execution order | `Open → Pick → Pour` |
| **Dependency Graph** $\mathcal{G}_D$ | Logical conditions | `Pick --requires→ Reachable` |
| **Evolution Graph** $\mathcal{G}_E$ | Skill phylogeny | `Grasp --specializes→ BottleGrasp` |

### Skill Ecology: Beyond Static Libraries

Unlike Voyager or Code-as-Policies, SWAN 2.0's skills **evolve**:

```text
Grasp
  ├── SoftGrasp
  │   ├── BottleGrasp
  │   │   ├── DryBottleGrasp     ← auto-split when success rate bifurcates
  │   │   └── WetBottleGrasp
  │   └── CupGrasp
  ├── PowerGrasp
  │   ├── KnifeGrasp
  │   └── HeavyObjectGrasp
  └── PrecisionGrasp
      └── SmallPartGrasp
```

**Evolution Operators:**

| Operator | Trigger | What Happens |
|----------|---------|-------------|
| **Split** | Var[success | context] exceeds threshold | Skill specializes into context-specific variants |
| **Merge** | Two skills have overlapping effects & preconditions | Consolidated into shared parent |
| **Retire** | EWMA success rate drops below threshold | Skill archived, removed from active pool |

### Harness Runtime

Harness is **not a planner**. Harness is the **skill operating system**:

1. **Register** — skill enters the ecology with pre/post-conditions and success prior
2. **Select** — EWM scores candidate skills by predicted effect match
3. **Verify (Pre)** — precondition check against current world state
4. **Execute** — skill execution with anomaly monitoring
5. **Verify (Post)** — effect prediction vs. actual outcome → refine EWM
6. **Update** — statistics updated; evolution triggers checked

### Bounded-Divergence Skill Retrieval

As the ecology grows to 1000+ skills, retrieval complexity stays constant:

$$\Phi(s \rightarrow s') = \begin{cases} \text{PRUNE} & \text{if } depth(s') > D_{max} \\ \text{PRUNE} & \text{if } score < \theta_{score} \\ \text{PRUNE} & \text{if } |children| > B_{max} \\ \text{PRUNE} & \text{if } s' \in path \\ \text{KEEP} & \text{otherwise} \end{cases}$$

Retrieval cost: $O(B_{max}^{D_{max}})$, independent of total skill count $N$.

### Quick Start

#### Installation

```bash
pip install -r requirements.txt
```

#### Basic Usage (Mock Mode — No Hardware Required)

```python
import asyncio
from swan import StreamMindAgent

async def main():
    agent = StreamMindAgent(robot_mode="mock")
    result = await agent.run("Pick up the bottle and place it on the shelf")
    print(f"Success: {result['success']}")
    await agent.shutdown()

asyncio.run(main())
```

### Project Structure

```
swan/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── swan/                              # Core Python package
│   ├── agent.py                       # Main agent orchestrator
│   ├── planner.py                     # Hierarchical task planner
│   ├── reflection.py                  # RBS reflection module
│   ├── streaming_llm.py               # Pure-API streaming LLM client
│   ├── robot_interface.py             # LeRobot SO-ARM101 interface
│   ├── experience.py                  # Curriculum learning + replay buffer
│   ├── simulation.py                  # MuJoCo simulation engine
│   ├── config/agent_config.py         # Full configuration
│   ├── memory/dynamic_memory.py       # 3-tier memory system
│   └── skills/                        # Skill library
│       ├── base.py                    # PrimitiveSkill base class
│       ├── skill_manager.py           # Skill registry
│       ├── primitives/                # 9 atomic skills
│       └── composites/                # pick_place composite
├── icra2027/                          # ICRA 2027 paper
│   ├── swan2_icra2027.tex             # Main paper (IEEE format)
│   ├── README.md                      # Paper overview
│   └── figures/                       # Paper figures
├── experiments/                       # Experiment scripts
├── assets/                            # Images & diagrams
│   ├── swan.png                       # Framework diagram
│   └── swan_logo.jpeg                 # SWAN logo
└── tests/                             # Test cases
```

### API Configuration

SWAN 2.0 uses a **backend-agnostic** API layer:

| Component | Default Model | Purpose |
|-----------|--------------|---------|
| Primary Reasoning | `deepseek-ai/DeepSeek-V3.2` | Plan generation, reflection, code gen |
| Fast Responses | `Qwen/Qwen3.5-122B-A10B` | Quick decisions, simple queries |
| Embeddings | `BAAI/bge-m3` | Memory retrieval, semantic similarity |

> **Note**: API is the implementation detail, not the contribution. The core architecture works with any backend — local GPUs, cloud APIs, or on-device models.

### Citation

```bibtex
@inproceedings{swan2_2027_icra,
  title     = {SWAN 2.0: Skill World Agent Network —
               A Skill-Centric Executable World Model
               for Evolving Long-Horizon Embodied Intelligence},
  author    = {Anonymous},
  booktitle = {IEEE International Conference on
               Robotics and Automation (ICRA)},
  year      = {2027}
}
```

### License

MIT License.

---

## 中文

### SWAN 重新定义

| 版本 | 全称 | 焦点 |
|------|------|------|
| **SWAN 1.0** | Streaming World-Agent Nexus | API驱动的具身操作 |
| **SWAN 2.0** | **Skill World Agent Network** | 以技能为中心的可执行世界模型 |

核心洞察：

> **技能——而非动作——是世界动力学的基本单元。机器人的世界模型应该预测技能效果，而非像素。机器人的行为库应该像生态系统一样进化，而非静态库。**

### 三大核心抽象

1. **技能生态（Skill Ecology）**：技能不是静态列表，而是会分裂、合并、泛化和淘汰的活系统。
2. **可执行世界模型（EWM）**：预测技能的前提条件、状态变化和可供性变化，而非原始像素或动作序列。
3. **Harness运行时**：管理技能的完整生命周期——注册→选择→验证→执行→统计更新→进化触发。

### 技能进化示例

```text
Grasp (抓取)
  ├── SoftGrasp (软抓取)
  │   ├── BottleGrasp (瓶子抓取)
  │   │   ├── DryBottleGrasp (干瓶子)
  │   │   └── WetBottleGrasp (湿瓶子)  ← 自动分裂
  │   └── CupGrasp (杯子抓取)
  ├── PowerGrasp (大力抓取)
  └── PrecisionGrasp (精确抓取)
```

### 一句话定义

> **SWAN是一个以技能为中心的可执行世界模型，将技能而非动作视为世界动力学的基本单元，并维护一个不断进化的技能生态，面向长程具身智能。**

---

<div align="center">

**SWAN 2.0: Skills evolve. The world model predicts effects. Harness manages the lifecycle.**

*"Skills are the semantic atoms of world interaction."*

</div>
