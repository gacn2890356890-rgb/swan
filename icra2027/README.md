# SWAN 2.0 — ICRA 2027 Submission

> **Skill World Agent Network: A Skill-Centric Executable World Model for Evolving Long-Horizon Embodied Intelligence**

## Folder Structure

```
icra2027/
├── README.md                    # This file
├── swan2_icra2027.tex           # Main paper (IEEE ICRA format)
├── sections/                    # Paper sections (modular)
├── figures/                     # Paper figures (generated from experiments)
└── supplementary/               # Supplementary materials
```

## Key Definitions

### SWAN 2.0 Redefined

| Old (SWAN 1.0) | New (SWAN 2.0) |
|---|---|
| Streaming World-Agent Nexus | **Skill World Agent Network** |
| API orchestration framework | **Skill-centric executable world model** |
| Cloud API → Edge execution | **Skill Ecology + EWM + Harness** |
| Flat skill library | **Evolving skill ecosystem** |

### Core Architecture

```
Task
  ↓
Harness Runtime (skill lifecycle manager)
  ↓
Skill Selection (bounded-divergence retrieval, O(B_max^D_max))
  ↓
Executable World Model (predicts skill effects, not pixels)
  ↓
API Execution (ROS/MoveIt/OpenVLA — backend-agnostic)
  ↓
Verification + Memory Update + Skill Evolution
```

### Triple-Graph Representation

| Graph | Encodes | Edge Types |
|-------|---------|-----------|
| **Skill Graph** | Execution order | `s₁ → s₂` (transition probability) |
| **Dependency Graph** | Logical conditions | `requires`, `enables`, `blocks` |
| **Evolution Graph** | Skill phylogeny | `specializes`, `generalizes`, `merges_from` |

### Skill Ecology Operators

| Operator | Trigger | Effect |
|----------|---------|--------|
| **Split** | Var[SR | context] > τ_split | Bifurcate into context-specific variants |
| **Merge** | EffectIoU > τ_merge ∧ PreSim > τ_sim | Consolidate overlapping skills |
| **Retire** | EWMA-SR < τ_retire | Archive stale skills |

### One-Sentence Definition

> **SWAN is a skill-centric executable world model that treats skills — not actions — as the fundamental units of world dynamics, and maintains an evolving skill ecology for long-horizon embodied intelligence.**

## Status

- [ ] Full empirical validation (API credits pending)
- [ ] Figures generated from real experiment JSON
- [ ] Triple-graph visualization
- [ ] Evolution tree diagram
- [ ] Real-robot validation (SO-ARM101)
- [x] Conceptual framework
- [x] Architecture design
- [x] Paper draft

## Compilation

```powershell
# Using tectonic (no full TeX distribution needed)
cd D:\projects\latex
.\setup-path.ps1
cd D:\projects\swan\icra2027
tectonic swan2_icra2027.tex

# Or with pdflatex (requires MiKTeX/TeX Live)
pdflatex swan2_icra2027.tex
bibtex swan2_icra2027
pdflatex swan2_icra2027.tex
pdflatex swan2_icra2027.tex
```

## Design Constraints

- **API is NOT the contribution** — it's the execution backend. The core novelty is skill ecology + executable world model + harness runtime.
- **All figures must read from real experiment JSON** — no hardcoded data.
- **No fabricated results** — mark unfinished experiments as "Coming Soon."
- **Backend-agnostic** — today's API could be tomorrow's local inference; the architecture doesn't depend on it.
