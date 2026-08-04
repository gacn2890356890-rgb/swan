# CLAUDE.md — SWAN 2.0 ICRA 2027 Paper

This file provides guidance for working on the SWAN 2.0 ICRA 2027 submission.

## Quick Reference

- **Target**: ICRA 2027 (IEEE International Conference on Robotics and Automation)
- **Format**: IEEEtran (6 pages + supplementary)
- **Main file**: `swan2_icra2027.tex`
- **Supplementary**: `supplementary.tex`
- **Status**: Paper draft complete; experiments pending (API credits needed)

## Compilation

```powershell
cd D:\projects\latex
.\setup-path.ps1                          # Add tectonic to PATH
cd D:\projects\swan\icra2027
tectonic swan2_icra2027.tex               # Single-pass compilation

# Or with pdflatex
pdflatex swan2_icra2027.tex
bibtex swan2_icra2027
pdflatex swan2_icra2027.tex
pdflatex swan2_icra2027.tex
```

## Core Thesis (One Sentence)

> SWAN is a skill-centric executable world model that treats skills — not actions — as the fundamental units of world dynamics, and maintains an evolving skill ecology for long-horizon embodied intelligence.

## Paper Architecture

| Section | Status | Key Claims |
|---------|--------|-----------|
| 1. Introduction | Done | Three-layered argument: skill > action, ecology > library, effect prediction > pixel prediction |
| 2. Related Work | Done | VLA, world models, memory systems, skill evolution |
| 3. SWAN Framework | Done | Skill Ecology, EWM, Harness, Triple-Graph, Bounded Retrieval |
| 4. Experimental Design | Design ready | 5 RQs, 8 tasks, 6 baselines, 6 ablations |
| 5. Discussion | Done | Limitations (API, cold start, evolution quality), future work |
| 6. Conclusion | Done | Restates thesis |

## Key Definitions (Precise, for Reviewer Defense)

1. **Skill** (n.): A semantic unit of robot behavior defined by a triple (preconditions, execution body, expected effects). Skills are the atoms of world dynamics; actions are the sub-atomic particles.

2. **Skill Ecology** (n.): A dynamic population of skills that evolves through mutation (Split), consolidation (Merge), and extinction (Retire), governed by statistical triggers computed from execution history.

3. **Executable World Model (EWM)** (n.): A predictive model that maps (skill, context) → (predicted affordance changes, relation changes, risk estimates), enabling planning over skill effects rather than raw states.

4. **Harness Runtime** (n.): The skill operating system — manages skill registration, selection, execution, verification, memory, statistics, and evolution within a unified triple-graph data structure.

5. **Triple-Graph** (n.): Three complementary directed graphs: Skill Graph (execution order), Dependency Graph (logical conditions typed as requires/enables/blocks), Evolution Graph (skill phylogeny typed as specializes/generalizes/merges_from).

## Experiment Plan (API Credits Needed)

### Core Result: Skill Scale Curve
- Skill count: 10 → 50 → 100 → 200 → 500 → 1000
- Hypothesis: SWAN 2.0 maintains ~constant SR, baselines degrade
- Runner: `ERBS/run_harness_final.py` (adapt for skill ecology)

### Baselines (6)
1. SWAN 1.0 (flat library)
2. Voyager-style (accumulation, no evolution)
3. Code-as-Policies (no persistent skills)
4. Embodied-RAG (semantic forest)
5. SEEA-R1 (MCTS)
6. Flat Cosine (embedding Top-K)

### Ablations (6)
1. Full SWAN 2.0
2. − Ecology (no evolution operators)
3. − EWM (action-level planning)
4. − Harness (no lifecycle management)
5. − Φ (unbounded retrieval)
6. Flat library only

## Design Constraints (Academic Integrity)

- ⛔ **NO fabricated data** — all figures must read from real experiment JSON
- ⛔ **API is NOT the contribution** — it's the backend; core is skill ecology + EWM + Harness
- ⛔ **No imaginary baselines** — only cite published numbers with explicit refs
- ⛔ **All "Coming Soon" markers must be replaced** before submission
- ✅ **Honest negative results are valid** — report them truthfully

## Related Projects to Cross-Reference

| Project | Dir | Relevance |
|---------|-----|----------|
| SWAN 1.0 code | `../swan/` | Primitive skills, agent loop, memory system |
| SWAN CoRL paper | `../SWAN(CoRL)/` | Prior experiments, figures, results |
| LaTTe/Harness | `../../ERBS/` | Skill evolution, decision ledger, meta-learning |
| EdgeVLA plan | `../EdgeVLA_完整研究规划.md` | Memory-graph retrieval, bounded Φ |
| StreamMind | `../../stream_mind/` | Agent architecture, streaming reasoning |

## Figure Generation Pipeline (When Ready)

```python
# 1. Run experiments → JSON
python experiments/swan_ecology_experiment.py --skill-scale 10,50,100,200,500,1000

# 2. Generate figures from JSON
python icra2027/figures/fig_skill_scale.py        # Expected Fig 3
python icra2027/figures/fig_ablation.py            # Expected Fig 4
python icra2027/figures/fig_evolution_tree.py      # Expected Fig 2
python icra2027/figures/fig_triple_graph.py        # Expected Fig 1

# 3. Compile paper
tectonic swan2_icra2027.tex
```

## Reviewer Anticipation

Likely concerns and prepared responses:

| Concern | Response in Paper |
|---------|------------------|
| "No experiments" | Marked as "Coming Soon"; design is complete and falsifiable |
| "Just an API wrapper" | Section 5 explicitly states API is implementation detail; core is EWM + Ecology |
| "Voyager already does skills" | Voyager accumulates; SWAN evolves (Split/Merge/Retire). Different mechanism. |
| "How is EWM different from Dreamer?" | Dreamer predicts pixels; EWM predicts structured skill effects (affordances, relations). |
| "Triple-graph seems complex" | Each graph answers one question: what next? what needed? where from? |
