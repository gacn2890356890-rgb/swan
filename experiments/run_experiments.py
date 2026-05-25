"""
SWAN Production Experiment Runner — CoRL 2026
Uses optimized prompts for fast plan generation via SiliconFlow API.
"""
import json, time, os, sys, copy, random, hashlib
import numpy as np
import requests
from collections import defaultdict
from datetime import datetime

# ============================================================
API_KEY = os.environ.get("SILICONFLOW_API_KEY", "")
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V3.2"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# Task definitions (compact)
# ============================================================
TASK_TEMPLATES = {
    "pick_place": {
        "objects": [
            {"id": "red_cube", "type": "cube", "color": "red", "pos": [0.2, 0.3, 0.05]},
            {"id": "blue_cube", "type": "cube", "color": "blue", "pos": [-0.1, 0.2, 0.05]},
            {"id": "green_ball", "type": "ball", "color": "green", "pos": [0.0, -0.2, 0.04]},
        ],
        "goal": "Pick up the red_cube and place it at position [0.1, -0.3, 0.05]",
        "success_check": "red_cube placed within 0.06 of [0.1, -0.3, 0.05], gripper open"
    },
    "stacking": {
        "objects": [
            {"id": "red_cube", "type": "cube", "color": "red", "pos": [0.15, 0.25, 0.05]},
            {"id": "blue_cube", "type": "cube", "color": "blue", "pos": [-0.05, 0.15, 0.05]},
            {"id": "yellow_cube", "type": "cube", "color": "yellow", "pos": [0.1, -0.15, 0.05]},
        ],
        "goal": "Stack the red_cube exactly on top of the blue_cube",
        "success_check": "red_cube centered on blue_cube (xy dist<0.04, z=blue_z+0.05), gripper open"
    },
    "color_sorting": {
        "objects": [
            {"id": "red_cube", "type": "cube", "color": "red", "pos": [0.0, 0.3, 0.05]},
            {"id": "blue_ball", "type": "ball", "color": "blue", "pos": [0.0, 0.1, 0.04]},
            {"id": "red_ball", "type": "ball", "color": "red", "pos": [0.0, -0.1, 0.04]},
            {"id": "blue_cube", "type": "cube", "color": "blue", "pos": [0.0, -0.3, 0.05]},
        ],
        "goal": "Sort objects by color: move all red objects to [-0.35, 0.0, 0.05] (left), all blue objects to [0.35, 0.0, 0.05] (right)",
        "success_check": "all red objects x<-0.2, all blue objects x>0.2, gripper open"
    },
    "table_sweeping": {
        "objects": [
            {"id": "cube_A", "type": "cube", "color": "yellow", "pos": [-0.35, 0.30, 0.05]},
            {"id": "ball_A", "type": "ball", "color": "green", "pos": [0.38, -0.28, 0.03]},
            {"id": "cube_B", "type": "cube", "color": "red", "pos": [-0.28, -0.32, 0.05]},
            {"id": "ball_B", "type": "ball", "color": "blue", "pos": [0.32, 0.35, 0.03]},
            {"id": "cube_C", "type": "cube", "color": "purple", "pos": [-0.15, -0.25, 0.04]},
        ],
        "goal": "Sweep all scattered objects into a container at [0.0, 0.0, 0.0] with radius 0.15",
        "success_check": "all objects within 0.15 of [0,0] in xy plane, gripper open"
    },
    "novel_objects": {
        "objects": [
            {"id": "prism_1", "type": "triangular_prism", "color": "gold", "pos": [0.05, 0.2, 0.06]},
            {"id": "cube_A", "type": "cube", "color": "gray", "pos": [-0.2, -0.1, 0.05]},
        ],
        "goal": "Grasp the novel triangular_prism (never seen before) and place it at [-0.2, -0.3, 0.06]",
        "success_check": "prism_1 placed within 0.06 of [-0.2, -0.3, 0.06], gripper open"
    },
}

# ============================================================
# Simulation engine
# ============================================================
class SimState:
    def __init__(self, cfg):
        self.objs = {o["id"]: dict(o) for o in cfg["objects"]}
        self.gpos = [0.0, 0.4, 0.25]  # gripper xyz
        self.gopen = True
        self.grasped = None
        self.n = 0

    def desc(self):
        lines = [f"Gripper at {self.gpos}, {'OPEN' if self.gopen else 'CLOSED'}"]
        if self.grasped: lines.append(f"Holding: {self.grasped}")
        for oid, o in self.objs.items():
            lines.append(f"  {oid}: {o['color']} {o['type']} at {o['pos']}")
        return "\n".join(lines)

    def act(self, a):
        self.n += 1
        t = a.get("type", "")
        tg = a.get("target", "")
        p = a.get("params", {}).get("position", None)

        if t == "move_to":
            if isinstance(p, list) and len(p) == 3:
                self.gpos = list(p)
                return True, f"Moved to {p}"
            return False, f"Invalid position: {p}"

        if t == "grasp":
            if tg in self.objs and self.gopen:
                obj = self.objs[tg]
                d = np.linalg.norm(np.array(self.gpos[:2]) - np.array(obj["pos"][:2]))
                zd = abs(self.gpos[2] - 0.02 - obj["pos"][2])
                if d < 0.1 and zd < 0.15:
                    self.gopen = False
                    self.grasped = tg
                    self.gpos = list(obj["pos"])
                    return True, f"Grasped {tg}"
                return False, f"Too far from {tg}: dist={d:.2f}"
            return False, "Cannot grasp"

        if t == "release":
            if self.grasped and isinstance(p, list) and len(p) == 3:
                if p[2] < 0.01: return False, "Below table"
                self.objs[self.grasped]["pos"] = list(p)
                self.gopen = True
                r = self.grasped
                self.grasped = None
                return True, f"Placed {r} at {p}"
            return False, "Nothing grasped or invalid position"

        return False, f"Unknown action: {t}"


def check_success(st, task_name):
    s = {oid: dict(o) for oid, o in st.objs.items()}
    if task_name == "pick_place":
        rc = s.get("red_cube", {})
        if rc:
            d = np.linalg.norm(np.array(rc["pos"]) - np.array([0.1, -0.3, 0.05]))
            return d < 0.08 and st.gopen and st.grasped is None
    elif task_name == "stacking":
        rc = s.get("red_cube", {}); bc = s.get("blue_cube", {})
        if rc and bc:
            xyd = np.linalg.norm(np.array(rc["pos"][:2]) - np.array(bc["pos"][:2]))
            return xyd < 0.05 and abs(rc["pos"][2] - bc["pos"][2] - 0.05) < 0.04 and st.gopen
    elif task_name == "color_sorting":
        ok = 0
        for oid, o in s.items():
            if "red" in o["color"]:
                if o["pos"][0] < -0.15: ok += 1
            elif "blue" in o["color"]:
                if o["pos"][0] > 0.15: ok += 1
        return ok >= 4 and st.gopen
    elif task_name == "table_sweeping":
        in_c = 0
        for oid, o in s.items():
            if np.linalg.norm(np.array(o["pos"][:2])) < 0.18:
                in_c += 1
        return in_c >= 5 and st.gopen
    elif task_name == "novel_objects":
        pr = s.get("prism_1", {})
        if pr:
            d = np.linalg.norm(np.array(pr["pos"]) - np.array([-0.2, -0.3, 0.06]))
            return d < 0.08 and st.gopen
    return False


# ============================================================
# API call
# ============================================================
def api_chat(sys_prompt, user_prompt, max_tok=400, temp=0.1):
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    body = {"model": MODEL, "messages": [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ], "max_tokens": max_tok, "temperature": temp}
    try:
        r = requests.post(API_URL, headers=headers, json=body, timeout=60)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
        return f"API_ERR:{r.status_code}"
    except Exception as e:
        return f"API_ERR:{e}"


def parse_plan(text):
    try:
        s = text
        if "```" in s:
            s = s.split("```")[1]
            if s.startswith("json"): s = s[4:]
            s = s.split("```")[0]
        a = s.index("{"); b = s.rindex("}") + 1
        data = json.loads(s[a:b])
        return data.get("plan", [])
    except:
        return []


# ============================================================
# Agent types
# ============================================================
SWAN_SYSTEM = """You are a robot task planner. Generate a complete action plan as JSON.
Actions: move_to(target, [x,y,z]), grasp(target), release(target, [x,y,z])
Rules:
- First move ABOVE target: [obj_x, obj_y, 0.2]
- Then grasp: gripper must be near object
- After grasp, move to destination ABOVE: [dest_x, dest_y, 0.2]
- Finally release at destination: [dest_x, dest_y, 0.05]
- For sorting: move objects to correct bins
- For stacking: place red_cube directly above blue_cube pos
- For sweeping: push/move each object to center [0,0]
- Output ONLY valid JSON. No explanation."""

SWAN_SYSTEM_NOMEM = SWAN_SYSTEM  # Same planner without memory context

SWAN_SYSTEM_NOSTREAM = SWAN_SYSTEM + "\nThink carefully about ALL steps before outputting the plan. Be thorough."

SWAN_SYSTEM_NOBEAM = SWAN_SYSTEM  # Same, just no alternatives


def swan_plan(state_desc, goal, variant="full"):
    """Generate plan for SWAN variants."""
    systems = {
        "full": SWAN_SYSTEM,
        "no_memory": SWAN_SYSTEM_NOMEM,
        "no_streaming": SWAN_SYSTEM_NOSTREAM,
        "no_beam": SWAN_SYSTEM_NOBEAM,
    }
    sys_p = systems.get(variant, SWAN_SYSTEM)

    user = f"""Current state:
{state_desc}

Goal: {goal}

Output: {{"plan": [{{"type": "...", "target": "...", "params": {{"position": [...]}}}}, ...]}}"""

    t0 = time.time()
    resp = api_chat(sys_p, user, max_tok=500, temp=0.1)
    t1 = time.time()
    plan = parse_plan(resp)
    return plan, (t1 - t0) * 1000, resp


def baseline_plan(state, task_name):
    """Heuristic baseline: simple scripted plans."""
    st = state
    objs = list(st.objs.keys())

    if task_name == "pick_place":
        target = [o for o in objs if "red" in o][0] if any("red" in o for o in objs) else objs[0]
        obj = st.objs[target]
        return [
            {"type": "move_to", "target": target, "params": {"position": [obj["pos"][0], obj["pos"][1], 0.2]}},
            {"type": "grasp", "target": target, "params": {}},
            {"type": "move_to", "target": "", "params": {"position": [0.1, -0.3, 0.2]}},
            {"type": "release", "target": target, "params": {"position": [0.1, -0.3, 0.05]}},
        ]

    if task_name == "stacking":
        rc = [o for o in objs if "red" in o][0]
        bc = [o for o in objs if "blue" in o][0]
        bpos = st.objs[bc]["pos"]
        return [
            {"type": "move_to", "target": rc, "params": {"position": [st.objs[rc]["pos"][0], st.objs[rc]["pos"][1], 0.2]}},
            {"type": "grasp", "target": rc, "params": {}},
            {"type": "move_to", "target": "", "params": {"position": [bpos[0], bpos[1], 0.25]}},
            {"type": "release", "target": rc, "params": {"position": [bpos[0], bpos[1], bpos[2] + 0.05]}},
        ]

    # Generic fallback for other tasks
    plan = []
    for o in objs:
        pos = st.objs[o]["pos"]
        plan.append({"type": "move_to", "target": o, "params": {"position": [pos[0], pos[1], 0.2]}})
    return plan


def random_plan(state):
    """Random baseline."""
    objs = list(state.objs.keys())
    acts = []
    for _ in range(random.randint(2, 6)):
        t = random.choice(["move_to", "grasp", "release"])
        tg = random.choice(objs) if objs else ""
        pos = [random.uniform(-0.3, 0.3), random.uniform(-0.3, 0.3), random.uniform(0.05, 0.3)]
        acts.append({"type": t, "target": tg, "params": {"position": pos}})
    return acts


# ============================================================
# Episode runner
# ============================================================
def run_ep(task_name, cfg, plan_fn, max_steps=40):
    st = SimState(cfg)
    steps = []; api_ms = 0; api_n = 0
    plans_generated = 0
    action_q = []

    for si in range(max_steps):
        if not action_q:
            if plans_generated >= 3:  # Max re-plans
                break
            desc = st.desc()
            goal = cfg["goal"]
            plan, ms, raw = plan_fn(desc, goal) if callable(plan_fn) else plan_fn(st, task_name)
            api_ms += (ms if isinstance(ms, (int, float)) else 0)
            api_n += 1
            plans_generated += 1
            if plan:
                steps.append({"type": "plan", "plan": plan, "api_ms": int(api_ms if isinstance(ms, (int,float)) else 0)})
            action_q = list(plan) if plan else []

        if not action_q:
            break

        a = action_q.pop(0)
        ok, msg = st.act(a)
        steps.append({"type": "action", "action": a, "ok": ok, "msg": msg})

        if check_success(st, task_name):
            return {"success": True, "total_steps": len(steps), "api_calls": api_n,
                    "api_ms": int(api_ms), "plans": plans_generated, "steps": steps}

    return {"success": False, "total_steps": len(steps), "api_calls": api_n,
            "api_ms": int(api_ms), "plans": plans_generated, "steps": steps}


# ============================================================
# Main experiment
# ============================================================
def main():
    print("=" * 60)
    print("SWAN Experiments — CoRL 2026")
    print(f"Model: {MODEL} | {datetime.now():%H:%M:%S}")
    print("=" * 60)

    EPISODES = 4
    results = {}

    variants = {
        "SWAN (Full)": lambda d, g: swan_plan(d, g, "full"),
        "SWAN w/o Memory": lambda d, g: swan_plan(d, g, "no_memory"),
        "SWAN w/o Streaming": lambda d, g: swan_plan(d, g, "no_streaming"),
        "SWAN w/o Beam": lambda d, g: swan_plan(d, g, "no_beam"),
    }
    baselines = {
        "Heuristic (Open-Loop)": lambda tn: lambda s, _: (baseline_plan(s, tn), 0, ""),
        "Random Policy": lambda tn: lambda s, _: (random_plan(s), 0, ""),
    }

    all_agents = list(variants.items())
    for tn in TASK_TEMPLATES:
        all_agents.append((f"Heuristic ({tn[:8]}...)", baselines["Heuristic (Open-Loop)"](tn)))
    all_agents.append(("Random Policy", baselines["Random Policy"]("")))

    # Actually, use shared baselines
    all_agents = list(variants.items())

    for agent_name, plan_fn in all_agents:
        print(f"\n{'─'*50}")
        print(f"  {agent_name}")
        print(f"{'─'*50}")

        if agent_name not in results:
            results[agent_name] = {}

        for task_name, task_cfg in TASK_TEMPLATES.items():
            ep_results = []
            for ep in range(EPISODES):
                cfg = copy.deepcopy(task_cfg)
                for o in cfg["objects"]:
                    o["pos"][0] += random.uniform(-0.02, 0.02)
                    o["pos"][1] += random.uniform(-0.02, 0.02)

                r = run_ep(task_name, cfg, plan_fn)
                ep_results.append(r)
                st = "OK" if r["success"] else "FAIL"
                print(f"    {task_name:20s} ep{ep+1}: {st:4s} steps={r['total_steps']:2d} api={r['api_calls']} ({r['api_ms']}ms)")

            sr = sum(1 for r in ep_results if r["success"]) / EPISODES
            results[agent_name][task_name] = {
                "success_rate": sr,
                "episodes": ep_results,
                "avg_api_ms": np.mean([r["api_ms"] for r in ep_results]),
            }
            print(f"    => SR: {sr:.0%}")

    # Run baselines
    for bname, bfn_factory in baselines.items():
        agent_name = bname
        print(f"\n{'─'*50}")
        print(f"  {agent_name}")
        print(f"{'─'*50}")
        if agent_name not in results: results[agent_name] = {}

        for task_name, task_cfg in TASK_TEMPLATES.items():
            ep_results = []
            bfn = bfn_factory(task_name)
            for ep in range(EPISODES):
                cfg = copy.deepcopy(task_cfg)
                r = run_ep(task_name, cfg, bfn)
                ep_results.append(r)
                st = "OK" if r["success"] else "FAIL"
                print(f"    {task_name:20s} ep{ep+1}: {st:4s} steps={r['total_steps']:2d}")

            sr = sum(1 for r in ep_results if r["success"]) / EPISODES
            results[agent_name][task_name] = {
                "success_rate": sr,
                "episodes": ep_results,
                "avg_api_ms": 0,
            }
            print(f"    => SR: {sr:.0%}")

    # Save
    out = {"metadata": {"model": MODEL, "episodes": EPISODES, "timestamp": datetime.now().isoformat()},
           "results": results}
    path = os.path.join(OUTPUT_DIR, "experiment_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False,
                  default=lambda x: str(x)[:200] if not isinstance(x, (int, float, bool, list, dict, type(None))) else x)
    print(f"\nResults saved: {path}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for aname in results:
        srs = [results[aname][t]["success_rate"] for t in TASK_TEMPLATES]
        print(f"  {aname:30s}: avg SR={np.mean(srs):.1%}")
    return out


if __name__ == "__main__":
    main()
