"""Get real SWAN API plan responses for all 5 tasks."""
import json, time, requests

API_KEY = os.environ.get("SILICONFLOW_API_KEY", "")
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V3.2"
OUT = "real_api_results.json"

SYSTEM = """You are a robot planner. Generate a complete action plan for the task as JSON.
Actions: move_to(target, [x,y,z]), grasp(target), release(target, [x,y,z])
For positions ALWAYS use concrete [x,y,z] coordinates, never words.
Output ONLY: {"plan": [{"type":"...","target":"...","params":{"position":[...]}}, ...]}"""

TASKS = [
    ("pick_place", "State: red_cube at [0.2,0.3,0.05], blue_cube at [-0.1,0.2,0.05], green_ball at [0.0,-0.2,0.04]. Gripper at [0,0.4,0.25] OPEN. Goal: Pick up red_cube and place at [0.1,-0.3,0.05]."),
    ("stacking", "State: red_cube at [0.15,0.25,0.05], blue_cube at [-0.05,0.15,0.05], yellow_cube at [0.1,-0.15,0.05]. Gripper OPEN at [0,0.4,0.25]. Goal: Stack red_cube exactly on top of blue_cube."),
    ("color_sorting", "State: red_cube at [0,0.3,0.05], blue_ball at [0,0.1,0.04], red_ball at [0,-0.1,0.04], blue_cube at [0,-0.3,0.05]. Gripper OPEN at [0,0.4,0.25]. Goal: Sort - move red objects to [-0.35,0,0.05], blue objects to [0.35,0,0.05]."),
    ("table_sweeping", "State: cube_A(yellow) at [-0.35,0.3,0.05], ball_A(green) at [0.38,-0.28,0.03], cube_B(red) at [-0.28,-0.32,0.05], ball_B(blue) at [0.32,0.35,0.03], cube_C(purple) at [-0.15,-0.25,0.04]. Gripper OPEN at [0,0.4,0.25]. Goal: Push all objects into center container at [0,0,0]."),
    ("novel_objects", "State: triangular_prism(gold, novel shape) at [0.05,0.2,0.06], cube_A(gray) at [-0.2,-0.1,0.05]. Gripper OPEN at [0,0.4,0.25]. Goal: Pick the novel triangular_prism and place at [-0.2,-0.3,0.06]."),
]

results = {}
headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

for tname, prompt in TASKS:
    print(f"Running {tname}...", end=" ", flush=True)
    t0 = time.time()
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 500,
        "temperature": 0.1
    }
    try:
        r = requests.post(API_URL, headers=headers, json=body, timeout=60)
        if r.status_code == 200:
            raw = r.json()["choices"][0]["message"]["content"]
            # Parse JSON plan
            s = raw
            if "```" in s:
                s = s.split("```")[1]
                if s.startswith("json"):
                    s = s[4:]
                s = s.split("```")[0]
            a = s.index("{")
            b = s.rindex("}") + 1
            plan_data = json.loads(s[a:b])
            plan = plan_data.get("plan", [])
            t1 = time.time()
            print(f"OK ({t1-t0:.1f}s, {len(plan)} steps)")
            results[tname] = {
                "raw_response": raw,
                "plan": plan,
                "plan_length": len(plan),
                "api_time_s": round(t1 - t0, 2),
                "success": True
            }
            for i, act in enumerate(plan):
                pos = act.get("params", {}).get("position", "?")
                print(f"  {i+1}. {act['type']}({act.get('target','')}) -> {pos}")
        else:
            print(f"FAIL HTTP {r.status_code}: {r.text[:150]}")
            results[tname] = {"success": False, "error": f"HTTP {r.status_code}"}
    except Exception as e:
        print(f"ERROR: {e}")
        results[tname] = {"success": False, "error": str(e)}

with open(OUT, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved to {OUT}")
print(f"Success: {sum(1 for v in results.values() if v.get('success'))}/{len(results)}")
