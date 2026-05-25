"""Render paper screenshots for a single task. Called as subprocess to isolate MuJoCo GL context."""
import mujoco, numpy as np, imageio, os, sys
sys.path.insert(0, r"D:\projects\SWAN(CoRL)")
from mujoco_simulation import SimRunner, SCREENSHOT_DIR

task = sys.argv[1]
print(f"Rendering {task}...")
sim = SimRunner(task, use_api=True)
r = sim.run_episode()

if r["plan_length"] == 0:
    print(f"  SKIP: no plan")
    sim.close()
    sys.exit(1)

fresh_r = mujoco.Renderer(sim.model, 640, 960)
mujoco.mj_forward(sim.model, sim.data)

angles = [
    ("overview", (0, 0, 0.03), 1.2, -34, 45),
    ("topdown", (0, 0, 0.03), 0.9, -90, 0),
    ("side", (0, -0.2, 0.03), 1.0, -5, 90),
]

for angle_name, lookat, dist, elev, azim in angles:
    cam = mujoco.MjvCamera()
    cam.lookat = lookat
    cam.distance = dist
    cam.elevation = elev
    cam.azimuth = azim
    fresh_r.update_scene(sim.data, camera=cam)
    pixels = fresh_r.render()
    path = os.path.join(SCREENSHOT_DIR, f"paper_{task}_{angle_name}.png")
    imageio.imwrite(path, pixels)
    print(f"  {angle_name}: mean={pixels.mean():.1f} -> {path}")

sim.close()
print(f"  Done: {task} success={r['success']}")
