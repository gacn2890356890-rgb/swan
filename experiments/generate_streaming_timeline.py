"""
Generate streaming timeline visualization — captures step-by-step screenshots
during task execution and stitches them into a long horizontal strip.
Shows the complete streaming process: initial → each action → final state.
"""
import json, os, sys, time, io
import numpy as np
import mujoco
import imageio
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"D:\projects\SWAN(CoRL)")
from mujoco_simulation import SimRunner, TASK_CONFIGS, SCREENSHOT_DIR, build_scene_xml

OUT_DIR = r"D:\projects\SWAN(CoRL)\corl_2026_template_submission\figures"
os.makedirs(OUT_DIR, exist_ok=True)

TASKS_TO_RENDER = [
    "pick_place", "stacking", "color_sorting", "table_sweeping", "novel_objects",
    "precision_placement", "tower_building", "object_retrieval", "obstacle_navigation",
    "container_filling", "sequential_pick_place", "mixed_shape_sorting",
]


def capture_frame(model, data, renderer):
    """Render current scene to numpy array."""
    cam = mujoco.MjvCamera()
    cam.lookat = (0.0, 0.0, 0.03)
    cam.distance = 1.20
    cam.elevation = -34
    cam.azimuth = 45
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def run_and_capture_all_frames(task_name):
    """Run a task episode, capturing frames at every key stage.
    Returns list of (label, frame_array) tuples."""
    sim = SimRunner(task_name, use_api=False)  # Use heuristic for fast timeline capture
    r = sim.run_episode()

    frames = []

    if r["plan_length"] == 0:
        sim.close()
        return frames

    # Re-build scene fresh and capture each step cleanly
    sim2 = SimRunner(task_name, use_api=False)
    renderer = mujoco.Renderer(sim2.model, 640, 960)
    mujoco.mj_forward(sim2.model, sim2.data)

    # Frame 0: Initial state
    frames.append(("Initial\nState", capture_frame(sim2.model, sim2.data, renderer)))

    # Execute plan step by step, capturing after each action
    plan = r["plan"]
    for i, action in enumerate(plan):
        atype = action.get("type", "")
        target = action.get("target", "")
        pos = action.get("params", {}).get("position", [0, 0, 0.08])

        if atype == "move_to":
            approach = [pos[0], pos[1], max(pos[2] + 0.05, 0.08)]
            sim2.move_gripper_to(approach)
        elif atype == "grasp":
            sim2.grasp_obj(target)
        elif atype == "release":
            sim2.release_obj([pos[0], pos[1], max(pos[2], 0.01)])

        # Settle
        for _ in range(50):
            mujoco.mj_step(sim2.model, sim2.data)

        label = f"Step {i+1}\n{atype}({target[:12] if target else ''})"
        frames.append((label, capture_frame(sim2.model, sim2.data, renderer)))

    # Final settle
    for _ in range(100):
        mujoco.mj_step(sim2.model, sim2.data)

    frames.append(("Final\nState", capture_frame(sim2.model, sim2.data, renderer)))
    sim2.close()

    return frames


def stitch_timeline(frames, task_name, max_frames=12):
    """Stitch frames into a horizontal timeline strip with labels."""
    if not frames:
        return None

    # Limit frames
    frames = frames[:max_frames]

    # Resize each frame to 320x213 (1/3 of original 960x640)
    fw, fh = 320, 213
    label_h = 50
    gap = 4

    n = len(frames)
    total_w = n * fw + (n - 1) * gap
    total_h = fh + label_h

    canvas = Image.new('RGB', (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Try to load a font, fall back to default
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        title_font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    for i, (label, frame) in enumerate(frames):
        x = i * (fw + gap)

        # Convert numpy array to PIL Image
        img = Image.fromarray(frame)
        img = img.resize((fw, fh), Image.LANCZOS)

        # Paste frame
        canvas.paste(img, (x, label_h))

        # Draw label
        for j, line in enumerate(label.split('\n')):
            draw.text((x + fw // 2, 2 + j * 18), line, fill=(40, 40, 40),
                     font=font, anchor='mt')

        # Draw arrow between frames
        if i < n - 1:
            arrow_x = x + fw + 1
            arrow_y = label_h + fh // 2
            draw.polygon([
                (arrow_x, arrow_y - 6),
                (arrow_x + 6, arrow_y),
                (arrow_x, arrow_y + 6)
            ], fill=(100, 150, 200))

    # Save
    path = os.path.join(OUT_DIR, f"timeline_{task_name}.png")
    canvas.save(path, quality=95)
    print(f"  timeline_{task_name}.png: {n} frames, {total_w}x{total_h}")
    return path


def generate_all_timelines():
    """Generate streaming timeline strips for all tasks."""
    print("=" * 60)
    print("Generating Streaming Timeline Visualizations")
    print("=" * 60)

    results = {}

    for task in TASKS_TO_RENDER:
        print(f"\n[{task}]")
        try:
            print(f"  Running episode...", end=" ", flush=True)
            frames = run_and_capture_all_frames(task)
            if not frames:
                print("SKIP (no plan)")
                continue
            print(f"{len(frames)} frames captured")
            path = stitch_timeline(frames, task)
            if path:
                results[task] = {"path": path, "frames": len(frames)}
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Create a combined figure with all timelines
    print(f"\n\nGenerated {len(results)}/{len(TASKS_TO_RENDER)} timelines")
    for task, info in results.items():
        print(f"  {task}: {info['frames']} frames → {info['path']}")

    create_multi_timeline_summary(results)
    return results


def create_multi_timeline_summary(results):
    """Create a summary figure showing key tasks in a grid."""
    # Pick 8 representative tasks
    key_tasks = ["pick_place", "stacking", "color_sorting", "novel_objects",
                 "tower_building", "sequential_pick_place", "container_filling", "mixed_shape_sorting"]

    available = [t for t in key_tasks if t in results]
    if not available:
        return

    n = len(available)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    # Load and arrange images
    thumb_w, thumb_h = 380, 80  # thumbnail size for the strip
    images = []
    for task in available:
        try:
            img = Image.open(results[task]["path"])
            img = img.resize((thumb_w, thumb_h), Image.LANCZOS)
            images.append((task, img))
        except Exception:
            continue

    if not images:
        return

    # Create grid canvas
    margin = 20
    cell_w, cell_h = thumb_w + 60, thumb_h + 35
    canvas_w = cols * cell_w + margin
    canvas_h = rows * cell_h + margin + 30

    grid = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    try:
        title_font = ImageFont.truetype("arial.ttf", 24)
        label_font = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        title_font = ImageFont.load_default()
        label_font = ImageFont.load_default()

    draw.text((canvas_w // 2, 5), "SWAN Streaming Timeline Gallery",
             fill=(30, 30, 30), font=title_font, anchor='mt')

    for i, (task, img) in enumerate(images):
        row, col = i // cols, i % cols
        x = margin // 2 + col * cell_w
        y = 35 + row * cell_h

        # Task label
        draw.text((x + cell_w // 2, y + 2),
                 task.replace("_", " ").title(),
                 fill=(60, 60, 60), font=label_font, anchor='mt')
        # Paste timeline strip
        grid.paste(img, (x + 30, y + 20))

    path = os.path.join(OUT_DIR, "timeline_gallery.png")
    grid.save(path, quality=95)
    print(f"\nTimeline gallery: {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, help="Single task only")
    args = parser.parse_args()

    if args.task:
        print(f"Single task: {args.task}")
        frames = run_and_capture_all_frames(args.task)
        if frames:
            stitch_timeline(frames, args.task)
    else:
        generate_all_timelines()
