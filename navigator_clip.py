import habitat_sim
import numpy as np
import glob
import sys
import os
import cv2
sys.path.insert(0, "/home/dhara/ground_navigator")
from perception.occupancy_map import OccupancyMap
from perception.free_space import FreeSpaceMap
from perception.clip_grounding import CLIPGrounding
from perception.sensor_config import make_sensors, make_agent_config

SCENE_IDX   = int(sys.argv[1])   if len(sys.argv) > 1 else 7
INSTRUCTION = sys.argv[2]        if len(sys.argv) > 2 else "a hallway"
THRESHOLD   = float(sys.argv[3]) if len(sys.argv) > 3 else 0.235

def make_sim(scene_path):
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = scene_path
    sensors = make_sensors()
    return habitat_sim.Simulator(habitat_sim.Configuration(cfg, [make_agent_config(sensors)]))

def peek_score(sim, agent, clip_g, instruction, action, undo):
    agent.act(action)
    obs = sim.get_sensor_observations()
    _, score = clip_g.is_goal_reached(obs["color_sensor"], instruction)
    agent.act(undo)
    return score

def draw_minimap(path_history, size=150):
    canvas = np.ones((size, size, 3), dtype=np.uint8) * 40
    if len(path_history) < 2:
        return canvas
    positions = np.array(path_history)
    min_x, min_z = positions[:, 0].min(), positions[:, 1].min()
    max_x, max_z = positions[:, 0].max(), positions[:, 1].max()
    range_x = max(max_x - min_x, 1.0)
    range_z = max(max_z - min_z, 1.0)

    def to_canvas(x, z):
        px = int((x - min_x) / range_x * (size - 20)) + 10
        pz = int((z - min_z) / range_z * (size - 20)) + 10
        return px, pz

    for i in range(1, len(path_history)):
        p1 = to_canvas(*path_history[i-1])
        p2 = to_canvas(*path_history[i])
        cv2.line(canvas, p1, p2, (0, 200, 255), 1)

    start = to_canvas(*path_history[0])
    cv2.circle(canvas, start, 4, (0, 255, 0), -1)
    curr = to_canvas(*path_history[-1])
    cv2.circle(canvas, curr, 5, (0, 0, 255), -1)
    cv2.circle(canvas, curr, 5, (255, 255, 255), 1)
    cv2.rectangle(canvas, (0, 0), (size-1, size-1), (100, 100, 100), 1)
    cv2.putText(canvas, "S", (start[0]-4, start[1]+4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,0), 1)
    cv2.putText(canvas, "path", (3, size-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150,150,150), 1)
    return canvas

def draw_hud(frame, step, action, score, best_score, instruction, reached, path_history):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h-45), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    bar_w = int(min(score / 0.30, 1.0) * w)
    bar_color = (0, 255, 0) if reached else (0, 200, 255)
    cv2.rectangle(frame, (0, 49), (bar_w, 55), bar_color, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"Goal: '{instruction}'", (10, 18), font, 0.55, (255,255,255), 1)
    cv2.putText(frame, f"Step: {step:03d}   Action: {action}", (10, 38), font, 0.5, (200,200,200), 1)
    cv2.putText(frame, f"CLIP score: {score:.4f}   Best: {best_score:.4f}", (10, h-22), font, 0.48, (200,200,200), 1)

    action_color = (0, 255, 100) if action == "move_forward" else (0, 180, 255)
    cv2.putText(frame, f">> {action.upper()}", (w-210, h-22), font, 0.48, action_color, 1)

    if reached:
        cv2.rectangle(frame, (w//2-140, h//2-30), (w//2+140, h//2+30), (0,0,0), -1)
        cv2.putText(frame, "GOAL REACHED!", (w//2-120, h//2+10), font, 1.0, (0,255,0), 2)

    minimap = draw_minimap(path_history)
    mh, mw = minimap.shape[:2]
    frame[h-45-mh-5:h-45-5, w-mw-5:w-5] = minimap
    return frame

def run(instruction, scene_idx, steps=120, goal_threshold=0.235):
    scenes = glob.glob(
        "/home/dhara/habitat-lab/data/scene_datasets/hm3d/**/*.basis.glb",
        recursive=True
    )
    scene = scenes[scene_idx]
    scene_name = scene.split("/")[-2]
    print(f"Scene:       {scene_name}")

    out_dir = "/home/dhara/ground_navigator/videos"
    os.makedirs(out_dir, exist_ok=True)
    safe_inst = instruction.replace(" ", "_")
    raw_path   = f"{out_dir}/raw_{scene_name}_{safe_inst}.mp4"
    final_path = f"{out_dir}/{scene_name}_{safe_inst}.mp4"

    sim = make_sim(scene)
    occ = OccupancyMap()
    free = FreeSpaceMap(occ)
    clip_g = CLIPGrounding()

    print(f"Instruction: '{instruction}'")
    print(f"Steps:       {steps}")
    print(f"Threshold:   {goal_threshold}")
    print("-" * 65)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_path, fourcc, 10, (640, 480))

    best_score = 0.0
    best_step = 0
    reached = False
    path_history = []

    # policy state
    committed_action = "move_forward"
    commit_remaining = 0
    turn_count = 0          # how many consecutive turns
    COMMIT_TURNS = 8        # commit to a turn for N steps
    FORCE_FORWARD = 6       # after committing a turn, force forward for N steps
    force_forward_remaining = 0

    for step in range(steps):
        obs = sim.get_sensor_observations()
        occ.update(obs["depth_sensor"])
        dirs = free.get_navigable_directions()
        agent = sim.get_agent(0)
        pos = agent.get_state().position
        path_history.append((pos[0], pos[2]))

        reached_now, score = clip_g.is_goal_reached(
            obs["color_sensor"], instruction, threshold=goal_threshold
        )

        if score > best_score:
            best_score = score
            best_step = step + 1

        if reached_now and not reached:
            reached = True
            print(f"Step {step+1:02d} | score={score:.4f} | ✓ Goal reached! Continuing...")

        # --- policy ---
        if force_forward_remaining > 0 and dirs["center"]:
            # forced forward after a committed turn
            action = "move_forward"
            force_forward_remaining -= 1

        elif commit_remaining > 0:
            # committed to a turn direction
            action = committed_action
            commit_remaining -= 1
            if commit_remaining == 0:
                force_forward_remaining = FORCE_FORWARD

        elif dirs["center"]:
            # default: go forward
            action = "move_forward"
            turn_count = 0

        else:
            # blocked — pick best turn and commit
            score_left  = peek_score(sim, agent, clip_g, instruction, "turn_left",  "turn_right")
            score_right = peek_score(sim, agent, clip_g, instruction, "turn_right", "turn_left")

            if score_left >= score_right:
                committed_action = "turn_left"
            else:
                committed_action = "turn_right"

            commit_remaining = COMMIT_TURNS
            action = committed_action
            commit_remaining -= 1

        print(f"Step {step+1:02d} | {action:12s} | score={score:.4f} | best={best_score:.4f} | pos=({pos[0]:.2f},{pos[2]:.2f})")

        rgb_frame = obs["color_sensor"][:, :, :3].astype(np.uint8)
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        bgr_frame = draw_hud(bgr_frame, step+1, action, score, best_score, instruction, reached, path_history)
        writer.write(bgr_frame)

        agent.act(action)

    writer.release()
    sim.close()

    os.system(f"ffmpeg -i {raw_path} -vcodec libx264 -crf 23 -pix_fmt yuv420p {final_path} -y 2>/dev/null")
    os.remove(raw_path)
    print(f"\nVideo saved: {final_path}")

if __name__ == "__main__":
    run(INSTRUCTION, SCENE_IDX, goal_threshold=THRESHOLD)
