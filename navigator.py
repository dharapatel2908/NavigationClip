import habitat_sim
import numpy as np
import glob
import sys
sys.path.insert(0, "/home/dhara/ground_navigator")
from perception.occupancy_map import OccupancyMap
from perception.free_space import FreeSpaceMap

def make_sim(scene_path):
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = scene_path

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "color_sensor"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [480, 640]

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth_sensor"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.resolution = [480, 640]

    agent_cfg = habitat_sim.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb, depth]

    return habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent_cfg]))

def pick_action(directions):
    """Simple reactive policy based on free space."""
    if directions["center"]:
        return "move_forward"
    elif directions["left"]:
        return "turn_left"
    elif directions["right"]:
        return "turn_right"
    else:
        return "turn_right"  # stuck, rotate out

def run(steps=20):
    scenes = glob.glob(
        "/home/dhara/habitat-lab/data/scene_datasets/hm3d/**/*.basis.glb",
        recursive=True
    )
    sim = make_sim(scenes[0])
    occ = OccupancyMap()
    free = FreeSpaceMap(occ)

    print(f"Running Ground Navigator for {steps} steps...\n")

    for step in range(steps):
        obs = sim.get_sensor_observations()
        occ.update(obs["depth_sensor"])
        dirs = free.get_navigable_directions()
        action = pick_action(dirs)

        # execute action
        agent = sim.get_agent(0)
        agent.act(action)

        pos = agent.get_state().position
        print(f"Step {step+1:02d} | action: {action:12s} | dirs: L={int(dirs['left'])} C={int(dirs['center'])} R={int(dirs['right'])} | pos: ({pos[0]:.2f}, {pos[2]:.2f})")

    print("\nDone.")
    sim.close()

if __name__ == "__main__":
    run(steps=20)
