import habitat_sim
import numpy as np

def make_sensors(resolution=[480, 640], hfov=90):
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "color_sensor"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = resolution
    rgb.hfov = hfov
    rgb.position = [0.0, 0.88, 0.0]  # lower camera height

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth_sensor"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.resolution = resolution
    depth.hfov = hfov
    depth.position = [0.0, 0.88, 0.0]

    return [rgb, depth]

def make_agent_config(sensors):
    agent_cfg = habitat_sim.AgentConfiguration()
    agent_cfg.sensor_specifications = sensors
    agent_cfg.height = 0.88
    agent_cfg.radius = 0.18
    return agent_cfg
