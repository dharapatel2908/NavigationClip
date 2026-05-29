import numpy as np

class OccupancyMap:
    def __init__(self, map_size=200, resolution=0.05, max_depth=5.0, obstacle_threshold=0.3):
        """
        map_size: grid cells (200 x 200)
        resolution: meters per cell (0.05 = 5cm per cell)
        max_depth: ignore depth beyond this (meters)
        obstacle_threshold: depth jump to count as obstacle (meters)
        """
        self.map_size = map_size
        self.resolution = resolution
        self.max_depth = max_depth
        self.obstacle_threshold = obstacle_threshold
        self.grid = np.zeros((map_size, map_size), dtype=np.uint8)  # 0=free, 1=obstacle
        self.center = map_size // 2  # agent always at center

    def update(self, depth_frame, hfov_deg=90.0):
        """
        depth_frame: (H, W) numpy array in meters from habitat
        hfov_deg: horizontal field of view of depth camera
        """
        self.grid = np.zeros((self.map_size, self.map_size), dtype=np.uint8)

        H, W = depth_frame.shape
        hfov = np.deg2rad(hfov_deg)

        for col in range(W):
            depth = depth_frame[H // 2, col]  # sample middle row
            if depth <= 0 or depth > self.max_depth:
                continue

            # angle of this column relative to center
            angle = (col - W / 2) / W * hfov

            # convert polar to grid coordinates
            x = int(self.center + (depth * np.sin(angle)) / self.resolution)
            y = int(self.center - (depth * np.cos(angle)) / self.resolution)

            if 0 <= x < self.map_size and 0 <= y < self.map_size:
                if depth < self.max_depth - self.obstacle_threshold:
                    self.grid[y, x] = 1  # obstacle

        return self.grid

    def is_obstacle_ahead(self, lookahead_cells=5, width_cells=10):
        """
        Check if there's an obstacle directly ahead of the agent.
        Returns True if blocked.
        """
        cx = self.center
        cy = self.center
        roi = self.grid[cy - lookahead_cells:cy, cx - width_cells//2:cx + width_cells//2]
        return roi.sum() > 0

    def print_map(self):
        """ASCII debug view of the occupancy grid (zoomed to center)."""
        zoom = 20
        cx, cy = self.center, self.center
        region = self.grid[cy-zoom:cy+zoom, cx-zoom:cx+zoom]
        for row in region:
            print("".join(["X" if c else "." for c in row]))
