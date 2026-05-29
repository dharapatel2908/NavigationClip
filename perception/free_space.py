import numpy as np

class FreeSpaceMap:
    def __init__(self, occupancy_map):
        """
        Takes an OccupancyMap instance and derives navigable free space.
        """
        self.occ = occupancy_map

    def get_free_grid(self):
        """
        Returns binary grid: 1 = free, 0 = obstacle or unknown.
        """
        return (self.occ.grid == 0).astype(np.uint8)

    def get_navigable_directions(self, lookahead_cells=10):
        """
        Checks left, center, right corridors ahead of agent.
        Returns dict of which directions are clear.
        """
        cx, cy = self.occ.center, self.occ.center
        w = 6  # corridor width in cells

        def corridor_clear(x_offset):
            roi = self.occ.grid[cy - lookahead_cells:cy,
                                cx + x_offset - w//2:cx + x_offset + w//2]
            return roi.sum() == 0

        return {
            "left":   corridor_clear(-15),
            "center": corridor_clear(0),
            "right":  corridor_clear(15),
        }

    def print_free_map(self):
        """ASCII view: . = free, X = obstacle, A = agent."""
        zoom = 20
        cx, cy = self.occ.center, self.occ.center
        region = self.occ.grid[cy-zoom:cy+zoom, cx-zoom:cx+zoom].copy()
        lines = []
        for i, row in enumerate(region):
            line = ""
            for j, c in enumerate(row):
                if i == zoom and j == zoom:
                    line += "A"  # agent position
                else:
                    line += "X" if c else "."
            lines.append(line)
        print("\n".join(lines))
