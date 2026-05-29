# Navigation Clip 

**Map-free indoor navigation using CLIP vision-language grounding and RGB-D perception.**

NaviClip is a robot navigation agent that finds rooms from natural language instructions — no pre-built maps, no hardcoded labels. Tell it *"go to the kitchen"* and it navigates there using real-time vision-language matching.

---

## Demo

| Goal | Scene | Result |
|---|---|---|
| "a bedroom" | HM3D scene 9 | ✅ Reached in 2 steps |
| "a kitchen" | HM3D scene 9 | ✅ Reached in 12 steps |
| "a living room" | HM3D scene 5 | ✅ Reached in 95 steps |

> Demo video shows agent navigating an indoor scene with live CLIP scores, action HUD, and path minimap.

---

## How It Works

```
RGB-D Camera
    │
    ├── Depth → Occupancy Map → Free Space Map → Navigable Directions
    │
    └── RGB → CLIP ViT-B/32 → Score vs instruction ("does this look like a kitchen?")
                                        │
                              Score-guided policy
                              (peek left/right, commit, move)
                                        │
                                   Action output
                              (move_forward / turn_left / turn_right)
```

1. **Depth processing** — builds a 2D occupancy grid from depth frames, detects obstacles, identifies navigable directions (left, center, right)
2. **CLIP grounding** — scores every RGB frame against the language instruction using cosine similarity
3. **Score-guided policy** — agent peeks left and right, commits to the direction with the highest CLIP score, with forward momentum to avoid oscillation
4. **Goal detection** — declares success when CLIP score crosses the threshold

---

## Stack

| Component | Tool |
|---|---|
| Simulator | Habitat-sim 0.3.3 |
| Dataset | HM3D minival (10 indoor scenes, Apache 2.0) |
| Vision-Language | CLIP ViT-B/32 (OpenAI, MIT license) |
| Depth perception | Habitat RGB-D sensor |
| Framework | PyTorch |
| Video output | OpenCV + ffmpeg |
| Robot middleware (planned) | ROS2 Humble + nav2 + slam_toolbox |

Runs fully locally on a consumer GPU (tested on RTX 4050, 6GB VRAM). No cloud API required.

---

## Project Structure

```
ground_navigator/
├── perception/
│   ├── occupancy_map.py      # Depth → 2D obstacle grid
│   ├── free_space.py         # Navigable direction detection
│   ├── clip_grounding.py     # CLIP frame scoring
│   └── sensor_config.py      # Camera height, FOV config
├── navigator_clip.py         # Main navigation loop + video output
└── videos/                   # Output demo videos
```

---

## Setup

### 1. Create environment

```bash
conda create -n ground_nav python=3.9 cmake=3.14.0 -y
conda activate ground_nav
```

### 2. Install habitat-sim

```bash
conda install habitat-sim withbullet -c conda-forge -c aihabitat -y
```

### 3. Install habitat-lab

```bash
git clone --branch stable https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab
pip install -e habitat-lab
pip install -e habitat-baselines
cd ..
```

### 4. Install CLIP and OpenCV

```bash
pip install git+https://github.com/openai/CLIP.git
pip install opencv-python
```

### 5. Download HM3D dataset

Request access at [Matterport developer portal](https://my.matterport.com/settings/account/devtools), then:

```bash
cd habitat-lab
python -m habitat_sim.utils.datasets_download \
    --username <your-token-id> \
    --password <your-token-secret> \
    --uids hm3d_minival_v0.2 \
    --data-path data/
```

---

## Usage

```bash
cd habitat-lab
python /path/to/ground_navigator/navigator_clip.py <scene_idx> "<instruction>" <threshold>
```

**Examples:**

```bash
# Find a bedroom in scene 9
python navigator_clip.py 9 "a bedroom" 0.235

# Find a kitchen in scene 7
python navigator_clip.py 7 "a kitchen" 0.235

# Find a living room in scene 5
python navigator_clip.py 5 "a living room" 0.235
```

**Available scenes (minival):**

| Index | Scene ID |
|---|---|
| 0 | 00803-k1cupFYWXJ6 |
| 1 | 00808-y9hTuugGdiq |
| 2 | 00809-Qpor2mEya8F |
| 3 | 00802-wcojb4TFT35 |
| 4 | 00800-TEEsavR23oF |
| 5 | 00804-BHXhpBwSMLh |
| 6 | 00805-SUHsP6z2gcJ |
| 7 | 00806-tQ5s4ShP627 |
| 8 | 00801-HaxA7YrQdEC |
| 9 | 00807-rsggHU7g7dh |

Output video is saved to `ground_navigator/videos/` as H.264 MP4.

---

## ROS2 Integration

NaviClip is designed to bridge into a full ROS2 navigation stack. The planned architecture connects CLIP-based goal detection to `nav2` for real robot deployment.

```
Habitat-sim
    ↓ RGB-D frames
ROS2 node (bridge)
    ↓ /camera/depth, /camera/rgb
slam_toolbox → /map topic
    ↓
nav2 → waypoint goals from CLIP
    ↓
/cmd_vel → back to Habitat agent
```

**Key ROS2 packages:**

| Package | Role |
|---|---|
| `slam_toolbox` | Real-time SLAM, replaces simple occupancy map |
| `nav2` | A\* path planning + DWA local planner |
| `tf2` | Coordinate frame transforms (map → odom → base\_link → camera) |
| `sensor_msgs` | RGB-D topic publishing |
| `geometry_msgs` | Goal pose from CLIP to nav2 |

**Why this matters:**
The current reactive policy works in simulation but a real robot needs proper odometry, coordinate transforms, and collision-aware global planning. ROS2 + nav2 provides all of this, while NaviClip's CLIP layer handles the semantic "what room am I looking for" reasoning that nav2 alone cannot do.

**Hardware target:** Intel RealSense D435 (RGB-D) + any ROS2-compatible mobile base.

> ROS2 branch coming soon. Contributions welcome.

---

## Key Design Choices

**Why map-free?**
Real-world service robots enter environments they've never seen — homes, hospital rooms, offices. Pre-mapping every space isn't practical. NaviClip navigates from language alone, the way humans navigate unfamiliar spaces.

**Why CLIP over a larger VLM?**
CLIP ViT-B/32 fits in ~600MB VRAM, runs in real time, and is accurate enough for room-level semantic matching. A quantized LLaVA-1.6 swap is planned for richer scene descriptions in demo mode.

**Why depth-based obstacle avoidance?**
Depth sensing is lightweight, reliable, and hardware-agnostic — the same approach works on a Realsense D435, Kinect, or simulated sensor. No LiDAR dependency.

---

## Limitations

- CLIP scores for similar room types (bedroom vs. living room) can be close — threshold tuning matters per scene
- Reactive policy can oscillate in open spaces with no strong gradient — committed-direction policy mitigates this
- HM3D minival is 10 scenes; full dataset (~1000 scenes) would yield more robust evaluation

---

## Roadmap

- [ ] ROS2 integration — publish CLIP goal as nav2 waypoint
- [ ] Quantized LLaVA-1.6 swap for richer language understanding
- [ ] Multi-label scoring HUD (show all room scores simultaneously)
- [ ] Full HM3D train split evaluation

---

## Author

**Dhara** — M.S. Mechanical Engineering (Robotics), UC San Diego  
MURO Lab · MPPI · Multi-robot coordination · VLM + Robotics

---

## License

MIT License — code only. HM3D dataset is subject to [Matterport Terms of Use](https://matterport.com/legal/matterport-end-user-license-agreement) (non-commercial research only).
