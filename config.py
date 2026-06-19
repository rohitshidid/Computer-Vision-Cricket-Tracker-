"""Configuration for the cricket ball tracker.

All tunables live here so you can adjust behaviour without touching logic.
"""
import numpy as np

# ---- Ball colour presets (OpenCV HSV: H 0-179, S/V 0-255) ----
# Each preset is a list of (lower, upper) ranges. Red wraps the hue circle,
# so it needs two ranges joined together.
BALL_COLORS = {
    "red": [
        (np.array([0, 120, 70]),   np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([179, 255, 255])),
    ],
    "orange": [
        (np.array([5, 110, 110]),  np.array([22, 255, 255])),
    ],
    "white": [
        (np.array([0, 0, 200]),    np.array([179, 45, 255])),
    ],
    "pink": [
        (np.array([140, 80, 80]),  np.array([170, 255, 255])),
    ],
}

# ---- Detector tuning ----
MIN_BALL_AREA = 20       # px^2, ignore specks
MAX_BALL_AREA = 0.40     # <=1.0 => fraction of frame area; >1 => absolute px^2
MIN_RADIUS = 8           # px, ignore detections smaller than this (pyimagesearch: >10)
TRAIL_BUFFER = 64        # how many recent points the tapering path trail keeps

# ---- Delivery segmentation ----
MIN_TRACK_POINTS = 6     # need this many points to count as a delivery
MAX_GAP_FRAMES = 8       # ball missing this many frames => delivery finished

# ---- Pitch geometry (metres) ----
# The homography origin is the BATSMAN-end popping crease, near side.
# +X runs down the pitch toward the bowler, +Y runs across the pitch.
PITCH_LENGTH = 17.68         # popping crease to popping crease (58 ft)
PITCH_WIDTH = 3.05           # pitch width (10 ft)
STUMPS_BEHIND_CREASE = 1.22  # stumps sit 4 ft behind the popping crease

# Real-world coords (metres) of the 4 calibration clicks, in click order:
#   1 batsman crease NEAR, 2 bowler crease NEAR, 3 bowler crease FAR, 4 batsman crease FAR
CALIB_WORLD_POINTS = np.array([
    [0.0,          0.0],
    [PITCH_LENGTH, 0.0],
    [PITCH_LENGTH, PITCH_WIDTH],
    [0.0,          PITCH_WIDTH],
], dtype=np.float32)

# ---- Length zones ----
# Classified by the bounce point's distance from the BATSMAN'S stumps (metres).
# (label, max_distance) checked top-down; first match wins, last is the catch-all.
LENGTH_ZONES = [
    ("Yorker",         1.5),
    ("Full",           3.0),
    ("Good length",    6.0),
    ("Back of length", 8.0),
    ("Short",          99.0),
]
