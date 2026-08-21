DEBUG = True

# 3 Hz
SEND_INTERVAL = 3

# threshold | hough | color
DETECTION_METHOD = "color"

# -------------------------------------------------------------------------
# Camera
# -------------------------------------------------------------------------
CAMERA_DEVICE = 0
CALIBRATION_FILE = "camera_calibration.npz"

# -------------------------------------------------------------------------
# Network
# -------------------------------------------------------------------------
UR3_SERVER_IP = "192.168.100.13"
UR3_SERVER_PORT = 4000

# -------------------------------------------------------------------------
# Hough circle parameters
# -------------------------------------------------------------------------
HOUGH_PARAMS = dict(
    dp=1.2,
    minDist=60,
    param1=100,
    param2=40,

    # These are INITIAL image-space limits.
    # The physical 43-47 mm filter is applied later.
    minRadius=10,
    maxRadius=300,
)

# -------------------------------------------------------------------------
# Color threshold parameters
# -------------------------------------------------------------------------
COLOR_PARAMS = dict(
    # brightness_thresh=50,   # 0-255, pixels brighter than this are candidate cup pixels
    brightness_thresh=180,   # 0-255, pixels brighter than this are candidate cup pixels
    min_area=700,             # pixel^2, reject blobs smaller than this (noise)
    max_area=2000,           # pixel^2, reject blobs larger than this (not a cup)
    min_circularity=0.66,     # 1.0 = perfect circle; rejects elongated glare streaks etc.
)

# COLOR_PARAMS = dict(
#     # brightness_thresh=50,   # 0-255, pixels brighter than this are candidate cup pixels
#     brightness_thresh=200,   # 0-255, pixels brighter than this are candidate cup pixels
#     min_area=700,             # pixel^2, reject blobs smaller than this (noise)
#     max_area=2000,           # pixel^2, reject blobs larger than this (not a cup)
#     min_circularity=0.66,     # 1.0 = perfect circle; rejects elongated glare streaks etc.
# )

CUP_COLOR_RANGES = {
    "blue": [
        ((85, 180, 150), (110, 255, 255)),
    ],
    "red": [
        ((0, 140, 140), (12, 255, 255)),
        ((168, 140, 140), (179, 255, 255)),
    ],
}


# -------------------------------------------------------------------------
# Workspace
# -------------------------------------------------------------------------
# Physical workspace: 280 mm × 697 mm
WORKSPACE_WIDTH = 0.280   # 280 mm
WORKSPACE_HEIGHT = 0.697  # 697 mm
WORKSPACE_HALF_WIDTH = WORKSPACE_WIDTH / 2
WORKSPACE_HALF_HEIGHT = WORKSPACE_HEIGHT / 2

# ROI around the physical marker rectangle.
# ROI can extend outside the physical workspace
ROI_MARGIN = 0.0
ROI_HALF_WIDTH = WORKSPACE_HALF_WIDTH + ROI_MARGIN
ROI_HALF_HEIGHT = WORKSPACE_HALF_HEIGHT + ROI_MARGIN


# -------------------------------------------------------------------------
# ArUco
# -------------------------------------------------------------------------
ARUCO_MARKER_SIZE = 0.050
ARUCO_MARKER_WORLD_POINTS = {
    0: (-0.1150,  0.3235, 0.0),  # top-left
    1: ( 0.1150,  0.3235, 0.0),  # top-right
    2: ( 0.1150, -0.3235, 0.0),  # bottom-right
    3: (-0.1150, -0.3235, 0.0),  # bottom-left
}


# -------------------------------------------------------------------------
# Cups
# -------------------------------------------------------------------------
# Distance from ArUco plane to top of cups
# CUP_HEIGHT = 0.025
CUP_HEIGHT = 0.39 - 0.004

# Allowed tolerance: 45 mm +/- 2 mm DIAMETER.
# Therefore the radius tolerance is +/- 1 mm.
CUP_DIAMETER = 0.045
CUP_DIAMETER_TOLERANCE = 0.02
CUP_RADIUS = CUP_DIAMETER / 2.0
CUP_RADIUS_TOLERANCE = CUP_DIAMETER_TOLERANCE / 2.0

MIN_CUP_RADIUS = CUP_RADIUS - CUP_RADIUS_TOLERANCE
MAX_CUP_RADIUS = CUP_RADIUS + CUP_RADIUS_TOLERANCE

# Persistent cup tracking for mostly stationary cups.
CUP_MATCH_DISTANCE = 0.04
CUP_CONFIRM_FRAMES = 3
CUP_MAX_MISSED_FRAMES = 30
CUP_POSITION_ALPHA = 0.20

# How far (in meters) a cup's raw detected position may move between
# consecutive frames and still count as "not moving".
STABILITY_MOVEMENT_THRESHOLD = 0.005   # 5 mm -- tune against your detection noise floor

# How many consecutive "not moving" frames before a cup counts as settled.
STABILITY_REQUIRED_FRAMES = 15
