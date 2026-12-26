
import os

# Base directory for the project (where main.py is located)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# DRIVER MONITOR CONFIGURATION
# ─────────────────────────────────────────────
SHAPE_PREDICTOR_PATH = os.path.join(BASE_DIR, "models", "shape_predictor_68_face_landmarks.dat")
DRIVER_CAM_ID        = 0  # Default webcam index for driver camera

# ─────────────────────────────────────────────
# ROAD MONITOR CONFIGURATION
# ─────────────────────────────────────────────
YOLO_MODEL_PATH      = os.path.join(BASE_DIR, "models", "yolov8n.pt")
POTHOLE_MODEL_PATH   = os.path.join(BASE_DIR, "models", "pothole_yolov8.pt") # Will be downloaded
SIGNAL_MODEL_PATH    = os.path.join(BASE_DIR, "models", "traffic_signs_yolov8.pt") # Will be downloaded
ROAD_CAM_ID          = os.path.join(BASE_DIR, "drivevideo.mp4")  # Default webcam index for road camera (use 0 for live feed)
# Example for video file: ROAD_CAM_ID = os.path.join(BASE_DIR, "videos", "highway_traffic.mp4")
# ─────────────────────────────────────────────
# GENERAL CONFIGURATION
# ─────────────────────────────────────────────
FRAME_WIDTH          = 640
FRAME_HEIGHT         = 480
FPS_TARGET           = 30
DASHBOARD_SCALE      = 0.8

# ─────────────────────────────────────────────
# ROAD MONITOR EXTRA CONFIG (REQUIRED)
# ─────────────────────────────────────────────

CONF_DEFAULT       = 0.55   # YOLO detection confidence
CONF_POTHOLE       = 0.4
CONF_SIGNAL        = 0.4

CLOSE_ZONE_RATIO   = 0.75   # bottom area = danger zone
LARGE_BOX_RATIO    = 0.2   # big object threshold

LANE_DEPARTURE_PIX = 50    # allowed lane deviation