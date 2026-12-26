
"""
Road & Drive Assistance System
================================
B.Tech Final Year Project

Integrates:
  - Driver monitoring  (Camera 1, inward-facing)
  - Road monitoring    (Camera 2, outward-facing)
  - Fusion engine      (context-aware risk scoring)
  - Alert system       (voice + beep alerts)
  - Live dashboard     (side-by-side display)

Run:
  python main.py

Requirements:
  pip install opencv-python dlib mediapipe ultralytics
      pyttsx3 pygame scipy numpy

Also download:
  shape_predictor_68_face_landmarks.dat
  → https://github.com/davisking/dlib-models
"""

import cv2
import threading
import time
import numpy as np
import argparse
import os

from new_driver_monitor import DriverMonitor
from new_road_monitor    import RoadMonitor
from alert_system    import AlertSystem
from config import (
    DRIVER_CAM_ID, ROAD_CAM_ID, SHAPE_PREDICTOR_PATH, YOLO_MODEL_PATH,
    FRAME_WIDTH, FRAME_HEIGHT, FPS_TARGET, DASHBOARD_SCALE,
    POTHOLE_MODEL_PATH, SIGNAL_MODEL_PATH
)

# ─────────────────────────────────────────────
# SHARED STATE (thread-safe via locks)
# ─────────────────────────────────────────────

class SharedState:
    def __init__(self):
        self.lock           = threading.Lock()
        # Driver thread output
        self.driver_frame   = None
        self.driver_score   = 0
        self.driver_status  = "Initializing"
        self.driver_ear     = 0.0
        self.driver_perclos = 0.0
        # Road thread output
        self.road_frame     = None
        self.road_score     = 0
        self.road_status    = "Initializing"
        # Combined
        self.combined_score = 0
        # FPS tracking
        self.driver_fps     = 0.0
        self.road_fps       = 0.0
        # Control
        self.running        = True
        self.recalibrate    = False   # set True to trigger head-pose recalibration

state = SharedState()


# ─────────────────────────────────────────────
# THREAD 1 — DRIVER MONITORING
# ─────────────────────────────────────────────

def driver_thread(cam_id, shape_predictor_path):
    print(f"[Thread-Driver] Starting on camera {cam_id}")
    monitor = DriverMonitor(shape_predictor_path=shape_predictor_path)

    cap = cv2.VideoCapture(cam_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

    if not cap.isOpened():
        print(f"[Thread-Driver] ERROR: Cannot open camera {cam_id}")
        with state.lock:
            state.running = False
        return

    fps_time = time.time()
    frame_count = 0

    while state.running:
        ret, frame = cap.read()
        if not ret:
            print("[Thread-Driver] Frame read failed")
            time.sleep(0.05)
            continue

        result = monitor.process(frame)

        # Handle recalibration request from main thread (R key)
        with state.lock:
            if state.recalibrate:
                monitor.recalibrate()
                state.recalibrate = False

        with state.lock:
            state.driver_frame   = result["frame"]
            state.driver_score   = result["driver_score"]
            state.driver_status  = result["status"]
            state.driver_ear     = result["ear"]
            state.driver_perclos = result["perclos"]

        # FPS calc
        frame_count += 1
        if frame_count % 30 == 0:
            now = time.time()
            with state.lock:
                state.driver_fps = 30.0 / (now - fps_time)
            fps_time = now

    cap.release()
    print("[Thread-Driver] Stopped.")


# ─────────────────────────────────────────────
# THREAD 2 — ROAD MONITORING
# ─────────────────────────────────────────────

def road_thread(cam_id, yolo_model_path, pothole_model_path, signal_model_path):
    print(f"[Thread-Road] Starting on camera {cam_id}")
    monitor = RoadMonitor(
        model_path=yolo_model_path,
        pothole_path=pothole_model_path,
        signal_path=signal_model_path
    )

    cap = cv2.VideoCapture(cam_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

    if not cap.isOpened():
        print(f"[Thread-Road] ERROR: Cannot open camera {cam_id}")
        # Don't stop everything — fall back to score 0
        while state.running:
            with state.lock:
                blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                cv2.putText(blank, "Road cam not available", (40, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
                state.road_frame  = blank
                state.road_score  = 0
                state.road_status = "Camera unavailable"
            time.sleep(0.1)
        return

    fps_time    = time.time()
    frame_count = 0

    while state.running:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        result = monitor.process(frame)

        with state.lock:
            state.road_frame  = result["frame"]
            state.road_score  = result["road_score"]
            state.road_status = result["status"]

        frame_count += 1
        if frame_count % 30 == 0:
            now = time.time()
            with state.lock:
                state.road_fps = 30.0 / (now - fps_time)
            fps_time = now

    cap.release()
    print("[Thread-Road] Stopped.")


# ─────────────────────────────────────────────
# FUSION ENGINE
# ─────────────────────────────────────────────

def compute_fusion(driver_score, road_score):
    """
    Context-aware risk computation.
    Not just addition — weighted by context.

    Rules:
      - Both critical  → score 4 (maximum)
      - Driver critical + road danger → score 3
      - Either critical alone  → score 2
      - Both warning           → score 2
      - One warning            → score 1
      - All clear              → score 0
    """
    if driver_score == 2 and road_score == 2:
        return 4    # absolute maximum danger
    elif driver_score == 2 and road_score >= 1:
        return 3
    elif road_score == 2 and driver_score >= 1:
        return 3
    elif driver_score == 2 or road_score == 2:
        return 2
    elif driver_score == 1 and road_score == 1:
        return 2
    elif driver_score == 1 or road_score == 1:
        return 1
    return 0


# ─────────────────────────────────────────────
# DASHBOARD DISPLAY
# ─────────────────────────────────────────────

SCORE_COLORS = {
    0: (0, 200, 0),
    1: (0, 165, 255),
    2: (0, 80, 255),
    3: (0, 0, 255),
    4: (0, 0, 180),
}
SCORE_LABELS = {
    0: "ALL CLEAR",
    1: "STAY ALERT",
    2: "WARNING",
    3: "DANGER",
    4: "CRITICAL DANGER",
}

def build_dashboard(driver_f, road_f, driver_score, road_score,
                    combined, driver_status, road_status,
                    driver_fps, road_fps):
    """Build a side-by-side dashboard frame."""
    sw = int(FRAME_WIDTH  * DASHBOARD_SCALE)
    sh = int(FRAME_HEIGHT * DASHBOARD_SCALE)

    # Resize both feeds
    d_small = cv2.resize(driver_f, (sw, sh)) if driver_f is not None else \
              np.zeros((sh, sw, 3), dtype=np.uint8)
    r_small = cv2.resize(road_f,   (sw, sh)) if road_f is not None else \
              np.zeros((sh, sw, 3), dtype=np.uint8)

    # Label headers
    header_h = 30
    d_header = np.zeros((header_h, sw, 3), dtype=np.uint8)
    r_header = np.zeros((header_h, sw, 3), dtype=np.uint8)

    d_col = SCORE_COLORS.get(driver_score, (255, 255, 255))
    r_col = SCORE_COLORS.get(road_score,   (255, 255, 255))

    cv2.putText(d_header, f"DRIVER  score:{driver_score}  fps:{driver_fps:.0f}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, d_col, 1)
    cv2.putText(r_header, f"ROAD    score:{road_score}    fps:{road_fps:.0f}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, r_col, 1)

    left_col  = np.vstack([d_header, d_small])
    right_col = np.vstack([r_header, r_small])

    # Side by side
    gap = np.zeros((sh + header_h, 4, 3), dtype=np.uint8)
    side_by_side = np.hstack([left_col, gap, right_col])

    # Combined risk banner
    banner_h = 55
    banner   = np.zeros((banner_h, side_by_side.shape[1], 3), dtype=np.uint8)
    c_col    = SCORE_COLORS.get(min(combined, 4), (255, 255, 255))
    c_label  = SCORE_LABELS.get(min(combined, 4), "")

    cv2.rectangle(banner, (0, 0), (banner.shape[1], banner_h),
                  tuple(int(x * 0.25) for x in c_col), -1)

    cv2.putText(banner, f"  COMBINED RISK: {c_label}  ({combined})",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c_col, 2)
    cv2.putText(banner, f"  Driver: {driver_status[:50]}",
                (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    cv2.putText(banner, f"  Road:   {road_status[:50]}",
                (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    dashboard = np.vstack([banner, side_by_side])
    return dashboard


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Road & Drive Assistance System")
    parser.add_argument("--driver-cam",  type=int, default=DRIVER_CAM_ID)
    parser.add_argument("--road-cam",    type=str, default=str(ROAD_CAM_ID)) # Use str for path or int for ID
    parser.add_argument("--predictor",   type=str, default=SHAPE_PREDICTOR_PATH)
    parser.add_argument("--yolo",        type=str, default=YOLO_MODEL_PATH)
    parser.add_argument("--pothole",     type=str, default=POTHOLE_MODEL_PATH)
    parser.add_argument("--signal",      type=str, default=SIGNAL_MODEL_PATH)
    args = parser.parse_args()

    print("=" * 55)
    print("  Road & Drive Assistance System")
    print("  B.Tech Final Year Project")
    print("=" * 55)
    print(f"  Driver camera : {args.driver_cam}")
    print(f"  Road camera   : {args.road_cam}")
    print(f"  YOLO model    : {args.yolo}")
    print(f"  Pothole model : {args.pothole}")
    print(f"  Signal model  : {args.signal}")
    print("  Press Q to quit")
    print("=" * 55)

    alert = AlertSystem()

    # Start both threads
    t1 = threading.Thread(
        target=driver_thread,
        args=(args.driver_cam, args.predictor),
        daemon=True, name="DriverThread"
    )
    t2 = threading.Thread(
        target=road_thread,
        args=(args.road_cam, args.yolo, args.pothole, args.signal),
        daemon=True, name="RoadThread"
    )
    t1.start()
    t2.start()

    print("[Main] Threads started. Waiting for first frames...")
    time.sleep(2.0)

    try:
        while True:
            # Read shared state
            with state.lock:
                driver_f      = state.driver_frame.copy()   if state.driver_frame  is not None else None
                road_f        = state.road_frame.copy()     if state.road_frame    is not None else None
                driver_score  = state.driver_score
                road_score    = state.road_score
                driver_status = state.driver_status
                road_status   = state.road_status
                driver_fps    = state.driver_fps
                road_fps      = state.road_fps

            # ── FUSION ───────────────────────────────────────────────
            combined = compute_fusion(driver_score, road_score)

            with state.lock:
                state.combined_score = combined

            # ── ALERT ────────────────────────────────────────────────
            alert.trigger(driver_score, road_score, driver_status, road_status)

            # ── DISPLAY ──────────────────────────────────────────────
            if driver_f is not None or road_f is not None:
                # Provide blank frames if one camera isn't ready
                if driver_f is None:
                    driver_f = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(driver_f, "Driver cam loading...", (80, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
                if road_f is None:
                    road_f = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(road_f, "Road cam loading...", (80, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)

                dashboard = build_dashboard(
                    driver_f, road_f,
                    driver_score, road_score, combined,
                    driver_status, road_status,
                    driver_fps, road_fps
                )
                cv2.imshow("Road & Drive Assistance System", dashboard)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:    # Q or ESC to quit
                print("[Main] Quit signal received.")
                break
            elif key == ord("r") or key == ord("R"):
                with state.lock:
                    state.recalibrate = True
                print("[Main] Recalibration requested — look straight ahead.")

    except KeyboardInterrupt:
        print("[Main] Interrupted.")
    finally:
        with state.lock:
            state.running = False
        alert.stop()
        t1.join(timeout=3)
        t2.join(timeout=3)
        cv2.destroyAllWindows()
        print("[Main] System stopped cleanly.")


if __name__ == "__main__":
    main()
