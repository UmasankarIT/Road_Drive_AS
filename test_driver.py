"""
Driver Monitor Test
===================
Standalone test for driver monitoring with live EAR graph panel.

Run:
    python driver_test.py

Controls:
    Q / ESC  — quit
    R        — recalibrate head pose
    S        — save screenshot
    P        — pause / unpause
"""

import cv2
import numpy as np
import time
import argparse
from collections import deque

from new_driver_monitor import DriverMonitor
from config import (
    DRIVER_CAM_ID, SHAPE_PREDICTOR_PATH,
    FRAME_WIDTH, FRAME_HEIGHT, FPS_TARGET
)

# ─────────────────────────────────────────────
# GRAPH CONFIGURATION
# ─────────────────────────────────────────────
GRAPH_HISTORY = 150       # samples shown in graph
GRAPH_W       = 320       # graph panel width
GRAPH_H       = 220       # graph panel height
GRAPH_PAD     = 14        # padding inside graph
EAR_MIN       = 0.0
EAR_MAX       = 0.5

PANEL_W       = GRAPH_W   # stats panel same width as graph
PANEL_H       = 130       # stats panel height

SCORE_COLORS = {
    0: (0, 200, 0),
    1: (0, 165, 255),
    2: (0, 0, 255),
}
SCORE_LABELS = {
    0: "ALERT",
    1: "WARNING",
    2: "CRITICAL",
}


# ─────────────────────────────────────────────
# STATS PANEL
# ─────────────────────────────────────────────

def build_stats_panel(ear, ear_left, ear_right, mar,
                      perclos, thresh, yaw, pitch,
                      blink_count, driver_score, fps):
    pw, ph = PANEL_W, PANEL_H
    panel  = np.zeros((ph, pw, 3), dtype=np.uint8)

    sc  = SCORE_COLORS.get(min(driver_score, 2), (255, 255, 255))
    slb = SCORE_LABELS.get(min(driver_score, 2), "")

    # Title bar
    cv2.rectangle(panel, (0, 0), (pw, 22), (30, 30, 30), -1)
    cv2.putText(panel, "DRIVER  METRICS", (8, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    rows = [
        ("EAR  L",    f"{ear_left:.3f}",              (0, 220, 0) if ear_left  >= thresh else (0, 80, 255)),
        ("EAR  R",    f"{ear_right:.3f}",             (0, 220, 0) if ear_right >= thresh else (0, 80, 255)),
        ("EAR avg",   f"{ear:.3f}",                   (0, 220, 0) if ear       >= thresh else (0, 80, 255)),
        ("Threshold", f"{thresh:.3f} (adaptive)",     (100, 100, 220)),
        ("MAR",       f"{mar:.3f}",                   (200, 200, 0)),
        ("PERCLOS",   f"{perclos*100:.1f}%",           (0, 165, 255) if perclos < 0.30 else (0, 0, 255)),
        ("Yaw",       f"{yaw:.1f} deg",               (180, 180, 180)),
        ("Pitch",     f"{pitch:.1f} deg",             (180, 180, 180)),
        ("FPS",       f"{fps:.0f}",                   (120, 120, 120)),
    ]

    y = 34
    for label, value, col in rows:
        cv2.putText(panel, label,  (8,        y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        cv2.putText(panel, value,  (pw - 155, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
        y += 13

    # Status badge
    cv2.rectangle(panel, (6, ph - 24), (pw - 6, ph - 4),
                  tuple(int(x * 0.3) for x in sc), -1)
    cv2.putText(panel, f"Status: {slb}", (12, ph - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, sc, 1)

    return panel


# ─────────────────────────────────────────────
# EAR GRAPH
# ─────────────────────────────────────────────

def build_ear_graph(ear_history, threshold, perclos, driver_score):
    gw, gh = GRAPH_W, GRAPH_H
    pad    = GRAPH_PAD

    bg = {0: (12, 22, 12), 1: (12, 28, 38), 2: (12, 12, 38)}
    graph = np.full((gh, gw, 3), bg.get(min(driver_score, 2), (15, 20, 15)), dtype=np.uint8)

    # Grid
    for i in range(1, 5):
        y = pad + int((gh - 2*pad) * i / 4)
        cv2.line(graph, (pad, y), (gw - pad, y), (35, 35, 35), 1)
    for i in range(1, 7):
        x = pad + int((gw - 2*pad) * i / 6)
        cv2.line(graph, (x, pad), (x, gh - pad), (35, 35, 35), 1)

    # Y-axis labels
    for val in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        y = pad + int((gh - 2*pad) * (1.0 - (val - EAR_MIN) / (EAR_MAX - EAR_MIN)))
        cv2.putText(graph, f"{val:.1f}", (2, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (70, 70, 70), 1)

    def val_to_y(v):
        v = max(EAR_MIN, min(EAR_MAX, v))
        r = (v - EAR_MIN) / (EAR_MAX - EAR_MIN)
        return pad + int((gh - 2*pad) * (1.0 - r))

    def idx_to_x(i, total):
        return pad + int((gw - 2*pad) * i / max(total - 1, 1))

    # Threshold line (dashed red)
    ty = val_to_y(threshold)
    for x in range(pad, gw - pad, 8):
        cv2.line(graph, (x, ty), (min(x+5, gw-pad), ty), (0, 50, 200), 1)
    cv2.putText(graph, f"thresh {threshold:.3f}",
                (gw - 100, ty - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80, 100, 255), 1)

    # PERCLOS line (orange)
    pm  = EAR_MIN + perclos * (EAR_MAX - EAR_MIN)
    py  = val_to_y(pm)
    cv2.line(graph, (pad, py), (gw - pad, py), (0, 130, 255), 1)
    cv2.putText(graph, f"PERCLOS {perclos*100:.0f}%",
                (gw - 105, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 165, 255), 1)

    # PERCLOS 30% danger line (dashed orange)
    danger_perclos_y = val_to_y(EAR_MIN + 0.30 * (EAR_MAX - EAR_MIN))
    for x in range(pad, gw - pad, 6):
        cv2.line(graph, (x, danger_perclos_y),
                 (min(x+3, gw-pad), danger_perclos_y), (0, 80, 180), 1)

    # EAR line
    history = list(ear_history)
    n = len(history)
    if n >= 2:
        for i in range(1, n):
            x0 = idx_to_x(i-1, n);  y0 = val_to_y(history[i-1])
            x1 = idx_to_x(i,   n);  y1 = val_to_y(history[i])
            col = (0, 200, 0) if history[i] >= threshold else (0, 0, 220)
            cv2.line(graph, (x0, y0), (x1, y1), col, 1)

    # Current value dot
    if history:
        cx = idx_to_x(n-1, n)
        cy = val_to_y(history[-1])
        dc = (0, 255, 0) if history[-1] >= threshold else (0, 0, 255)
        cv2.circle(graph, (cx, cy), 5, dc, -1)
        cv2.putText(graph, f"{history[-1]:.3f}", (cx - 28, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, dc, 1)

    # Title + legend
    cv2.putText(graph, "EAR over time",
                (pad, gh - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (100, 100, 100), 1)
    cv2.putText(graph, "green=open  red=closed  orange=PERCLOS",
                (pad, gh - 5),  cv2.FONT_HERSHEY_SIMPLEX, 0.28, (80, 80, 80), 1)

    # Border
    cv2.rectangle(graph, (pad-1, pad-1), (gw-pad+1, gh-pad+1), (55, 55, 55), 1)

    return graph


# ─────────────────────────────────────────────
# MAIN BANNER
# ─────────────────────────────────────────────

def build_banner(driver_score, driver_status, paused):
    bw  = FRAME_WIDTH + 4 + GRAPH_W
    bh  = 50
    sc  = SCORE_COLORS.get(min(driver_score, 2), (255, 255, 255))
    slb = SCORE_LABELS.get(min(driver_score, 2), "")

    banner = np.zeros((bh, bw, 3), dtype=np.uint8)
    cv2.rectangle(banner, (0, 0), (bw, bh),
                  tuple(int(x * 0.25) for x in sc), -1)

    pause_tag = "  [PAUSED]" if paused else ""
    cv2.putText(banner, f"  DRIVER MONITOR — {slb}{pause_tag}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, sc, 2)
    cv2.putText(banner, f"  {driver_status[:80]}",
                (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return banner


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Driver Monitor Test with EAR Graph")
    parser.add_argument("--cam",       type=int, default=DRIVER_CAM_ID)
    parser.add_argument("--predictor", type=str, default=SHAPE_PREDICTOR_PATH)
    args = parser.parse_args()

    print("=" * 50)
    print("  Driver Monitor Test")
    print(f"  Camera    : {args.cam}")
    print(f"  Predictor : {args.predictor}")
    print("  Q/ESC=quit  R=recalibrate  S=screenshot  P=pause")
    print("=" * 50)

    monitor = DriverMonitor(shape_predictor_path=args.predictor)

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.cam}")
        return

    ear_history  = deque([0.0] * GRAPH_HISTORY, maxlen=GRAPH_HISTORY)
    blink_count  = 0
    paused       = False
    screenshot_n = 0

    fps_time     = time.time()
    frame_count  = 0
    fps          = 0.0

    last_result  = None

    print("[DriverTest] Running. Press Q to quit.")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[DriverTest] Frame read failed.")
                break

            result      = monitor.process(frame)
            last_result = result

            ear_history.append(result["ear"])

            frame_count += 1
            if frame_count % 20 == 0:
                now = time.time()
                fps = 20.0 / max(now - fps_time, 1e-6)
                fps_time    = now
                frame_count = 0
        else:
            result = last_result
            if result is None:
                time.sleep(0.05)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue

        # Pull values
        ear        = result.get("ear",        0.0)
        ear_left   = result.get("ear_left",   0.0)
        ear_right  = result.get("ear_right",  0.0)
        mar        = result.get("mar",        0.0)
        perclos    = result.get("perclos",    0.0)
        yaw        = result.get("yaw",        0.0)
        pitch      = result.get("pitch",      0.0)
        score      = result.get("driver_score", 0)
        status     = result.get("status",     "")
        thresh     = getattr(monitor, "adaptive_ear_thresh", 0.25)

        # ── Build panels ─────────────────────────────────────────────
        cam_frame   = result["frame"]
        cam_resized = cv2.resize(cam_frame, (FRAME_WIDTH, FRAME_HEIGHT))

        stats  = build_stats_panel(ear, ear_left, ear_right, mar,
                                   perclos, thresh, yaw, pitch,
                                   blink_count, score, fps)
        graph  = build_ear_graph(ear_history, thresh, perclos, score)

        # Pad stats panel height to match graph if needed
        total_side_h = PANEL_H + GRAPH_H
        cam_h        = FRAME_HEIGHT

        # Align side panel height to camera height
        side = np.vstack([stats, graph])
        if side.shape[0] < cam_h:
            pad = np.zeros((cam_h - side.shape[0], GRAPH_W, 3), dtype=np.uint8)
            side = np.vstack([side, pad])
        else:
            side = side[:cam_h, :, :]

        sep  = np.zeros((cam_h, 4, 3), dtype=np.uint8)
        sep[:] = (50, 50, 50)

        body   = np.hstack([cam_resized, sep, side])
        banner = build_banner(score, status, paused)

        # Resize banner width to match body if needed
        if banner.shape[1] != body.shape[1]:
            banner = cv2.resize(banner, (body.shape[1], banner.shape[0]))

        window = np.vstack([banner, body])

        cv2.imshow("Driver Monitor Test", window)

        # ── Key handling ─────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            print("[DriverTest] Quit.")
            break

        elif key in (ord("r"), ord("R")):
            monitor.recalibrate()
            print("[DriverTest] Recalibrating...")

        elif key in (ord("s"), ord("S")):
            fname = f"driver_screenshot_{screenshot_n}.png"
            cv2.imwrite(fname, window)
            screenshot_n += 1
            print(f"[DriverTest] Screenshot saved: {fname}")

        elif key in (ord("p"), ord("P")):
            paused = not paused
            print(f"[DriverTest] {'Paused' if paused else 'Resumed'}")

    cap.release()
    cv2.destroyAllWindows()
    print("[DriverTest] Done.")


if __name__ == "__main__":
    main()