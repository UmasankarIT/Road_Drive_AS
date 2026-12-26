
"""
Road Monitoring Module  (Enhanced)
====================================
Detects road hazards using:
  - YOLOv8 (standard COCO)          -> obstacles, animals, vehicles
  - YOLOv8 (fine-tuned, optional)   -> potholes + road damage
  - GTSRB / custom model (optional) -> traffic signs & signals
  - OpenCV Hough                     -> lane detection + departure warning

road_risk_score per frame:
  0 = clear road
  1 = caution    (lane drift | distant hazard | traffic signal)
  2 = danger     (pothole / obstacle close ahead)

Usage:
    monitor = RoadMonitor()
    result  = monitor.process(frame)          # frame = BGR numpy array

Dependencies:
    pip install ultralytics opencv-python numpy
"""

import cv2
import numpy as np
from ultralytics import YOLO
import os

from config import (
    YOLO_MODEL_PATH, POTHOLE_MODEL_PATH, SIGNAL_MODEL_PATH,
    CONF_DEFAULT, CONF_POTHOLE, CONF_SIGNAL,
    CLOSE_ZONE_RATIO, LARGE_BOX_RATIO, LANE_DEPARTURE_PIX
)

# ── COCO class taxonomy ───────────────────────────────────────────────────────
# Full COCO id → name list (80 classes).  We only care about road-relevant ones.
COCO_DANGER_IDS = frozenset({
    0,   # person
    1,   # bicycle
    3,   # motorcycle
    5,   # bus
    7,   # truck
    15,  # cat
    16,  # dog
    17,  # horse
    18,  # sheep
    19,  # cow
    20,  # elephant
    21,  # bear
})

COCO_CAUTION_IDS = frozenset({
    2,   # car
    9,   # traffic light
    11,  # stop sign
})

# ── Traffic-signal / hazard class names (used when fine-tuned models are loaded)
SIGNAL_CLASSES = {
    "red light", "green light", "yellow light",
    "stop sign", "speed limit", "no entry",
    "pedestrian crossing", "warning sign",
}

POTHOLE_CLASSES = {
    "pothole", "road damage", "crack", "alligator crack",
    "longitudinal crack", "transverse crack",
}

# ── Colour palette (BGR) ──────────────────────────────────────────────────────
COLOUR = {
    "danger":  (0,   0,   255),   # red
    "caution": (0,   165, 255),   # orange
    "safe":    (0,   200,  0),    # green
    "lane":    (0,   255,  0),    # bright green
    "zone":    (0,   0,   200),   # dark red
    "signal":  (255, 200,  0),    # gold
    "pothole": (0,   80,  255),   # vivid red-orange
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS (now methods of RoadMonitor)
# ─────────────────────────────────────────────────────────────────────────────

def _average_line(lines_list: list, frame_h: int):
    """
    Fit a single representative line through a set of Hough segments.
    Returns (x_start, y_start, x_end, y_end) at the bottom and mid-frame,
    or None if the list is empty or fitting fails.
    """
    if not lines_list:
        return None
    xs, ys = [], []
    for x1, y1, x2, y2 in lines_list:
        xs += [x1, x2]
        ys += [y1, y2]

    ys_arr = np.array(ys, dtype=float)
    xs_arr = np.array(xs, dtype=float)

    # Guard against degenerate cases (all identical y or x values)
    if np.std(ys_arr) < 1e-3:
        return None
    try:
        poly = np.polyfit(ys_arr, xs_arr, 1)
    except np.linalg.LinAlgError:
        return None

    y_start = frame_h
    y_end   = int(frame_h * 0.58)
    x_start = int(np.polyval(poly, y_start))
    x_end   = int(np.polyval(poly, y_end))
    return x_start, y_start, x_end, y_end


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────

class RoadMonitor:
    """
    Parameters
    ----------
    model_path   : path to primary YOLOv8 COCO model
    pothole_path : path to optional fine-tuned pothole/road-damage model
    signal_path  : path to optional fine-tuned traffic-sign model
    """

    def __init__(
        self,
        model_path:   str        = YOLO_MODEL_PATH,
        pothole_path: str | None = POTHOLE_MODEL_PATH,
        signal_path:  str | None = SIGNAL_MODEL_PATH,
        conf_default: float      = CONF_DEFAULT,
        conf_pothole: float      = CONF_POTHOLE,
        conf_signal:  float      = CONF_SIGNAL,
        close_zone_ratio: float  = CLOSE_ZONE_RATIO,
        large_box_ratio: float   = LARGE_BOX_RATIO,
        lane_departure_pix: int  = LANE_DEPARTURE_PIX
    ):
        print(f"[RoadMonitor] Loading primary model  : {model_path}")
        self._coco_model = YOLO(model_path)
        self.conf_default = conf_default
        self.conf_pothole = conf_pothole
        self.conf_signal = conf_signal
        self.close_zone_ratio = close_zone_ratio
        self.large_box_ratio = large_box_ratio
        self.lane_departure_pix = lane_departure_pix

        self._pothole_model = None
        if pothole_path and os.path.exists(pothole_path):
            print(f"[RoadMonitor] Loading pothole model  : {pothole_path}")
            self._pothole_model = YOLO(pothole_path)
        else:
            print("[RoadMonitor] Pothole model not set  — "
                  "only COCO obstacle classes will be used for road damage.")

        self._signal_model = None
        if signal_path and os.path.exists(signal_path):
            print(f"[RoadMonitor] Loading signal model   : {signal_path}")
            self._signal_model = YOLO(signal_path)
        else:
            print("[RoadMonitor] Signal model not set   — "
                  "traffic lights & stop signs from COCO only.")

        print("[RoadMonitor] Ready.\n")

    # ── Internal inference helpers ────────────────────────────────────────────

    def _run_coco(self, frame: np.ndarray) -> list[dict]:
        """Run primary COCO model and return normalised detection dicts."""
        results = self._coco_model(frame, verbose=False, conf=self.conf_default)[0]
        detections = []
        names = self._coco_model.names

        for box in results.boxes:
            cls_id   = int(box.cls[0])
            conf     = float(box.conf[0])
            cls_name = names.get(cls_id, "unknown").lower()
            bx       = tuple(map(int, box.xyxy[0]))

            detections.append({
                "class":  cls_name,
                "cls_id": cls_id,
                "conf":   conf,
                "box":    bx,
                "source": "coco",
            })
        return detections

    def _run_pothole(self, frame: np.ndarray) -> list[dict]:
        """Run fine-tuned pothole model if loaded."""
        if not self._pothole_model:
            return []
        results = self._pothole_model(frame, verbose=False, conf=self.conf_pothole)[0]
        names   = self._pothole_model.names
        detections = []

        for box in results.boxes:
            cls_name = names.get(int(box.cls[0]), "road_damage").lower()
            detections.append({
                "class":  cls_name,
                "cls_id": int(box.cls[0]),
                "conf":   float(box.conf[0]),
                "box":    tuple(map(int, box.xyxy[0])),
                "source": "pothole",
            })
        return detections

    def _run_signal(self, frame: np.ndarray) -> list[dict]:
        """Run fine-tuned traffic-sign model if loaded."""
        if not self._signal_model:
            return []
        results = self._signal_model(frame, verbose=False, conf=self.conf_signal)[0]
        names   = self._signal_model.names
        detections = []

        for box in results.boxes:
            cls_name = names.get(int(box.cls[0]), "sign").lower()
            detections.append({
                "class":  cls_name,
                "cls_id": int(box.cls[0]),
                "conf":   float(box.conf[0]),
                "box":    tuple(map(int, box.xyxy[0])),
                "source": "signal",
            })
        return detections

    # ── Risk scoring ──────────────────────────────────────────────────────────

    def _score_detection(
        self,
        det: dict,
        frame_h: int,
        frame_w: int,
    ) -> tuple[int, str, str]:
        """
        Classify a single detection.

        Returns
        -------
        score      : 0 | 1 | 2
        status_msg : short human-readable string
        box_type   : "danger" | "caution" | "signal" | "pothole" | "safe"
        """
        cls_name = det["class"]
        cls_id   = det["cls_id"]
        source   = det["source"]
        bx       = det["box"]
        close    = self._is_in_close_zone(bx, frame_h)
        area     = self._box_area_ratio(bx, frame_w, frame_h)

        # ── Pothole / road damage (dedicated model) ───────────────────────────
        if source == "pothole" or cls_name in POTHOLE_CLASSES:
            if close or area > self.large_box_ratio:
                return 2, f"POTHOLE AHEAD ({cls_name})", "pothole"
            return 1, f"Road damage detected ({cls_name})", "caution"

        # ── Traffic signals / signs ───────────────────────────────────────────
        if source == "signal" or cls_name in SIGNAL_CLASSES:
            # Red light / stop sign → stronger caution
            if any(kw in cls_name for kw in ("red", "stop", "no entry")):
                return 1, f"SIGNAL: {cls_name.upper()}", "signal"
            return 1, f"Signal: {cls_name}", "signal"

        # ── COCO traffic light (class 9) handled via COCO path ─────────────
        if cls_id == 9:    # traffic light
            return 1, "Traffic light ahead", "signal"
        if cls_id == 11:   # stop sign
            return 1, "Stop sign ahead", "signal"

        # ── COCO danger classes (persons, animals, large vehicles) ────────────
        if cls_id in COCO_DANGER_IDS:
            if close or area > self.large_box_ratio:
                return 2, f"{cls_name.upper()} AHEAD", "danger"
            return 1, f"{cls_name} detected", "caution"

        # ── COCO caution classes (cars etc.) ──────────────────────────────────
        if cls_id in COCO_CAUTION_IDS:
            return 1, f"{cls_name} detected", "caution"

        # Not road-relevant
        return 0, "", "safe"

    def detect_lanes(self, frame: np.ndarray):
        """
        Detect left/right lane markings with Canny + Hough.

        Returns
        -------
        left_x_bottom  : int
        right_x_bottom : int
        annotated      : np.ndarray   (frame with lane lines drawn)
        departed       : bool
        """
        h, w = frame.shape[:2]
        gray          = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur          = cv2.GaussianBlur(gray, (5, 5), 0)
        edges         = cv2.Canny(blur, 50, 150)

        # Trapezoidal ROI mask
        mask = np.zeros_like(edges)
        roi_pts = np.array([[
            (int(w * 0.05), h),
            (int(w * 0.42), int(h * 0.58)),
            (int(w * 0.58), int(h * 0.58)),
            (int(w * 0.95), h),
        ]], dtype=np.int32)
        cv2.fillPoly(mask, roi_pts, 255)
        masked_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1, theta=np.pi / 180,
            threshold=50,
            minLineLength=80,
            maxLineGap=150,
        )

        left_segs, right_segs = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.3:          # discard near-horizontal noise
                    continue
                (left_segs if slope < 0 else right_segs).append(line[0])

        left_avg  = _average_line(left_segs,  h)
        right_avg = _average_line(right_segs, h)

        annotated      = frame.copy()
        left_x_bottom  = w // 4
        right_x_bottom = 3 * w // 4

        if left_avg:
            x1, y1, x2, y2 = left_avg
            cv2.line(annotated, (x1, y1), (x2, y2), COLOUR["lane"], 3)
            left_x_bottom = x1
        if right_avg:
            x1, y1, x2, y2 = right_avg
            cv2.line(annotated, (x1, y1), (x2, y2), COLOUR["lane"], 3)
            right_x_bottom = x1

        lane_center  = (left_x_bottom + right_x_bottom) // 2
        frame_center = w // 2
        departed     = abs(lane_center - frame_center) > self.lane_departure_pix

        # Visual: lane-centre dot (magenta) + frame-centre dot (cyan)
        cv2.circle(annotated, (lane_center,  h - 20), 6, (255, 0, 255), -1)
        cv2.circle(annotated, (frame_center, h - 20), 6, (0, 255, 255), -1)

        return left_x_bottom, right_x_bottom, annotated, departed


    def _draw_box(self, frame: np.ndarray, box: tuple, label: str, colour: tuple) -> None:
        """Draw a labelled bounding box on *frame* in-place."""
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        # Semi-transparent label background for readability
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx, ty = x1, max(y1 - 6, text_size[1] + 2)
        cv2.rectangle(frame,
                      (tx, ty - text_size[1] - 2),
                      (tx + text_size[0] + 2, ty + 2),
                      colour, -1)
        cv2.putText(frame, label, (tx + 1, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


    def _score_colour(self, score: int) -> tuple:
        if score == 2:
            return COLOUR["danger"]
        if score == 1:
            return COLOUR["caution"]
        return COLOUR["safe"]

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> dict:
        """
        Process one road frame.

        Returns
        -------
        dict with keys:
            road_score   : int (0 / 1 / 2)
            detections   : list[dict]  — each has class, conf, box, score, source
            lane_departed: bool
            status       : str
            frame        : annotated BGR frame
        """
        h, w  = frame.shape[:2]
        annotated     = frame.copy()
        road_score    = 0
        status_parts  = []
        all_detections = []

        # ── Run all models ────────────────────────────────────────────────────
        raw_dets = (
            self._run_coco(frame)
            + self._run_pothole(frame)
            + self._run_signal(frame)
        )

        # ── Score every detection, collect results ────────────────────────────
        # We must score ALL detections first before drawing so the final
        # road_score colour is correct on every box (fixes original colour bug).

        scored = []
        for det in raw_dets:
            score, msg, box_type = self._score_detection(det, h, w)
            det.update({"det_score": score, "box_type": box_type})
            road_score = max(road_score, score)
            if msg:
                status_parts.append(msg)
            scored.append(det)
            all_detections.append(det)

        # ── Draw boxes (now road_score is final for YOLO detections) ─────────
        for det in scored:
            box_type = det["box_type"]
            if box_type == "pothole":
                colour = COLOUR["pothole"]
            elif box_type == "signal":
                colour = COLOUR["signal"]
            elif box_type == "danger":
                colour = COLOUR["danger"]
            elif box_type == "caution":
                colour = COLOUR["caution"]
            else:
                colour = COLOUR["safe"]

            label = f"{det['class']} {det['conf']:.2f}"
            self._draw_box(annotated, det["box"], label, colour)

        # ── Lane detection ────────────────────────────────────────────────────
        _, _, annotated, departed = self.detect_lanes(annotated)

        if departed:
            road_score = max(road_score, 1)
            status_parts.append("Lane departure warning")

        # ── Danger-zone line ──────────────────────────────────────────────────
        zone_y = int(h * self.close_zone_ratio)
        cv2.line(annotated, (0, zone_y), (w, zone_y), COLOUR["zone"], 1)
        cv2.putText(annotated, "danger zone", (5, zone_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOUR["zone"], 1)

        # ── HUD: status bar ───────────────────────────────────────────────────
        status_text = " | ".join(dict.fromkeys(status_parts)) \
                      if status_parts else "Road clear"
        score_col   = self._score_colour(road_score)

        labels = {0: "CLEAR", 1: "CAUTION", 2: "DANGER"}
        cv2.putText(annotated,
                    f"[{labels[road_score]}]  {status_text}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_col, 2)

        # ── Legend (bottom-left) ──────────────────────────────────────────────
        legend = [
            ("Pothole / Road dmg", COLOUR["pothole"]),
            ("Danger obstacle",    COLOUR["danger"]),
            ("Caution / vehicle",  COLOUR["caution"]),
            ("Signal / sign",      COLOUR["signal"]),
            ("Lane line",          COLOUR["lane"]),
        ]
        ly = h - 10 - len(legend) * 18
        for text, col in legend:
            cv2.rectangle(annotated, (8, ly - 10), (22, ly + 2), col, -1)
            cv2.putText(annotated, text, (28, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            ly += 18

        return {
            "road_score":    road_score,
            "detections":    all_detections,
            "lane_departed": departed,
            "status":        status_text,
            "frame":         annotated,
        }

    def _is_in_close_zone(self, box: tuple, frame_h: int) -> bool:
        """Return True if the bottom of *box* falls in the danger zone."""
        _, _, _, y2 = box
        return y2 > frame_h * self.close_zone_ratio


    def _box_area_ratio(self, box: tuple, frame_w: int, frame_h: int) -> float:
        """Fraction of frame area covered by *box*."""
        x1, y1, x2, y2 = box
        return ((x2 - x1) * (y2 - y1)) / max(frame_w * frame_h, 1)


# ─────────────────────────────────────────────────────────────────────────────
# QUICK TEST  (run with: python road_monitor.py --src 0)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, sys
    from config import (
        YOLO_MODEL_PATH, POTHOLE_MODEL_PATH, SIGNAL_MODEL_PATH,
        ROAD_CAM_ID, FRAME_WIDTH, FRAME_HEIGHT, FPS_TARGET
    )

    parser = argparse.ArgumentParser(description="Road Monitor live demo")
    parser.add_argument("--src",     default=str(ROAD_CAM_ID),  help="Video source (0=webcam, or path)")
    parser.add_argument("--yolo",    default=YOLO_MODEL_PATH, help="YOLOv8 base model path (.pt)")
    parser.add_argument("--pothole", default=POTHOLE_MODEL_PATH, help="Pothole model path (.pt)")
    parser.add_argument("--signal",  default=SIGNAL_MODEL_PATH, help="Signal model path (.pt)")
    args = parser.parse_args()

    src = int(args.src) if args.src.isdigit() else args.src
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {src}")
        sys.exit(1)

    monitor = RoadMonitor(
        model_path=args.yolo,
        pothole_path=args.pothole,
        signal_path=args.signal,
    )

    print("Press  Q  to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = monitor.process(frame)
        cv2.imshow("Road Monitor", result["frame"])

        score = result["road_score"]
        if score > 0:
            print(f"  Score={score}  {result['status']}")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
