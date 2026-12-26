"""
Driver Monitoring Module
========================
Detects drowsiness and head direction using:
  - Dlib 68-point facial landmarks  -> EAR (eyes) + MAR (mouth)
  - MediaPipe FaceMesh              -> Head pose (yaw / pitch / roll)

Returns a driver_risk_score every frame:
  0 = alert
  1 = mild warning  (eyes closing OR head turning a little)
  2 = critical      (eyes closed too long OR head turned too far)
"""

import cv2
import dlib
import numpy as np
import mediapipe as mp
from scipy.spatial import distance as dist
from collections import deque
import time

# ─────────────────────────────────────────────
# CONFIGURATION  (tune these for your setup)
# ─────────────────────────────────────────────
# ── Time-based thresholds (seconds) — work correctly at any FPS ──────────────
# Converted to frame counts dynamically inside DriverMonitor using real FPS.
# Changing these values changes the real-world response time, not frame counts.
EAR_CLOSED_WARN_SEC  = 0.4   # seconds eyes closed → "Eyes closing"  label
EAR_CLOSED_ALERT_SEC = 0.8   # seconds eyes closed → "DROWSY"        label + score 2
MAR_OPEN_SEC         = 0.5   # seconds mouth open  → "Yawning"       label
HEAD_WARN_SEC        = 0.5   # seconds head turned → "Head moving"   label
HEAD_ALERT_SEC       = 1.0   # seconds head turned → "Head turned X" label + score 2

# Keep these as fallback defaults (used before FPS is measured)
EAR_THRESHOLD        = 0.25
MAR_THRESHOLD        = 0.6
PERCLOS_WINDOW_SEC   = 60
PERCLOS_THRESHOLD    = 0.30
YAW_THRESHOLD        = 30
PITCH_THRESHOLD      = 20

# Dlib landmark indices
LEFT_EYE_IDX  = list(range(36, 42))
RIGHT_EYE_IDX = list(range(42, 48))
MOUTH_IDX     = list(range(60, 68))

# MediaPipe face mesh for head pose (landmark indices used inline)

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def eye_aspect_ratio(eye):
    """Compute EAR: ratio of eye height to width."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    """Compute MAR: ratio of mouth opening to width."""
    A = dist.euclidean(mouth[1], mouth[7])
    B = dist.euclidean(mouth[2], mouth[6])
    C = dist.euclidean(mouth[3], mouth[5])
    D = dist.euclidean(mouth[0], mouth[4])
    return (A + B + C) / (2.0 * D)

def get_landmarks(shape, indices):
    """Extract (x,y) coords for given landmark indices."""
    return np.array([(shape.part(i).x, shape.part(i).y) for i in indices],
                    dtype=np.float64)


# ─────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────

class DriverMonitor:
    def __init__(self, shape_predictor_path="shape_predictor_68_face_landmarks.dat"):
        print("[DriverMonitor] Loading models...")

        # Dlib face detector + landmark predictor
        self.detector  = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(shape_predictor_path)

        # MediaPipe face mesh for head pose
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh    = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Counters
        self.ear_counter      = 0
        self.mar_counter      = 0
        self.head_counter     = 0
        self._ear_open_streak = 0   # noise-tolerance counter for EAR

        # FPS estimate must be initialized before _update_thresholds()
        self.fps_estimate    = 30
        self._fps_last_time  = time.time()

        # Frame-count thresholds — recomputed whenever FPS changes
        self._update_thresholds()

        # PERCLOS rolling window: store 1 (closed) or 0 (open) each frame
        # fps_estimate is updated dynamically each frame so the window
        # always covers exactly PERCLOS_WINDOW_SEC seconds of real time.
        self._fps_frame_count = 0
        self.perclos_buffer  = deque(
            maxlen=int(PERCLOS_WINDOW_SEC * self.fps_estimate)
        )

        # Calibration: reference head pose (first N frames)
        self.ref_yaw   = 0.0
        self.ref_pitch = 0.0
        self.calibrated      = False
        self.calib_frames    = []
        self.calib_needed    = 60    # 60 frames (~2s) gives a more stable baseline

        # Adaptive threshold calibration per driver
        self.adaptive_ear_samples = []
        self.adaptive_ear_ready   = False
        self.adaptive_ear_thresh  = EAR_THRESHOLD

        print("[DriverMonitor] Ready.")

    # ── Dynamic FPS tracking for PERCLOS ─────────
    def _update_fps(self):
        """
        Update fps_estimate from real frame timing.
        Resize the PERCLOS deque maxlen so it always covers
        exactly PERCLOS_WINDOW_SEC seconds regardless of camera FPS.
        """
        self._fps_frame_count += 1
        if self._fps_frame_count >= 30:
            now = time.time()
            elapsed = now - self._fps_last_time
            if elapsed > 0:
                new_fps = self._fps_frame_count / elapsed
                if abs(new_fps - self.fps_estimate) > 2:   # only resize on meaningful change
                    self.fps_estimate = new_fps
                    new_maxlen = max(1, int(PERCLOS_WINDOW_SEC * self.fps_estimate))
                    old_data = list(self.perclos_buffer)
                    self.perclos_buffer = deque(old_data[-new_maxlen:], maxlen=new_maxlen)
                    self._update_thresholds()   # recalculate frame counts for new FPS
            self._fps_last_time   = now
            self._fps_frame_count = 0

    def _update_thresholds(self):
        """Convert time-based thresholds to frame counts using current FPS."""
        fps = max(1, self.fps_estimate)
        self.ear_warn_frames  = max(2, int(EAR_CLOSED_WARN_SEC  * fps))
        self.ear_alert_frames = max(4, int(EAR_CLOSED_ALERT_SEC * fps))
        self.mar_frames       = max(2, int(MAR_OPEN_SEC          * fps))
        self.head_warn_frames = max(2, int(HEAD_WARN_SEC         * fps))
        self.head_alert_frames= max(4, int(HEAD_ALERT_SEC        * fps))
        print(f"[DriverMonitor] Thresholds at {fps:.0f}fps — "
              f"eye_warn:{self.ear_warn_frames}f  eye_alert:{self.ear_alert_frames}f  "
              f"head_warn:{self.head_warn_frames}f  head_alert:{self.head_alert_frames}f")

    # ── Adaptive EAR calibration ─────────────────
    def calibrate_ear(self, ear_value):
        """
        Collect open-eye EAR samples for the first ~5 seconds.
        Threshold = mean * 0.75  (75% of the driver's natural open-eye EAR).
        This scales with the person — someone with naturally narrow eyes
        (open EAR ~0.22) gets a threshold ~0.165, not a hardcoded 0.25
        that would be above their closed-eye value.
        Clamp kept wide: [0.15, 0.28] to stay safe.
        """
        if self.adaptive_ear_ready:
            return
        # Only collect samples when eyes look open (above a loose floor)
        if ear_value > 0.15:
            self.adaptive_ear_samples.append(ear_value)
        if len(self.adaptive_ear_samples) >= 150:   # ~5s at 30fps
            arr = np.array(self.adaptive_ear_samples)
            mean_open = float(np.median(arr))        # median is robust to blinks
            self.adaptive_ear_thresh = mean_open * 0.75
            self.adaptive_ear_thresh = max(0.15, min(0.28, self.adaptive_ear_thresh))
            self.adaptive_ear_ready  = True
            print(f"[DriverMonitor] Adaptive EAR threshold set: {self.adaptive_ear_thresh:.3f}"
                  f"  (open-eye median={mean_open:.3f})")

    # ── Head pose via MediaPipe ───────────────────
    def get_head_pose(self, frame):
        """
        Returns (yaw, pitch) in degrees using MediaPipe FaceMesh.
        Positive yaw  = head turned right
        Positive pitch = head tilted down
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None, None

        lm = results.multi_face_landmarks[0].landmark

        # 2D image points (nose tip, chin, eye corners, mouth corners)
        image_points = np.array([
            [lm[1].x * w,   lm[1].y * h],    # nose tip
            [lm[152].x * w, lm[152].y * h],   # chin
            [lm[33].x * w,  lm[33].y * h],    # left eye left corner
            [lm[263].x * w, lm[263].y * h],   # right eye right corner
            [lm[61].x * w,  lm[61].y * h],    # left mouth corner
            [lm[291].x * w, lm[291].y * h],   # right mouth corner
        ], dtype=np.float64)

        # 3D model points (generic face model)
        model_points = np.array([
            [0.0,    0.0,    0.0],
            [0.0,   -330.0, -65.0],
            [-225.0, 170.0, -135.0],
            [225.0,  170.0, -135.0],
            [-150.0,-150.0, -125.0],
            [150.0, -150.0, -125.0],
        ])

        focal_length = w
        cam_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rvec, tvec = cv2.solvePnP(
            model_points, image_points, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return None, None

        rmat, _ = cv2.Rodrigues(rvec)
        # Decompose rotation matrix to Euler angles
        sy = np.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
        pitch = float(np.degrees(np.arctan2(-rmat[2,0], sy)))
        yaw   = float(np.degrees(np.arctan2(rmat[1,0], rmat[0,0])))

        # Calibration: subtract reference pose
        if not self.calibrated:
            self.calib_frames.append((yaw, pitch))
            if len(self.calib_frames) >= self.calib_needed:
                arr = np.array(self.calib_frames)
                # Use median instead of mean — one bad frame (e.g. a glance left)
                # can't skew the baseline the way it would with mean.
                # Also reject outliers beyond 1.5 IQR before computing final ref.
                for col_idx, name in [(0, "yaw"), (1, "pitch")]:
                    col = arr[:, col_idx]
                    q1, q3 = np.percentile(col, 25), np.percentile(col, 75)
                    iqr = q3 - q1
                    clean = col[(col >= q1 - 1.5 * iqr) & (col <= q3 + 1.5 * iqr)]
                    if name == "yaw":
                        self.ref_yaw   = float(np.median(clean))
                    else:
                        self.ref_pitch = float(np.median(clean))
                self.calibrated = True
                print(f"[DriverMonitor] Head pose calibrated. "
                      f"Ref yaw={self.ref_yaw:.1f}  pitch={self.ref_pitch:.1f}")

        yaw   -= self.ref_yaw
        pitch -= self.ref_pitch
        return yaw, pitch

    # ── PERCLOS score ─────────────────────────────
    def get_perclos(self):
        if len(self.perclos_buffer) < 10:
            return 0.0
        return sum(self.perclos_buffer) / len(self.perclos_buffer)

    # ── Manual recalibration ──────────────────────
    def recalibrate(self):
        """
        Reset head-pose calibration so the next 60 frames are used
        as the new baseline. Press 'R' in main.py to trigger this.
        """
        self.calibrated       = False
        self.calib_frames     = []
        self.head_counter     = 0
        self._ear_open_streak = 0
        self._update_thresholds()
        print("[DriverMonitor] Recalibrating head pose — look straight ahead.")

    # ── Main process frame ────────────────────────
    def process(self, frame):
        """
        Process one frame. Returns:
          result dict with keys:
            'driver_score' : 0/1/2
            'ear'          : float
            'mar'          : float
            'yaw'          : float (degrees)
            'pitch'        : float (degrees)
            'perclos'      : float (0-1)
            'status'       : string description
            'frame'        : annotated frame
        """
        self._update_fps()   # keep PERCLOS window duration accurate
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 0)

        driver_score = 0
        status_parts = []
        ear_val = ear_left = ear_right = ear_min = mar_val = yaw_val = pitch_val = 0.0

        # ── Get head pose (MediaPipe, works even without Dlib face) ──
        yaw_val, pitch_val = self.get_head_pose(frame)
        if yaw_val is None:
            yaw_val = pitch_val = 0.0

        # ── Dlib face + landmarks ────────────────────────────────────
        for face in faces:
            shape = self.predictor(gray, face)

            left_eye  = get_landmarks(shape, LEFT_EYE_IDX)
            right_eye = get_landmarks(shape, RIGHT_EYE_IDX)
            mouth     = get_landmarks(shape, MOUTH_IDX)

            ear_left  = eye_aspect_ratio(left_eye)
            ear_right = eye_aspect_ratio(right_eye)
            ear_val   = (ear_left + ear_right) / 2.0
            # Also track each eye — if both individually drop, it's more reliable
            ear_min   = min(ear_left, ear_right)
            mar_val = mouth_aspect_ratio(mouth)

            # Adaptive calibration
            self.calibrate_ear(ear_val)
            thresh = self.adaptive_ear_thresh if self.adaptive_ear_ready else EAR_THRESHOLD

            # PERCLOS buffer
            self.perclos_buffer.append(1 if ear_val < thresh else 0)
            perclos = self.get_perclos()

            # ── Drowsiness check ─────────────────────
            # Two signals trigger closed-eye:
            #   (a) average EAR below threshold  — standard
            #   (b) both eyes individually below threshold — higher confidence
            eyes_closed = (ear_val < thresh) or (ear_min < thresh * 0.90)

            # Allow up to 3 consecutive "open" frames inside a closure streak
            # before resetting — handles landmark jitter and lighting flickers.
            if eyes_closed:
                self.ear_counter += 1
                self._ear_open_streak = 0
            else:
                self._ear_open_streak = getattr(self, '_ear_open_streak', 0) + 1
                if self._ear_open_streak > 3:      # 3 open frames → genuine open
                    self.ear_counter = 0

            if self.ear_counter >= self.ear_alert_frames or perclos >= PERCLOS_THRESHOLD:
                driver_score = max(driver_score, 2)
                status_parts.append("DROWSY")
            elif self.ear_counter >= self.ear_warn_frames:
                driver_score = max(driver_score, 1)
                status_parts.append("Eyes closing")

            # ── Yawn check ───────────────────────────
            if mar_val > MAR_THRESHOLD:
                self.mar_counter += 1
            else:
                self.mar_counter = 0

            if self.mar_counter >= self.mar_frames:
                driver_score = max(driver_score, 1)
                status_parts.append("Yawning")

            # ── Draw landmarks ───────────────────────
            for (x, y) in np.vstack([left_eye, right_eye, mouth]):
                cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)

            # Draw face box
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            color = (0, 0, 255) if driver_score == 2 else \
                    (0, 165, 255) if driver_score == 1 else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            break   # only process first face

        # ── Head direction check ─────────────────────────────────────
        if abs(yaw_val) > YAW_THRESHOLD or abs(pitch_val) > PITCH_THRESHOLD:
            self.head_counter += 1
        else:
            self.head_counter = 0

        if self.head_counter >= self.head_alert_frames:
            driver_score = max(driver_score, 2)
            direction = ""
            if abs(yaw_val) > YAW_THRESHOLD:
                direction = "LEFT" if yaw_val < 0 else "RIGHT"
            elif abs(pitch_val) > PITCH_THRESHOLD:
                direction = "DOWN" if pitch_val > 0 else "UP"
            status_parts.append(f"Head turned {direction}")
        elif self.head_counter >= self.head_warn_frames:
            driver_score = max(driver_score, 1)
            status_parts.append("Head moving")

        # ── Overlay text on frame ────────────────────────────────────
        perclos_val = self.get_perclos()
        cv2.putText(frame, f"EAR L:{ear_left:.2f} R:{ear_right:.2f} avg:{ear_val:.2f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"MAR: {mar_val:.2f}", (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Yaw: {yaw_val:.1f} Pitch: {pitch_val:.1f}", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"PERCLOS: {perclos_val:.2f}", (10, 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        status_text = " | ".join(status_parts) if status_parts else "Alert"
        score_color = (0, 0, 255) if driver_score == 2 else \
                      (0, 165, 255) if driver_score == 1 else (0, 255, 0)
        cv2.putText(frame, f"Driver: {status_text}", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, score_color, 2)

        if not self.calibrated:
            cv2.putText(frame, "Calibrating... look straight ahead", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        else:
            cv2.putText(frame, "Press R to recalibrate head pose", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)

        return {
            "driver_score": driver_score,
            "ear":          ear_val,
            "ear_left":     ear_left,
            "ear_right":    ear_right,
            "ear_min":      ear_min,
            "mar":          mar_val,
            "yaw":          yaw_val,
            "pitch":        pitch_val,
            "perclos":      perclos_val,
            "status":       status_text,
            "frame":        frame
        }