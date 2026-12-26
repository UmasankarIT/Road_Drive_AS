"""
Alert System
============
Manages audio + visual alerts based on combined risk score.

Severity levels:
  0 = no alert
  1 = mild     → soft beep + "Stay alert"
  2 = warning  → repeated beep + specific message
  3 = critical → continuous alarm + "DANGER! Wake up!"

Uses pyttsx3 for voice alerts (offline, no internet needed).
Falls back to beep via winsound (Windows) or print (any OS).
"""

import threading
import time
import queue
import platform

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("[AlertSystem] pyttsx3 not found — voice alerts disabled. Run: pip install pyttsx3")

try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    PYGAME_AVAILABLE = True
except Exception:
    PYGAME_AVAILABLE = False

import numpy as np

# ─────────────────────────────────────────────
# BEEP GENERATOR (no external file needed)
# ─────────────────────────────────────────────

def generate_beep(frequency=880, duration_ms=300, volume=0.7):
    if not PYGAME_AVAILABLE:
        return
    sample_rate = 44100
    n_samples   = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, False)
    mono = (np.sin(2 * np.pi * frequency * t) * volume * 32767).astype(np.int16)
    wave = np.column_stack([mono, mono])  # make it stereo (2D)
    sound = pygame.sndarray.make_sound(wave)
    sound.play()

# ─────────────────────────────────────────────
# ALERT MESSAGES per situation
# ─────────────────────────────────────────────
ALERT_MESSAGES = {
    "drowsy":         "Wake up! You are drowsy.",
    "yawning":        "You are yawning. Take a break.",
    "head_turned":    "Keep your eyes on the road.",
    "pothole":        "Pothole ahead! Slow down.",
    "obstacle":       "Obstacle on road! Brake now.",
    "lane_departure": "Lane departure detected.",
    "combined":       "DANGER! Hazard ahead and driver drowsy!",
    "mild":           "Stay alert.",
}

# ─────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────

class AlertSystem:
    def __init__(self):
        self.alert_queue  = queue.Queue()
        self.last_alert   = {}       # message -> last time spoken
        self.cooldown_sec = {
            0: 999,    # no repeat
            1: 8.0,    # mild: repeat every 8s
            2: 5.0,    # warning: every 5s
            3: 3.0,    # critical: every 3s
        }
        self.current_severity = 0
        self.running = True

        # Init TTS engine in background thread
        if TTS_AVAILABLE:
            self._tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
            self._tts_thread.start()
        print("[AlertSystem] Ready.")

    def _tts_worker(self):
        """Background thread that speaks queued messages."""
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.setProperty("volume", 1.0)
        # Pick a clear voice if available
        voices = engine.getProperty("voices")
        if voices:
            engine.setProperty("voice", voices[0].id)

        while self.running:
            try:
                message = self.alert_queue.get(timeout=0.5)
                engine.say(message)
                engine.runAndWait()
            except queue.Empty:
                pass
            except Exception as e:
                print(f"[AlertSystem] TTS error: {e}")

    def _speak(self, message):
        """Queue a message for speaking (non-blocking)."""
        if TTS_AVAILABLE:
            # Clear old messages if queue is backed up
            while not self.alert_queue.empty():
                try:
                    self.alert_queue.get_nowait()
                except queue.Empty:
                    break
            self.alert_queue.put(message)
        else:
            print(f"[ALERT] {message}")

    def _can_alert(self, key, severity):
        """Respect cooldown — don't spam the same alert."""
        now = time.time()
        last = self.last_alert.get(key, 0)
        cooldown = self.cooldown_sec.get(severity, 5.0)
        if now - last >= cooldown:
            self.last_alert[key] = now
            return True
        return False

    def trigger(self, driver_score, road_score, driver_status, road_status):
        """
        Main method — call every frame with the two scores.
        Uses the same context-aware fusion logic as main.py so the
        audio severity always matches the displayed combined score.
        """
        # Mirror compute_fusion() from main.py exactly
        if driver_score == 2 and road_score == 2:
            combined = 4
        elif driver_score == 2 and road_score >= 1:
            combined = 3
        elif road_score == 2 and driver_score >= 1:
            combined = 3
        elif driver_score == 2 or road_score == 2:
            combined = 2
        elif driver_score == 1 and road_score == 1:
            combined = 2
        elif driver_score == 1 or road_score == 1:
            combined = 1
        else:
            combined = 0

        self.current_severity = combined

        # ── Score 4 or 3 (both critical, or one critical + other danger) ──
        if combined >= 3:
            if self._can_alert("combined", 3):
                generate_beep(frequency=1200, duration_ms=200)
                time.sleep(0.1)
                generate_beep(frequency=1200, duration_ms=200)
                self._speak(ALERT_MESSAGES["combined"])

        # ── Score 2 ───────────────────────────────────────────────────
        elif combined == 2:
            # Determine best specific message
            if driver_score == 2 and road_score == 2:
                msg_key = "combined"
            elif driver_score == 2:
                if "DROWSY" in driver_status.upper():
                    msg_key = "drowsy"
                else:
                    msg_key = "head_turned"
            else:
                if "POTHOLE" in road_status.upper():
                    msg_key = "pothole"
                else:
                    msg_key = "obstacle"

            if self._can_alert(msg_key, 2):
                generate_beep(frequency=1000, duration_ms=400)
                self._speak(ALERT_MESSAGES[msg_key])

        # ── Score 1 ───────────────────────────────────────────────────
        elif combined == 1:
            if "yawn" in driver_status.lower():
                msg_key = "yawning"
            elif "lane" in road_status.lower():
                msg_key = "lane_departure"
            else:
                msg_key = "mild"

            if self._can_alert(msg_key, 1):
                generate_beep(frequency=700, duration_ms=250)
                self._speak(ALERT_MESSAGES[msg_key])

        return combined

    def stop(self):
        self.running = False