import cv2
import time

from new_road_monitor import RoadMonitor
from config import YOLO_MODEL_PATH

# ─────────────────────────────────────────────
# INIT ROAD MONITOR
# ─────────────────────────────────────────────
monitor = RoadMonitor(model_path=YOLO_MODEL_PATH)

# Open camera (or video)
cap = cv2.VideoCapture("drivevideo.mp4")   # change if needed
if not cap.isOpened():
    print("[ERROR] Cannot open camera")
    exit()

print("\n=== ROAD TEST STARTED ===")
print("Press 'q' to quit\n")

prev_time = time.time()

# ─────────────────────────────────────────────
# LOOP
# ─────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Process frame
    result = monitor.process(frame)

    # 📊 DEBUG OUTPUT
    print(
        f"Score: {result['road_score']} | "
        f"Objects: {len(result['detections'])} | "
        f"Status: {result['status']}"
    )

    # Show frame
    cv2.imshow("Road Test", result["frame"])

    # FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    print(f"FPS: {fps:.1f}")
    print("-" * 50)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("=== TEST ENDED ===")