import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# =========================
# CONFIG
# =========================
VIDEO_PATHS = [
    "traffic1.mp4",
    "traffic2_fixed.mp4",
    "traffic3.mp4"
]

model = YOLO("yolov8n.pt")

trackers = [DeepSort(max_age=30) for _ in VIDEO_PATHS]
caps = [cv2.VideoCapture(p) for p in VIDEO_PATHS]

current_cam = 0

cv2.namedWindow("AI Traffic System", cv2.WINDOW_NORMAL)

# PERFORMANCE
frame_count = 0
DETECTION_INTERVAL = 1   # 🔥 better tracking

last_detections = [[] for _ in VIDEO_PATHS]

# TRACK DATA
prev_positions = [{} for _ in VIDEO_PATHS]
speed_history = [{} for _ in VIDEO_PATHS]

# =========================
# FUNCTIONS
# =========================
def get_lane_status(count):
    if count <= 2:
        return "FREE", (0,255,0)
    elif count <= 5:
        return "NORMAL", (0,255,255)
    else:
        return "BUSY", (0,0,255)

# =========================
# MAIN LOOP
# =========================
while True:

    ret, frame = caps[current_cam].read()

    if not ret or frame is None:
        current_cam = (current_cam + 1) % len(caps)
        continue

    frame = cv2.resize(frame, (1280, 720))
    overlay = frame.copy()

    h, w, _ = frame.shape
    CENTER_X = int(w * 0.6)

    frame_count += 1

    # =========================
    # DETECTION
    # =========================
    if frame_count % DETECTION_INTERVAL == 0:
        results = model(frame, imgsz=416, conf=0.4, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])

                if cls in [2,3,5,7]:
                    detections.append(([x1,y1,x2-x1,y2-y1],1.0,cls))

        last_detections[current_cam] = detections

    # =========================
    # TRACKING
    # =========================
    tracks = trackers[current_cam].update_tracks(
        last_detections[current_cam],
        frame=frame
    )
    
    l_count, r_count = 0, 0

    for track in tracks:
        if not track.is_confirmed():
            continue

        t_id = track.track_id
        x1,y1,x2,y2 = map(int, track.to_ltrb())

        cx = (x1+x2)//2
        cy = (y1+y2)//2

        # =========================
        # 🔥 IGNORE FAR OBJECTS (KEY FIX)
        # =========================
        if cy < 200:
            continue

        # lane count
        if cx < CENTER_X:
            l_count += 1
        else:
            r_count += 1

        # =========================
        # SPEED CALCULATION (IMPROVED)
        # =========================
        if t_id not in prev_positions[current_cam]:
            prev_positions[current_cam][t_id] = (cx, cy)
            speed_history[current_cam][t_id] = []

        px, py = prev_positions[current_cam][t_id]

        dist = np.hypot(cx - px, cy - py)

        # 🔥 adaptive scaling
        speed = dist * 5.0

        speed_history[current_cam][t_id].append(speed)

        if len(speed_history[current_cam][t_id]) > 5:
            speed_history[current_cam][t_id].pop(0)

        avg_speed = int(np.mean(speed_history[current_cam][t_id]))

        prev_positions[current_cam][t_id] = (cx, cy)

        # =========================
        # STATE (IMPROVED)
        # =========================
        if avg_speed < 6:
            state = "STOP"
            color = (0,0,255)
        elif avg_speed < 15:
            state = "SLOW"
            color = (0,165,255)
        else:
            state = "MOVING"
            color = (0,255,0)

        label = f"ID:{t_id} | {state} | {avg_speed} km/h"

        (tw, th), _ = cv2.getTextSize(label,
                                      cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)

        cv2.rectangle(frame, (x1, y1-30), (x1+tw+10, y1), color, -1)
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

        cv2.putText(frame, label,
                    (x1+5, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255,255,255),2)

    # =========================
    # DASHBOARD
    # =========================
    cv2.line(frame,(CENTER_X,0),(CENTER_X,h),(0,255,255),2)

    cv2.rectangle(overlay,(0,0),(w,80),(20,20,20),-1)

    l_status,l_col = get_lane_status(l_count)
    r_status,r_col = get_lane_status(r_count)

    cv2.putText(frame,f"L1: {l_status} ({l_count})",
                (20,50),0,1,l_col,2)

    cv2.putText(frame,f"L2: {r_status} ({r_count})",
                (w-300,50),0,1,r_col,2)

    cv2.putText(frame, f"CAM {current_cam+1}",
                (w//2 - 60, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255,255,255), 2)

    cv2.addWeighted(overlay,0.4,frame,0.6,0,frame)

    cv2.imshow("AI Traffic System", frame)

    # =========================
    # CONTROLS
    # =========================
    key = cv2.waitKey(1) & 0xFF

    if key == ord('1'):
        current_cam = 0
    elif key == ord('2'):
        current_cam = 1
    elif key == ord('3'):
        current_cam = 2
    elif key == 27:
        break

# =========================
# CLEANUP
# =========================
for cap in caps:
    cap.release()

cv2.destroyAllWindows()
