import cv2

cap = cv2.VideoCapture("traffic2.mp4")

if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("traffic2_fixed.mp4", fourcc, 30, (1280, 720))

while True:
    ret, frame = cap.read()

    if not ret:
        print("✅ Done converting")
        break

    frame = cv2.resize(frame, (1280, 720))
    out.write(frame)

cap.release()
out.release()