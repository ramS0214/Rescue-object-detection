import os
from ultralytics import YOLO
import cv2

# Fix path
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load model
model = YOLO("best.pt")
class_names = model.names

cap = cv2.VideoCapture(0)

drowning_counter = 0
no_detection_counter = 0

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.2)
    result = results[0]

    drowning_detected = False

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])

        label = f"{class_names[cls]} {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if str(class_names[cls]).lower() == "drowning":
            drowning_detected = True

    # 🔴 Drowning logic (priority)
    if drowning_detected:
        drowning_counter += 1
        no_detection_counter = 0
    else:
        drowning_counter = 0
        no_detection_counter += 1

    # 🚨 Show drowning alert (strong priority)
    if drowning_counter >= 2:
        cv2.putText(frame, "⚠️ DROWNING ALERT!", (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # 🟢 Show swimming only when no detection for some time
    if no_detection_counter >= 10:
        cv2.putText(frame, "SWIMMING", (50, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    cv2.imshow("Balanced Detection Demo", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()