import cv2
import csv
from datetime import datetime
from ultralytics import YOLO
from collections import Counter

# Load YOLO model
model = YOLO('yolov8n.pt')

def start_detection():
    cap = cv2.VideoCapture(0)
    csv_file = "structured_output.csv"

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("--- System Started ---")
    print("Press 'q' to stop and save.")

    total_counts = Counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        annotated_frame = frame.copy()

        for r in results:
            annotated_frame = r.plot()
            for box in r.boxes:
                name = model.names[int(box.cls[0])]
                total_counts[name] += 1

        cv2.imshow("YOLO Object Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save in ONE structured format
    if total_counts:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)

            # Write timestamp first
            writer.writerow(["Timestamp", now])
            writer.writerow([])

            # Write object summary
            writer.writerow(["Object Name", "Total Count"])

            for obj, count in total_counts.items():
                writer.writerow([obj, count])

        print("Structured CSV saved successfully.")
    else:
        print("No objects detected.")

    print("--- System Stopped ---")

if __name__ == "__main__":
    start_detection()
