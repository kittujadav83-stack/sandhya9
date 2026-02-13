import cv2
import csv
import os
from datetime import datetime
from ultralytics import YOLO
from collections import Counter

# 1. Load the YOLO model
# It will download the file automatically on the first run
model = YOLO('yolov8n.pt')



def start_detection():
    # 0 is the default webcam
    cap = cv2.VideoCapture(0)
    csv_file = "detections_log.csv"

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("--- System Started ---")
    print("Press 'q' to stop and save.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 2. Run Object Detection (verbose=False keeps the console clean)
        results = model(frame, verbose=False)

        found_objects = []
        # annotated_frame needs to be initialized in case no objects are found
        annotated_frame = frame.copy()

        for r in results:
            annotated_frame = r.plot()  # Draws boxes and labels
            for box in r.boxes:
                # Get the name of the object detected
                name = model.names[int(box.cls[0])]
                found_objects.append(name)

        # 3. Save to CSV (Timestamp, Name, Count)
        if found_objects:
            counts = Counter(found_objects)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Check if file exists to add header
            file_exists = os.path.isfile(csv_file)
            with open(csv_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['Timestamp', 'Object Name', 'Count'])

                for obj_name, count in counts.items():
                    writer.writerow([now, obj_name, count])

            # Print feedback to console
            print(f"Logged {now}: {dict(counts)}")

        # 4. Show the Live Video
        cv2.imshow("YOLO Object Detection", annotated_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("--- System Stopped ---")


if __name__ == "__main__":
    start_detection()