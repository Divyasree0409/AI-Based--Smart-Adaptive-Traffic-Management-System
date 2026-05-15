from ultralytics import YOLO
import cv2
from collections import deque

# Load AI model
model = YOLO("yolov8n.pt")

# Replace with your phone camera URL
url = "http://172.20.2.8:8080/video"

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("ERROR: Cannot connect to phone camera")
    exit()

print("Phone CCTV connected successfully")

# Store previous vehicle counts for prediction
vehicle_history = deque(maxlen=20)

manual_emergency = False

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot read frame")
        break

    frame = cv2.resize(frame, (1000, 650))
    height, width, _ = frame.shape

    mid_x = width // 2
    mid_y = height // 2

    lane_counts = {
        "Lane A": 0,
        "Lane B": 0,
        "Lane C": 0,
        "Lane D": 0
    }

    vehicle_types = {
        "Car": 0,
        "Bike": 0,
        "Bus": 0,
        "Truck": 0
    }

    ambulance_detected = manual_emergency

    # Draw lane lines
    cv2.line(frame, (mid_x, 0), (mid_x, height), (255, 255, 255), 2)
    cv2.line(frame, (0, mid_y), (width, mid_y), (255, 255, 255), 2)

    results = model(frame, verbose=False)

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if conf < 0.40:
                continue

            # YOLO classes
            # 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
            if cls not in [2, 3, 5, 7]:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            if center_x < mid_x and center_y < mid_y:
                lane = "Lane A"
            elif center_x >= mid_x and center_y < mid_y:
                lane = "Lane B"
            elif center_x < mid_x and center_y >= mid_y:
                lane = "Lane C"
            else:
                lane = "Lane D"

            lane_counts[lane] += 1

            if cls == 2:
                label = "Car"
                vehicle_types["Car"] += 1
            elif cls == 3:
                label = "Bike"
                vehicle_types["Bike"] += 1
            elif cls == 5:
                label = "Bus"
                vehicle_types["Bus"] += 1

                # Prototype emergency simulation
                ambulance_detected = True
            else:
                label = "Truck"
                vehicle_types["Truck"] += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    total_vehicles = sum(lane_counts.values())
    vehicle_history.append(total_vehicles)

    priority_lane = max(lane_counts, key=lane_counts.get)

    # Traffic prediction
    if len(vehicle_history) >= 5:
        if vehicle_history[-1] > vehicle_history[0]:
            prediction = "Traffic Increasing"
        elif vehicle_history[-1] < vehicle_history[0]:
            prediction = "Traffic Reducing"
        else:
            prediction = "Traffic Stable"
    else:
        prediction = "Analyzing"

    # Signal logic
    if ambulance_detected:
        signal = "EMERGENCY GREEN"
        active_lane = "Green Corridor"
    else:
        active_lane = priority_lane

        if lane_counts[priority_lane] >= 5:
            signal = "GREEN"
        elif lane_counts[priority_lane] >= 2:
            signal = "YELLOW"
        else:
            signal = "RED"

    # Congestion heatmap overlay
    overlay = frame.copy()

    lane_positions = {
        "Lane A": (0, 0, mid_x, mid_y),
        "Lane B": (mid_x, 0, width, mid_y),
        "Lane C": (0, mid_y, mid_x, height),
        "Lane D": (mid_x, mid_y, width, height)
    }

    for lane, count in lane_counts.items():
        x1, y1, x2, y2 = lane_positions[lane]

        if count >= 5:
            color = (0, 0, 255)       # heavy traffic
        elif count >= 2:
            color = (0, 255, 255)     # medium traffic
        else:
            color = (0, 255, 0)       # low traffic

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)

    # Dashboard panel
    cv2.rectangle(frame, (10, 10), (455, 260), (0, 0, 0), -1)

    cv2.putText(frame, "ADVANCED SMART TRAFFIC AI", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.putText(frame, f"Total Vehicles: {total_vehicles}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Signal: {signal}", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"Priority Lane: {active_lane}", (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Prediction: {prediction}", (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame,
                f"A:{lane_counts['Lane A']} B:{lane_counts['Lane B']} C:{lane_counts['Lane C']} D:{lane_counts['Lane D']}",
                (20, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame,
                f"Car:{vehicle_types['Car']} Bike:{vehicle_types['Bike']} Bus:{vehicle_types['Bus']} Truck:{vehicle_types['Truck']}",
                (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(frame, "Press E = Emergency | Press Q = Quit", (20, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Traffic light box
    cv2.rectangle(frame, (900, 20), (980, 175), (40, 40, 40), -1)

    red = (80, 80, 80)
    yellow = (80, 80, 80)
    green = (80, 80, 80)

    if signal == "RED":
        red = (0, 0, 255)
    elif signal == "YELLOW":
        yellow = (0, 255, 255)
    else:
        green = (0, 255, 0)

    cv2.circle(frame, (940, 55), 20, red, -1)
    cv2.circle(frame, (940, 100), 20, yellow, -1)
    cv2.circle(frame, (940, 145), 20, green, -1)

    # Green corridor map
    if ambulance_detected:
        cv2.rectangle(frame, (610, 440), (980, 630), (0, 0, 0), -1)
        cv2.putText(frame, "GREEN CORRIDOR MAP", (640, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.circle(frame, (680, 540), 25, (0, 255, 0), -1)
        cv2.circle(frame, (790, 540), 25, (0, 255, 0), -1)
        cv2.circle(frame, (900, 540), 25, (0, 255, 0), -1)

        cv2.line(frame, (705, 540), (765, 540), (255, 255, 255), 3)
        cv2.line(frame, (815, 540), (875, 540), (255, 255, 255), 3)

        cv2.putText(frame, "A", (672, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(frame, "B", (782, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(frame, "C", (892, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        cv2.putText(frame, "Emergency Route Activated", (650, 600),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Advanced Smart Traffic AI System", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('e'):
        manual_emergency = not manual_emergency

cap.release()
cv2.destroyAllWindows()