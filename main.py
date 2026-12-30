
import cv2
import mediapipe as mp
import numpy as np
import math
import time
import urllib.request
import os

MODEL_PATH = "pose_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading pose detection model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

connections = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - \
              math.atan2(a[1] - b[1], a[0] - b[0])

    angle = abs(radians * 180.0 / math.pi)

    if angle > 180:
        angle = 360 - angle

    return round(angle, 1)


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    start_time = time.monotonic()
    previous_timestamp = -1

    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = cap.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = int((time.monotonic() - start_time) * 1000)
            timestamp = max(timestamp, previous_timestamp + 1)
            previous_timestamp = timestamp

            result = landmarker.detect_for_video(mp_image, timestamp)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                points = []

                for landmark in landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    points.append((x, y))

                    if landmark.visibility > 0.5:
                        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                for connection in connections:
                    start_idx = connection.start
                    end_idx = connection.end

                    if (landmarks[start_idx].visibility > 0.5 and
                            landmarks[end_idx].visibility > 0.5):
                        cv2.line(
                            frame,
                            points[start_idx],
                            points[end_idx],
                            (255, 255, 0),
                            2
                        )

                # Calculate selected joint angles
                joint_angles = [
                    ("Left Elbow", 11, 13, 15),
                    ("Right Elbow", 12, 14, 16),
                    ("Left Knee", 23, 25, 27),
                    ("Right Knee", 24, 26, 28)
                ]

                y_position = 30

                for name, a, b, c in joint_angles:
                    if all(landmarks[i].visibility > 0.5
                           for i in (a, b, c)):
                        angle = calculate_angle(
                            points[a], points[b], points[c]
                        )
                        cv2.putText(
                            frame,
                            f"{name}: {angle} degrees",
                            (10, y_position),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2
                        )
                        y_position += 25

            cv2.putText(
                frame,
                "Human Pose Estimation - Press Q to Quit",
                (10, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Human Pose Estimation", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
