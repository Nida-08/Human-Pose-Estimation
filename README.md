
# Human Pose Estimation

## About the Project
Human Pose Estimation is a Python-based computer vision project that detects and tracks human body posture using MediaPipe Pose Landmarker and OpenCV.

It identifies important body landmarks and displays a connected skeleton over the live webcam feed.

## Features
- Real-time human pose detection.
- Detection of body landmarks such as shoulders, elbows, wrists, hips and knees.
- Skeleton visualization.
- Tracking of body movements across video frames.
- Calculation of selected elbow and knee joint angles.

## Technologies Used
- Python
- MediaPipe
- OpenCV
- NumPy

## Project Structure
```text
Human-Pose-Estimation/
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR-USERNAME/Human-Pose-Estimation.git
   ```

2. Open the project folder:
   ```bash
   cd Human-Pose-Estimation
   ```

3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

Run the following command:

```bash
python main.py
```

The webcam will open and detect body landmarks. Press **Q** to close the application.

The pose detection model is downloaded automatically when the program runs for the first time.

## Learning Outcomes
- Understanding human pose estimation.
- Working with computer vision libraries.
- Detecting and tracking body landmarks.
- Understanding joint angle calculations.
- Visualizing real-time video processing.

## Author
Created as a Python Computer Vision project.
