# RoadWatch AI – Smart Road Safety Monitoring and Risk Analysis System

> **Academic & Safety Disclaimer**:  
> This software is an **experimental educational prototype**. Proximity-based risk alerts are **NOT** verified accident predictions. Measurements are calculated from 2D camera perspectives and normalized by pedestrian bounding box height (~1.7 m per unit) between ground contact points. All distance figures are relative engineering approximations intended solely for safety analytics and educational demonstrations.

---

## 1. Project Overview
**RoadWatch AI** is a lightweight, beginner-friendly computer vision and road safety risk analysis system built in Python. Designed for demonstration on standard consumer laptops with ~8 GB RAM, it ingests recorded traffic videos, runs a pretrained YOLO nano model on the CPU, detects and tracks six classes of road users, counts unique objects across frames, flags proximity-based risk events between pedestrians and vehicles, and archives all analytics to an SQLite database.

---

## 2. Key Features
- **Object Detection & Tracking**: Employs pretrained `yolov8n.pt` with built-in ByteTrack tracking to preserve object identities across frames.
- **Strict COCO Mapping**: Tracks six road categories: `Pedestrian` (COCO person), `Bicycle`, `Car`, `Motorcycle`, `Bus`, and `Truck`.
- **True Unique Object Counting**: Uses category-specific sets of confirmed tracking IDs to prevent repeated counting of stationary or slow-moving objects.
- **Perspective-Adaptive Proximity Risk Rules**:
  - Measures Euclidean distance between **ground contact points** (bottom-center of bounding boxes).
  - Normalizes distance by the pedestrian's box height (**"pedestrian heights" $\approx 1.7\text{ m}$**), making alerts adaptive across near and far camera zones.
  - Tiered risk classification: **High** ($\le 1.0$ ped heights), **Medium** ($\le 2.5$ ped heights), and **Low** ($\le 4.0$ ped heights).
  - **Closing Trajectory Requirement**: Low risk strictly requires the vehicle to be moving toward the pedestrian, eliminating false alarms on parallel overpasses.
  - **Parked / Stationary Vehicle Suppression**: Estimates vehicle speed from recent history; vehicles moving below the speed threshold (e.g. parked cars) are ignored.
  - **Rider Filtering**: Distinguishes mounted cyclists and motorcyclists from hazardous pedestrian-vehicle interactions to prevent false collision alerts.
  - **Cooldown De-duplication**: Suppresses repeated notifications for the same pair within $N$ frames unless severity escalates.
- **Interactive Streamlit Dashboard**:
  - Live processing progress bar and CPU FPS counter.
  - Real-time KPI metrics (`st.metric`).
  - Three Matplotlib charts: vehicle classification breakdown, traffic density over time, and risk distribution by severity.
  - HTML5 video playback with side-by-side keyframe previews and full MP4 video download.
  - Interactive risk events table with one-click CSV export.
  - Natural language summary generated exclusively from real processed metrics.
- **Historical Analysis Archive (SQLite)**:
  - Automatically initializes `database/roadwatch.db`.
  - Atomic transaction commits ensuring summary and risk event rows are saved together.
  - "Previous Records" tab for searching, reviewing, downloading CSVs, or deleting past runs.

---

## 3. Tech Stack
| Component | Library / Technology | Purpose |
| :--- | :--- | :--- |
| **Primary Language** | Python 3.9 – 3.13 | Complete application logic |
| **Object Detection** | Ultralytics YOLO (`yolov8n.pt`) | Pretrained lightweight neural network |
| **Computer Vision** | OpenCV (`opencv-python`) | Video decoding, resizing, drawing, encoding |
| **Object Tracking** | ByteTrack (`lap` / `scipy`) | Multi-object tracking across frames |
| **Web Interface** | Streamlit (`streamlit`) | Reactive web dashboard |
| **Data & Tabular** | Pandas (`pandas`) | Dataframes, aggregations, CSV generation |
| **Plotting** | Matplotlib (`matplotlib`) | Analytical charts |
| **Database** | SQLite3 (standard library) | Atomic persistence and historical queries |

---

## 4. Project Directory Structure
```text
RoadWatch-AI/
├── app.py                      # Streamlit UI (upload, controls, dashboard, history)
├── detector.py                 # Video reading, YOLO tracking, annotation, counting
├── risk_analysis.py            # Risk rules and risk event generation
├── database.py                 # SQLite connection, table creation, insert, query
├── requirements.txt            # Python dependencies
├── README.md                   # Setup, documentation, and concepts
├── PYTHON_CONCEPTS.md          # College curriculum concepts mapping
├── assets/
│   ├── sample_traffic.mp4      # Pre-installed sample traffic video
│   └── .gitkeep
├── database/
│   ├── roadwatch.db            # SQLite database (created automatically)
│   └── .gitkeep
└── tests/
    ├── __init__.py             # Test package marker
    └── test_risk_analysis.py   # 7 unit test suites for risk rule logic
```

---

## 5. Installation and Setup

### Prerequisites
- Python **3.9 to 3.13** installed on your system.

### Step 1: Open Terminal / PowerShell in Project Root
```bash
cd "d:\HACKATHON PROJECTS\RoadWatch AI"
```

### Step 2: Create and Activate Virtual Environment (Optional but Recommended)
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 6. How to Run

### Run the Web Dashboard
```bash
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Run Standalone Core Self-Tests from Terminal
- **Detector Core Test**:
  ```bash
  python detector.py
  ```
- **Database Persistence Test**:
  ```bash
  python database.py
  ```
- **Risk Analysis Unit Tests**:
  ```bash
  python tests/test_risk_analysis.py
  ```

---

## 7. How Proximity Risk Rules Work

### 1. Ground Contact Point Distance
Rather than measuring 2D bounding box centers (which introduce parallax distortion with elevated cameras and tall trucks), the system calculates Euclidean distance between the **bottom-center** of the pedestrian box `((px1 + px2)/2, py2)` and the **bottom-center** of the vehicle box `((vx1 + vx2)/2, vy2)`—the points where users touch the road plane.

### 2. Normalization by Pedestrian Height
The Euclidean pixel distance is divided by the pedestrian's box height `(py2 - py1)`. The unit is **"pedestrian heights"** ($\approx 1.7\text{ m}$ in the physical world):
$$\text{Distance (ped heights)} = \frac{\sqrt{(cx_{p} - cx_{v})^2 + (y2_p - y2_v)^2}}{\text{ped\_height}}$$

### 3. Configurable Severity Tiers
- **High Risk ($\le 1.0$ ped heights $\approx 1.7\text{ m}$)**: Critical proximity. Flags High if closing in; Medium if stationary/near.
- **Medium Risk ($\le 2.5$ ped heights $\approx 4.25\text{ m}$)**: Moderate proximity. Flags Medium if closing in; Low if holding path.
- **Low Risk ($\le 4.0$ ped heights $\approx 6.8\text{ m}$)**: Cautionary proximity. **Strictly requires the vehicle to be actively closing in toward the pedestrian**.

### 4. False-Alarm Filters
- **Parked / Stationary Vehicle Filter**: Vehicle displacement across recent frames is normalized by its width. Vehicles moving below `min_moving_speed` (default `0.020` width/frame) are identified as parked and ignored.
- **Rider Filter (Bicycles & Motorcycles)**: When a pedestrian's ground contact point lies inside a bicycle or motorcycle bounding box, or bounding box overlap exceeds 30%, the pair is classified as a rider and excluded from hazard alerts.
- **Cooldown De-duplication**: Once an alert is emitted for a pair, repeated alerts within `cooldown_frames` (default: 20) are suppressed unless severity escalates.

---

## 8. Configurable Settings (Sidebar Controls)
| Setting | Default | Range | Description |
| :--- | :--- | :--- | :--- |
| **Confidence Threshold** | `0.40` | 0.15 – 0.85 | Minimum confidence for YOLO detection. |
| **Frame Stride** | `2` | 1 – 6 | Processes every Nth frame to accelerate CPU FPS. |
| **Max Frames Cap** | `300` | 30 – 2000 | Caps total processed frames for responsive execution. |
| **High Risk Distance** | `1.0` | 0.5 – 2.0 | Distance threshold in pedestrian heights ($\approx 1.7\text{ m}$). |
| **Medium Risk Distance**| `2.5` | 1.5 – 4.0 | Distance threshold in pedestrian heights ($\approx 4.25\text{ m}$). |
| **Low Risk Distance** | `4.0` | 2.5 – 6.0 | Distance threshold in pedestrian heights ($\approx 6.8\text{ m}$). |
| **Min Vehicle Speed** | `0.020`| 0.005 – 0.060 | Threshold below which vehicles are marked parked. |
| **Alert Cooldown** | `20` | 5 – 60 | Cooldown in frames between repeated alerts. |

---

## 9. Limitations
1. **Fixed Camera Assumption**: All trajectory, speed, and proximity calculations assume a fixed, stationary camera mount. Camera motion (e.g. handheld panning, vibration, or in-vehicle dashcam motion) causes apparent background movement that can induce false speed estimates and false risk alerts.
2. **2D Perspective vs 3D Physical Space**: Distances are approximations based on bounding box scales. While pedestrian height normalization significantly reduces perspective distortion, steep camera pitch or extreme wide-angle lenses alter geometry.
3. **No Accident Prediction**: Proximity alerts highlight spatial-temporal close encounters. They do not account for driver intent, brake lights, road signals, or driver reaction times.
4. **Tracking ID Switches**: Fast occlusions, rapid illumination shifts, or overlapping road users can occasionally cause the tracker to assign a new ID to a previously seen object.

---

## 10. Troubleshooting

### 1. Missing OpenH264 on Windows
- *Symptom*: Terminal prints `Failed to load OpenH264 library...`.
- *Solution*: RoadWatch AI automatically catches this condition and falls back cleanly to the built-in `mp4v` codec. If your browser does not render MP4 files encoded with MPEG-4 in the HTML5 player, use the **"Download Processed Video"** button or view the **Sampled Keyframe Previews** rendered directly in the dashboard.

### 2. Model Download on First Run
- *Symptom*: Delay or connection error when starting for the first time.
- *Solution*: YOLOv8n downloads a lightweight 6.2 MB weights file once on first execution. Ensure your computer has an active internet connection when launching the first time.

### 3. CPU Speed Optimization
- *Symptom*: Low FPS during video processing.
- *Solution*: Set **Frame Stride** to `2` or `3` in the sidebar and ensure **Max Frames Cap** is set to `300` frames (~25 seconds of video). This provides smooth, real-time results on standard laptops.

---

## 11. Future Enhancements
- **Live RTSP / CCTV Streaming**: Ingestion of live IP camera feeds with frame-buffer dropping.
- **Blind-Corner & Intersection Monitoring**: Virtual tripwire zones and entry trajectory prediction.
- **Calibrated 3D Bird's-Eye Perspective Mapping**: Homography matrix calibration using four road anchor points to calculate actual distances in centimeters.
- **Hardware Integration (ESP32 / LEDs)**: Transmitting high-risk warnings over MQTT or serial to roadside warning signs and warning lights.
- **GPS Telemetry Integration**: Associating detected incidents with geographic coordinates for city road safety heatmaps.

---

## 12. Python Concepts College Report Appendix
A detailed curriculum mapping connecting every Python concept (OOP, data structures, exception handling, parameterized SQL, file handling) to its exact file and line is provided in [`PYTHON_CONCEPTS.md`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/PYTHON_CONCEPTS.md).
