# RoadWatch AI – Python Concepts Mapping Cheat Sheet

This cheat sheet documents how every fundamental and intermediate Python concept required by the project specification is naturally implemented across the RoadWatch AI codebase. Each concept is mapped to the exact file, class/function, and line range.

---

## 1. Variables and Data Types
- **Integers (`int`)**: Frame numbers, bounding box pixel coordinates, object tracking IDs.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L18-L26) (`Detection.track_id`, `bbox`), [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L60-L72).
- **Floating-Point Numbers (`float`)**: Detection confidence scores, processing FPS, normalized pedestrian-height distance metrics.
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L38) (`RiskEvent.distance_metric`), [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L112-L120).
- **Strings (`str`)**: COCO class labels, severity levels (`"Low"`, `"Medium"`, `"High"`), parameterized SQL statements.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L29-L36), [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L37).
- **Tuples (`tuple`)**: Immutable coordinate definitions for bounding boxes `(x1, y1, x2, y2)` and ground centers `(cx, cy)`.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L25-L26).
- **Booleans (`bool`)**: Convergence status flags (`closing_in`), rider detection flag (`is_rider`).
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L170-L195).

---

## 2. Operators
- **Arithmetic Operators (`+`, `-`, `*`, `/`, `//`, `**`)**: Frame aspect ratio resizing, Euclidean ground distance $\sqrt{dx^2 + dy^2}$, pedestrian height normalization.
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L115-L128) (`calculate_normalized_distance`).
- **Comparison Operators (`<`, `<=`, `>`, `>=`, `==`, `!=`)**: Risk threshold classification, cooldown validation, frame limit checks.
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L250-L280) (`evaluate_pair_risk`).
- **Logical Operators (`and`, `or`, `not`)**: Multi-condition risk checks (e.g., proximity <= threshold AND vehicle closing in).
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L175-L185), [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L340-L345).
- **Membership Operators (`in`, `not in`)**: Filtering detections into `PEDESTRIAN_CLASSES` vs `VEHICLE_CLASSES`.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L281-L283), [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L365-L370).

---

## 3. Conditionals (`if`, `elif`, `else`)
- **Tiered Risk Evaluation**: Evaluating spatial distance into High, Medium, or Low severity tiers with approach velocity requirements.
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L250-L285) (`evaluate_pair_risk`).
- **Codec & Backend Fallback**: Testing H.264 (`avc1`) writer initialization and falling back to `mp4v`.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L137-L153) (`create_video_writer`).
- **Streamlit Dynamic UI**: Rendering result cards only when analysis data exists in session state.
  - *Location*: [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L440-L465).

---

## 4. Loops (`for`, `while`)
- **`while` Loop**: Continuous ingestion of video frames from OpenCV capture stream until EOF or frame limit.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L360-L375) (`VideoDetector.process_video`).
- **`for` Loops & Nested Iteration**: Iterating across detected bounding boxes and computing pairwise risk between every pedestrian and vehicle in the scene.
  - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L360-L390) (`analyze_frame`).

---

## 5. Functions and Type Hints
- **Strongly Typed Function Signatures**: Clear input and return annotations using `typing` primitives (`Optional`, `Callable`, `list`, `dict`, `tuple`).
  - *Location*: Throughout [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L99-L130), [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L85-L105), [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L100-L115).
- **Callback Functions**: Higher-order progress callback passing current frame, total frames, and live FPS from detection worker to Streamlit UI.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L445-L450), [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L370-L380).

---

## 6. Lists and Dictionaries
- **Dictionaries**: Mapping COCO class IDs to human names, mapping categories to BGR colors, and storing configurable threshold parameters.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L23-L52), [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L65-L75).
- **Sets (`set`)**: Storing seen unique tracking IDs per category to prevent duplicate counts across frames.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L345-L350), [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L400-L405).
- **List & Dictionary Comprehensions**: Constructing batch database insert tuples and filtering object classes.
  - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L160-L175), [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L460-L470).

---

## 7. Object-Oriented Programming (OOP)
- **Dataclasses (`@dataclass`)**:
  - `Detection`: Holds track ID, class name, confidence, box coordinates, and center.
    - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L18-L26).
  - `RiskEvent`: Holds frame index, timestamp, interacting IDs, risk level, distance, and assessment reason.
    - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L30-L41).
- **Classes & Encapsulation**:
  - `VideoDetector`: Encapsulates YOLO model loading, frame resizing, bounding box rendering, and tracking.
    - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L60-L485).
  - `RiskAnalyzer`: Encapsulates spatial distance math, trajectory history, cooldown states, and threshold rules.
    - *Location*: [`risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/risk_analysis.py#L44-L440).
  - `DatabaseManager`: Encapsulates SQLite schema creation, connection handling, and CRUD queries.
    - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L22-L270).

---

## 8. File Handling
- **Pathlib Object-Oriented Paths (`Path`)**: Cross-platform path resolution without hardcoded Windows/Linux slashes.
  - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L18-L35), [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L330-L335).
- **Temporary File Lifecycle (`tempfile`)**: Safely staging uploaded video streams and guaranteeing file deletion via `try...finally`.
  - *Location*: [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L330-L345), [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L425-L435).
- **Binary Stream Processing**: Reading generated MP4 and CSV bytes for Streamlit browser downloads.
  - *Location*: [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L470-L485), [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L540-L550).

---

## 9. Exception Handling (`try`, `except`, `finally`)
- **Missing Weights / Network Safeguard**: Informing user if weights are missing and internet is needed.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L88-L96).
- **Resource Cleanup in `finally`**: Guaranteeing `cap.release()` and `writer.release()` execute even if processing is interrupted.
  - *Location*: [`detector.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/detector.py#L450-L455).
- **Database Connection Cleanup**: Always closing SQLite connections in `finally` blocks to prevent Windows file locking.
  - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L95-L100), [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L190-L195).
- **UI Error Boundary**: Catching processing exceptions, logging tracebacks to console, and presenting friendly `st.error` messages to users.
  - *Location*: [`app.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/app.py#L420-L435).

---

## 10. Modules and Packages
- **Modular Architecture**: Clean separation into `detector.py`, `risk_analysis.py`, `database.py`, and `app.py`.
- **Test Suite Package**: Initialized via [`tests/__init__.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/tests/__init__.py) with dedicated unit testing in [`tests/test_risk_analysis.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/tests/test_risk_analysis.py).

---

## 11. Database Connectivity (`sqlite3`)
- **Schema Design & Foreign Keys**: Relational tables (`analyses` and `risk_events`) with `ON DELETE CASCADE`.
  - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L55-L95).
- **Atomic Transactions**: Context manager `with conn:` committing or rolling back analysis and all risk event rows together.
  - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L125-L185).
- **Security & Parameterization**: Using SQL placeholders (`?`) exclusively to prevent SQL injection.
  - *Location*: [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L135-L155), [`database.py`](file:///d:/HACKATHON%20PROJECTS/RoadWatch%20AI/database.py#L230-L245).

---

## 12. External Libraries
- **OpenCV (`cv2`)**: Frame decoding, drawing bounding boxes, text overlays, and video writing.
- **Ultralytics YOLO (`ultralytics`)**: Deep learning nano model inference and ByteTrack object tracking.
- **Streamlit (`streamlit`)**: Reactive web interface, caching (`@st.cache_resource`), session state management.
- **Pandas (`pandas`)**: Tabular data manipulation and CSV generation.
- **Matplotlib (`matplotlib`)**: Plotting vehicle breakdown, traffic density, and risk distribution charts.
- **SciPy (`scipy`)**: Linear sum assignment optimization backend for tracking.
