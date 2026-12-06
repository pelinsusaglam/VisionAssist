# VisionAssist

**Real-Time Audio Navigation for the Visually Impaired**

VisionAssist is a computer-vision navigation assistant built with [YOLOv8](https://github.com/ultralytics/ultralytics), OpenCV, and offline text-to-speech (`pyttsx3`). It detects and tracks pedestrians, vehicles, and traffic cues in video feeds or live cameras, evaluates their positions against nested polygonal danger zones, and delivers non-blocking voice alerts when obstacles enter the user's path.

---

## Key Features

- **Real-Time Object Detection & Multi-Object Tracking**: Uses `yolov8n.pt` (`model.track(..., persist=True)`) to detect and assign persistent tracking IDs across frames.
- **Dual-Zone Polygonal Monitoring**: Evaluates tracked objects against two nested Region of Interest (ROI) zones:
  - **Outer Zone (Green)**: Early warning perimeter for approaching obstacles.
  - **Inner Zone (Red)**: Close-range critical perimeter ahead of the user.
- **Automatic Resolution Scaling**: Scales the reference `1280x720` ROI polygons proportionally to any input video or webcam resolution.
- **Non-Blocking Voice Alerts**: Runs `pyttsx3` in a background worker thread with a latest-message queue so speech synthesis never freezes the video stream.
- **State-Aware Alert Deduplication**: Announces the closest tracked object inside each zone once upon entry and resets automatically when that tracked object exits the zone or leaves the frame.
- **Helper Tooling**: Includes utilities for interactive ROI polygon selection (`roi_selection.py`), video trimming/resizing (`resize.py`), and safe dataset label renaming (`rename.py`).

---

## Project Structure

```text
VisionAssist/
├── main.py             # Core YOLOv8 tracking, dual-zone ROI evaluation, and TTS alerts
├── roi_selection.py    # Interactive OpenCV tool to pick polygon coordinates on video/camera
├── resize.py           # Video trimming and resizing preprocessing utility
├── rename.py           # Collision-safe sequential dataset file renamer
├── coco-classes.txt    # COCO class ID-to-name mapping (80 classes)
├── yolov8n.pt          # Pre-trained YOLOv8 Nano weights
├── requirements.txt    # Python dependencies
└── README.md
```

---

## Monitored Object Classes

By default, `main.py` filters detections to navigation-relevant COCO classes defined in `TARGET_CLASS_IDS`:

| Class ID | Label |
| :--- | :--- |
| `0` | `person` |
| `1` | `bicycle` |
| `2` | `car` |
| `3` | `motorcycle` |
| `5` | `bus` |
| `6` | `train` |
| `7` | `truck` |
| `9` | `traffic light` |
| `11` | `stop sign` |

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/pelinsusaglam/VisionAssist.git
   cd VisionAssist
   ```

2. **Create and activate a virtual environment** *(recommended)*
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Run Real-Time Detection & Audio Navigation (`main.py`)

Run on a video file (default `--source kampus.mp4`):
```bash
python3 main.py --source path/to/video.mp4
```

Run on a live webcam (`0` for default camera):
```bash
python3 main.py --source 0 --no-save
```

Press `q` in the preview window to stop.

#### CLI Options (`main.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--source` | `kampus.mp4` | Input video file path or camera index (e.g. `0`). |
| `--model` | `yolov8n.pt` | Path to YOLOv8 weights file. |
| `--classes` | `coco-classes.txt` | Path to COCO class names file. |
| `--output` | `video.avi` | Output path for the annotated video. |
| `--no-save` | `False` | Disable writing the annotated output video. |
| `--conf` | `0.25` | Minimum detection confidence threshold. |
| `--no-display` | `False` | Run without opening an OpenCV GUI window. |
| `--no-tts` | `False` | Disable spoken text-to-speech alerts. |

---

### 2. Define Custom ROI Polygons (`roi_selection.py`)

Use `roi_selection.py` to interactively click polygon vertices on your video or camera feed:

```bash
python3 roi_selection.py --source path/to/video.mp4 --width 1280
```

**Controls:**
- **Left Click**: Add polygon vertex (coordinates are printed to the terminal)
- **Right Click** or **`z`**: Undo last vertex
- **`c`**: Clear all vertices
- **`ESC`** or **`s`**: Save `roi.png`, print the coordinate list, and exit
- **`q`**: Quit without saving

Paste the printed coordinates into `DEFAULT_OUTER_POLYGON_POINTS` and `DEFAULT_INNER_POLYGON_POINTS` in `main.py` (with `REFERENCE_WIDTH` matching the `--width` used).

---

### 3. Preprocess Video Files (`resize.py`)

Trim the opening seconds and resize a video to a target resolution:

```bash
python3 resize.py --input raw_video.mp4 --output kampus.mp4 --width 1280 --height 720 --start-time 10
```

---

### 4. Sequentially Rename Dataset Labels (`rename.py`)

Safely rename label files in sorted order without overwriting existing numbered filenames:

```bash
python3 rename.py --dir dataset/labels --ext .txt --start 1 --dry-run
```

Remove `--dry-run` to apply the rename.

---

## How Zone Alerts Work

1. Each video frame is passed to `model.track(frame, persist=True)` to obtain bounding boxes with persistent `track_id`s.
2. For each target object, the bounding-box center `(cx, cy)` is tested against the outer (green) and inner (red) polygons via `cv2.pointPolygonTest`.
3. If a previously warned `track_id` exits its polygon or disappears from the frame, that zone's warning state resets.
4. Otherwise, when a target object is inside the zone and differs from the active warned `track_id`, VisionAssist speaks:
   > *"Warning: Closest `<class_name>` detected inside the `<outer|inner>` polygon."*
