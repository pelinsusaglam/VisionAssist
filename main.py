import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from dataclasses import dataclass
import queue
import sys
import threading
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


# Referans 1280x720 çözünürlük için poligon noktaları
REFERENCE_WIDTH = 1280
REFERENCE_HEIGHT = 720
DEFAULT_OUTER_POLYGON_POINTS = [(399, 712), (890, 714), (916, 536), (373, 515)]
DEFAULT_INNER_POLYGON_POINTS = [(478, 715), (788, 714), (823, 586), (443, 567)]

# İzlenecek COCO sınıf numaraları:
# 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 6: train, 7: truck, 9: traffic light, 11: stop sign
TARGET_CLASS_IDS = {0, 1, 2, 3, 5, 6, 7, 9, 11}

BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
THICKNESS = 2
FONT_SCALE = 0.6
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int
    confidence: float
    class_id: int

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2


class SpeechAlertManager:
    """Video akışını bloklamadan arka planda sesli uyarı veren yönetici."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and pyttsx3 is not None
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        if enabled and pyttsx3 is None:
            print("Warning: pyttsx3 is not installed; voice alerts are disabled.", file=sys.stderr)

        if self.enabled:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        try:
            engine = pyttsx3.init()
        except Exception as exc:
            print(f"Warning: Failed to initialize TTS engine ({exc}); voice alerts disabled.", file=sys.stderr)
            self.enabled = False
            return

        while not self._stop_event.is_set():
            try:
                message = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if message is None:
                break

            try:
                engine.say(message)
                engine.runAndWait()
            except Exception as exc:
                print(f"Warning: TTS playback failed ({exc}).", file=sys.stderr)

    def speak(self, message: str) -> None:
        print(message)
        if not self.enabled:
            return

        # Kuyruk doluysa eski bekleyen uyarıyı atıp en güncel uyarıyı ekle
        while True:
            try:
                self._queue.put_nowait(message)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            try:
                while not self._queue.empty():
                    self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=2.0)


def load_class_names(path: str) -> Dict[int, str]:
    """YAML benzeri (0: person) veya satır bazlı sınıf listesi dosyasını yükler."""
    if not os.path.isfile(path):
        return {}

    class_names: Dict[int, str] = {}
    plain_index = 0

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or line == "names:":
                continue

            if ":" in line:
                idx_part, name_part = line.split(":", 1)
                idx_str = idx_part.strip()
                name = name_part.strip()
                if idx_str.isdigit() and name:
                    class_names[int(idx_str)] = name
                    continue

            class_names[plain_index] = line
            plain_index += 1

    return class_names


def scale_polygon(
    points: Sequence[Tuple[int, int]],
    frame_width: int,
    frame_height: int,
    ref_width: int = REFERENCE_WIDTH,
    ref_height: int = REFERENCE_HEIGHT,
) -> np.ndarray:
    """Referans çözünürlükteki poligon noktalarını hedef kare boyutuna ölçekler."""
    scale_x = frame_width / float(ref_width)
    scale_y = frame_height / float(ref_height)
    scaled = [(int(round(x * scale_x)), int(round(y * scale_y))) for x, y in points]
    return np.array(scaled, dtype=np.int32)


def extract_tracked_detections(result) -> List[Detection]:
    """YOLO takip sonucundan geçerli takip kimliğine sahip tespitleri çıkarır."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    raw_data = getattr(boxes, "data", None)
    if raw_data is None:
        return []

    rows = raw_data.tolist() if hasattr(raw_data, "tolist") else list(raw_data)
    detections: List[Detection] = []

    for row in rows:
        if len(row) != 7:
            continue
        x1, y1, x2, y2, track_id, conf, class_id = row
        detections.append(
            Detection(
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
                track_id=int(round(track_id)),
                confidence=float(conf),
                class_id=int(round(class_id)),
            )
        )

    return detections


def get_class_name(
    class_id: int,
    class_names: Dict[int, str],
    model_names: Optional[Union[Dict[int, str], Sequence[str]]] = None,
) -> str:
    if class_id in class_names:
        return class_names[class_id]
    if isinstance(model_names, dict) and class_id in model_names:
        return str(model_names[class_id])
    if isinstance(model_names, (list, tuple)) and 0 <= class_id < len(model_names):
        return str(model_names[class_id])
    return f"class_{class_id}"


def update_zone_warning(
    zone_name: str,
    polygon: np.ndarray,
    detections: Iterable[Detection],
    current_warning_id: Optional[int],
    class_names: Dict[int, str],
    model_names: Optional[Union[Dict[int, str], Sequence[str]]],
    target_classes: Iterable[int],
    speech: SpeechAlertManager,
) -> Optional[int]:
    """Belirli bir poligon bölgesi için en yakın nesneyi bulur ve uyarı durumunu günceller."""
    target_set = set(target_classes)
    tracked_targets = {det.track_id: det for det in detections if det.class_id in target_set}

    # Önceden uyarı verilen nesne kareden çıktıysa veya poligonu terk ettiyse bayrağı sıfırla
    if current_warning_id is not None:
        active_det = tracked_targets.get(current_warning_id)
        if active_det is None or cv2.pointPolygonTest(polygon, active_det.center, False) < 0:
            current_warning_id = None

    closest_distance = float("inf")
    closest_det: Optional[Detection] = None

    for det in tracked_targets.values():
        distance = cv2.pointPolygonTest(polygon, det.center, True)
        if 0 <= distance < closest_distance:
            closest_distance = distance
            closest_det = det

    if closest_det is not None and current_warning_id != closest_det.track_id:
        class_name = get_class_name(closest_det.class_id, class_names, model_names)
        speech.speak(f"Warning: Closest {class_name} detected inside the {zone_name} polygon.")
        current_warning_id = closest_det.track_id

    return current_warning_id


def parse_source(source: str) -> Union[int, str]:
    return int(source) if source.isdigit() else source


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VisionAssist: Real-Time Audio Navigation with YOLOv8 Object Tracking."
    )
    parser.add_argument(
        "--source",
        default="kampus.mp4",
        help="Video file path or camera index (e.g. '0' for webcam). Default: kampus.mp4",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path to YOLOv8 weights file. Default: yolov8n.pt",
    )
    parser.add_argument(
        "--classes",
        default="coco-classes.txt",
        help="Path to COCO class names file. Default: coco-classes.txt",
    )
    parser.add_argument(
        "--output",
        default="video.avi",
        help="Output annotated video path. Default: video.avi",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving annotated output video.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold. Default: 0.25",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without displaying an OpenCV preview window.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken text-to-speech alerts.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    source = parse_source(args.source)
    if isinstance(source, str) and not os.path.exists(source):
        print(f"Error: Video source '{source}' not found.", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{args.source}'.", file=sys.stderr)
        return 1

    writer = None
    speech = SpeechAlertManager(enabled=not args.no_tts)

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            print("Error: Invalid video frame dimensions.", file=sys.stderr)
            return 1

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 10.0

        if not args.no_save and args.output:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
            if not writer.isOpened():
                print(f"Warning: Could not open VideoWriter for '{args.output}'. Output will not be saved.", file=sys.stderr)
                writer = None

        class_names = load_class_names(args.classes)
        model = YOLO(args.model)
        model_names = getattr(model, "names", None)

        outer_polygon = scale_polygon(DEFAULT_OUTER_POLYGON_POINTS, width, height)
        inner_polygon = scale_polygon(DEFAULT_INNER_POLYGON_POINTS, width, height)

        outer_polygon_warning_id: Optional[int] = None
        inner_polygon_warning_id: Optional[int] = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True, conf=args.conf, verbose=False)[0]
            detections = extract_tracked_detections(results)

            outer_polygon_warning_id = update_zone_warning(
                zone_name="outer",
                polygon=outer_polygon,
                detections=detections,
                current_warning_id=outer_polygon_warning_id,
                class_names=class_names,
                model_names=model_names,
                target_classes=TARGET_CLASS_IDS,
                speech=speech,
            )

            inner_polygon_warning_id = update_zone_warning(
                zone_name="inner",
                polygon=inner_polygon,
                detections=detections,
                current_warning_id=inner_polygon_warning_id,
                class_names=class_names,
                model_names=model_names,
                target_classes=TARGET_CLASS_IDS,
                speech=speech,
            )

            cv2.polylines(frame, [outer_polygon], isClosed=True, color=GREEN, thickness=THICKNESS)
            cv2.polylines(frame, [inner_polygon], isClosed=True, color=RED, thickness=THICKNESS)

            for det in detections:
                if det.class_id not in TARGET_CLASS_IDS:
                    continue
                class_name = get_class_name(det.class_id, class_names, model_names)
                label = f"{class_name} #{det.track_id}"
                cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color=BLUE, thickness=THICKNESS)
                cv2.putText(frame, label, (det.x1, max(det.y1 - 10, 15)), FONT, FONT_SCALE, BLUE, THICKNESS)
                cv2.circle(frame, det.center, radius=5, color=YELLOW, thickness=-1)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("VisionAssist", frame)
                if cv2.waitKey(25) & 0xFF == ord("q"):
                    break
    finally:
        speech.close()
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
