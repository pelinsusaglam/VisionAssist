import argparse
import os
import sys
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX


def resize_keep_aspect(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == 0 or width <= 0 or w == width:
        return frame
    ratio = width / float(w)
    new_height = max(1, int(round(h * ratio)))
    return cv2.resize(frame, (width, new_height))


def draw_points_overlay(frame: np.ndarray, points: List[Tuple[int, int]]) -> np.ndarray:
    canvas = frame.copy()
    for point in points:
        cv2.circle(canvas, point, 5, (0, 0, 255), -1)
        cv2.putText(canvas, str(point), point, FONT, 0.5, (0, 0, 255), 2)
    if len(points) > 1:
        cv2.polylines(canvas, [np.array(points, dtype=np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
    return canvas


def select_roi(
    source: Union[int, str] = "kampus.mp4",
    width: int = 1280,
    output_image: str = "roi.png",
) -> int:
    if isinstance(source, str) and not os.path.exists(source):
        print(f"Error: Video source '{source}' not found.", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'.", file=sys.stderr)
        return 1

    points: List[Tuple[int, int]] = []
    window_name = "ROI Selection (LClick: add, RClick/Z: undo, C: clear, ESC/S: save)"
    current_frame: Optional[np.ndarray] = None

    def mouse_callback(event, x, y, flags, param) -> None:
        if current_frame is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            print(f"x:{x} y:{y}")
            cv2.imshow(window_name, draw_points_overlay(current_frame, points))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
            cv2.imshow(window_name, draw_points_overlay(current_frame, points))

    try:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read initial frame from source.", file=sys.stderr)
            return 1

        current_frame = resize_keep_aspect(frame, width)
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        while True:
            ret, next_frame = cap.read()
            if ret:
                current_frame = resize_keep_aspect(next_frame, width)
            else:
                # Video sona ererse başa sar; kullanıcı seçimini bitirebilsin
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            annotated = draw_points_overlay(current_frame, points)
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("s")):  # ESC veya 's' ile kaydet ve çık
                cv2.imwrite(output_image, annotated)
                print(f"Saved ROI preview to '{output_image}'.")
                print(f"Selected polygon points: {points}")
                break
            if key in (ord("z"), 8):  # 'z' veya Backspace ile son noktayı geri al
                if points:
                    points.pop()
            elif key == ord("c"):  # 'c' ile tüm noktaları temizle
                points.clear()
            elif key == ord("q"):
                print(f"Selected polygon points: {points}")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive polygonal ROI coordinate selector.")
    parser.add_argument("--source", default="kampus.mp4", help="Video file path or camera index. Default: kampus.mp4")
    parser.add_argument("--width", type=int, default=1280, help="Display width for ROI selection. Default: 1280")
    parser.add_argument("--output-image", default="roi.png", help="Path to save annotated ROI image. Default: roi.png")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    source: Union[int, str] = int(args.source) if args.source.isdigit() else args.source
    return select_roi(source=source, width=args.width, output_image=args.output_image)


if __name__ == "__main__":
    sys.exit(main())
