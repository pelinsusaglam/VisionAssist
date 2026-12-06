import argparse
import os
import sys
from typing import Optional, Sequence

import cv2


def pick_fourcc(output_path: str) -> int:
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".avi":
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def resize_video(
    input_path: str,
    output_path: str,
    width: int = 640,
    height: int = 640,
    start_time: float = 10.0,
    show_preview: bool = True,
) -> int:
    if not os.path.exists(input_path):
        print(f"Error: Input video '{input_path}' not found.", file=sys.stderr)
        return 1

    if os.path.abspath(input_path) == os.path.abspath(output_path):
        print("Error: Output path must differ from input path to avoid overwriting the source video.", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{input_path}'.", file=sys.stderr)
        return 1

    out = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 30.0

        fourcc = pick_fourcc(output_path)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            print(f"Error: Could not open output video writer for '{output_path}'.", file=sys.stderr)
            return 1

        # Başlangıç zamanını (saniye) atla
        if start_time > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0)
            while cap.get(cv2.CAP_PROP_POS_MSEC) < start_time * 1000.0:
                ret, _ = cap.read()
                if not ret:
                    break

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            resized_frame = cv2.resize(frame, (width, height))
            out.write(resized_frame)

            if show_preview:
                cv2.imshow("Resized Frame", resized_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if out is not None:
            out.release()
        if show_preview:
            cv2.destroyAllWindows()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trim and resize a video file.")
    parser.add_argument("--input", default="kampus.mp4", help="Input video path. Default: kampus.mp4")
    parser.add_argument("--output", default="kampus_resized.mp4", help="Output video path. Default: kampus_resized.mp4")
    parser.add_argument("--width", type=int, default=640, help="Target width in pixels. Default: 640")
    parser.add_argument("--height", type=int, default=640, help="Target height in pixels. Default: 640")
    parser.add_argument("--start-time", type=float, default=10.0, help="Seconds to skip from start. Default: 10.0")
    parser.add_argument("--no-display", action="store_true", help="Disable preview window.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return resize_video(
        input_path=args.input,
        output_path=args.output,
        width=args.width,
        height=args.height,
        start_time=args.start_time,
        show_preview=not args.no_display,
    )


if __name__ == "__main__":
    sys.exit(main())
