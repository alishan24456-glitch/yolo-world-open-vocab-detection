#!/usr/bin/env python3
"""
Open-Vocabulary Object Detection with YOLO-World.

Classic detectors (plain YOLOv8, SSD, Faster R-CNN) can only find the fixed
list of classes they were trained on -- usually the 80 COCO categories. If a
client asks for "red delivery van", "worker without a helmet" or "cardboard
box on the floor", a fixed-class model simply has no output for it.

YOLO-World changes that. It is an open-vocabulary detector: you describe what
to look for in plain text, and the model grounds those words in the image --
no retraining, no new dataset, no labelling. Type the objects, get boxes:

    python open_vocab_detector.py --classes "person,red car,delivery truck"

The script runs detection on a video file or webcam feed, draws labelled
boxes, keeps a live per-class count panel on screen, writes the annotated
video, and prints a summary when it finishes.

Usage (Windows CMD):
    python open_vocab_detector.py                                  -> file picker
    python open_vocab_detector.py --source pick                    -> file picker
    python open_vocab_detector.py --source 0                       -> webcam
    python open_vocab_detector.py --source street.mp4              -> video file
    python open_vocab_detector.py --source street.mp4 --classes "person,red bus,traffic cone"
    python open_vocab_detector.py --source street.mp4 --output out.mp4 --no-display

Running with no arguments opens a file-picker dialog to choose a video.
Press Q (or Esc) in the preview window to stop early.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MODEL_NAME = "yolov8s-worldv2.pt"   # YOLO-World v2, small = CPU friendly
DEFAULT_CLASSES = "person, car, bus, truck, motorcycle, bicycle"
CONFIDENCE = 0.25
IMAGE_SIZE = 640

# A distinct colour (BGR) per requested class, assigned in list order.
PALETTE = [
    (60, 200, 90),     # green
    (230, 130, 40),    # blue
    (40, 140, 250),    # orange
    (60, 60, 230),     # red
    (210, 190, 60),    # cyan-ish
    (200, 80, 200),    # magenta
    (90, 200, 220),    # yellow
    (150, 110, 240),   # salmon
    (120, 220, 160),   # mint
    (240, 170, 120),   # sky
]


# ---------------------------------------------------------------------------
# Source handling
# ---------------------------------------------------------------------------
def pick_video_file() -> str | None:
    """Open a native file-picker dialog and return the chosen path (or None)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter is not available, so the file picker cannot open.")
        print("Pass a source instead, e.g.  --source 0  or  --source video.mp4")
        return None

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select a video file",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return path or None


def resolve_source(raw: str | None):
    """
    Turn the --source argument into something cv2.VideoCapture understands.

    None / "pick"  -> file-picker dialog
    "0", "1", ...  -> webcam index (int)
    anything else  -> path to a video file
    """
    if raw is None or str(raw).lower() == "pick":
        chosen = pick_video_file()
        if not chosen:
            print("No file selected -- exiting.")
            sys.exit(0)
        return chosen
    if str(raw).isdigit():
        return int(raw)
    return str(raw)


def open_capture(source) -> cv2.VideoCapture:
    """Open the capture device/file, with a Windows-friendly webcam path."""
    if isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")
    return cap


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_detections(frame: np.ndarray, boxes, class_names, colours) -> Counter:
    """Draw boxes + labels on the frame; return the per-class counts found."""
    counts: Counter = Counter()
    if boxes is None or len(boxes) == 0:
        return counts

    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()

    for (x1, y1, x2, y2), cls_id, conf in zip(xyxy, cls_ids, confs):
        name = class_names[cls_id]
        colour = colours[cls_id % len(colours)]
        counts[name] += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(y1, th + 6)
        cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 6, ly), colour, -1)
        cv2.putText(frame, label, (x1 + 3, ly - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return counts


def draw_count_panel(frame: np.ndarray, class_names, colours,
                     live_counts: Counter, total_now: int) -> None:
    """Draw a semi-transparent per-class count panel in the top-left corner."""
    row_h = 26
    pad = 12
    header = "YOLO-World - open vocabulary"
    widest = max([header] + [f"{n}: 999" for n in class_names],
                 key=lambda s: cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX,
                                               0.6, 2)[0][0])
    text_w = cv2.getTextSize(widest, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
    panel_w = text_w + 70
    panel_h = pad * 2 + row_h * (len(class_names) + 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    x = 10 + pad
    y = 10 + pad + 16
    cv2.putText(frame, header, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    y += row_h
    for i, name in enumerate(class_names):
        colour = colours[i % len(colours)]
        cv2.rectangle(frame, (x, y - 13), (x + 14, y + 3), colour, -1)
        cv2.putText(frame, f"{name}: {live_counts.get(name, 0)}",
                    (x + 24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y += row_h
    cv2.putText(frame, f"TOTAL NOW: {total_now}", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def parse_classes(raw: str | None) -> list[str]:
    """Split the --classes string into a clean list of text prompts."""
    text = raw if raw else DEFAULT_CLASSES
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if not classes:
        raise ValueError("--classes was given but contained no class names.")
    return classes


def run(args: argparse.Namespace) -> None:
    from ultralytics import YOLOWorld  # imported here so --help stays fast

    classes = parse_classes(args.classes)
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(classes))]

    print(f"Loading YOLO-World model ({MODEL_NAME}) ...")
    model = YOLOWorld(MODEL_NAME)
    model.set_classes(classes)
    print(f"Detecting (no retraining): {', '.join(classes)}")

    source = resolve_source(args.source)
    cap = open_capture(source)
    is_webcam = isinstance(source, int)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    total_frames = 0 if is_webcam else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output = args.output
    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output}")

    print(f"Input : {source}  ({width}x{height} @ {fps:.1f} fps"
          + (f", {total_frames} frames" if total_frames else "") + ")")
    print(f"Output: {output}")
    if not args.no_display:
        print("Preview open -- press Q or Esc to stop.")

    # Statistics
    frames_done = 0
    total_per_class: Counter = Counter()      # detection instances, all frames
    frames_with_class: Counter = Counter()    # frames each class appeared in
    peak_simultaneous = 0
    peak_frame = 0
    started = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_done += 1

            result = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                   verbose=False)[0]
            live_counts = draw_detections(frame, result.boxes,
                                          classes, colours)

            now_total = int(sum(live_counts.values()))
            total_per_class.update(live_counts)
            for name in live_counts:
                frames_with_class[name] += 1
            if now_total > peak_simultaneous:
                peak_simultaneous = now_total
                peak_frame = frames_done

            draw_count_panel(frame, classes, colours, live_counts, now_total)
            writer.write(frame)

            if not is_webcam and frames_done % 150 == 0:
                pct = (f" ({frames_done / total_frames:.0%})"
                       if total_frames else "")
                print(f"  ... {frames_done} frames{pct}", flush=True)

            if not args.no_display:
                cv2.imshow("YOLO-World Open-Vocabulary Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("Stopped by user.")
                    break
    finally:
        cap.release()
        writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.time() - started
    print("\n================ SUMMARY ================")
    print(f"Frames processed : {frames_done}")
    print(f"Processing time  : {elapsed:.1f} s"
          + (f" ({frames_done / elapsed:.1f} fps)" if elapsed > 0 else ""))
    print(f"Classes requested: {len(classes)}")
    print("Detections per class (instances across all frames):")
    for name in classes:
        print(f"  {name:<22} {total_per_class.get(name, 0):>6}   "
              f"(present in {frames_with_class.get(name, 0)} frames)")
    print(f"Peak simultaneous objects: {peak_simultaneous} "
          f"(frame {peak_frame})")
    print(f"Annotated video saved to: {output}")
    print("=========================================")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Open-vocabulary object detection with YOLO-World: "
                    "type the objects you want, no retraining needed.")
    p.add_argument("--source", default=None,
                   help="'pick' (default) for a file chooser, a webcam index "
                        "like 0, or a path to a video file.")
    p.add_argument("--classes", default=None,
                   help='Comma-separated text prompts, e.g. '
                        '"person,red car,delivery truck". '
                        f'Default: "{DEFAULT_CLASSES}"')
    p.add_argument("--output", default="open_vocab_output.mp4",
                   help="Where to save the annotated video "
                        "(default: open_vocab_output.mp4).")
    p.add_argument("--conf", type=float, default=CONFIDENCE,
                   help=f"Confidence threshold (default: {CONFIDENCE}).")
    p.add_argument("--imgsz", type=int, default=IMAGE_SIZE,
                   help=f"Inference image size (default: {IMAGE_SIZE}).")
    p.add_argument("--no-display", action="store_true",
                   help="Do not open the preview window (batch/headless use).")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
