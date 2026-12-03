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

Live prompt switching: give a second prompt set and a switch time, and the
model swaps what it is looking for mid-video -- no retraining, no restart:

    python open_vocab_detector.py --source street.mp4 \
        --classes "person,car,bus,truck" \
        --classes2 "yellow taxi,traffic light,backpack" --switch-at 13

Simulation mode (--simulate) renders a street scene (walking figures, cars,
a traffic cone, a backpack) and feeds those rendered frames through the
SAME YOLO-World detect + draw path as real footage, so the pipeline is
verified end to end. The simulation is an internal logic check only --
never a demo; demos always run on real footage.

Usage (Windows CMD):
    python open_vocab_detector.py                                  -> file picker
    python open_vocab_detector.py --source pick                    -> file picker
    python open_vocab_detector.py --source 0                       -> webcam
    python open_vocab_detector.py --source street.mp4              -> video file
    python open_vocab_detector.py --source street.mp4 --classes "person,red bus,traffic cone"
    python open_vocab_detector.py --simulate                       -> rendered street scene
    python open_vocab_detector.py --source street.mp4 --output out.mp4 --no-display

Running with no arguments opens a file-picker dialog to choose a video.
Press Q (or Esc) in the preview window to stop early.

Model weights: yolov8s-worldv2.pt (~26 MB) is NOT shipped with the repo --
GitHub's web upload caps a file at 25 MB. Ultralytics downloads it (plus the
CLIP text-encoder weights) automatically on the first run. Keep the local
copy out of git (see .gitignore).
"""

from __future__ import annotations

import argparse
import math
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
SIM_WIDTH = 1280
SIM_HEIGHT = 720
SIM_FPS = 30.0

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


def resolve_model_path() -> str:
    """Prefer the weights file next to this script; else let ultralytics
    download it on first run (it fetches yolov8s-worldv2.pt itself)."""
    here = os.path.dirname(os.path.abspath(__file__))
    local = os.path.join(here, MODEL_NAME)
    if os.path.exists(local):
        return local
    return MODEL_NAME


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
                     live_counts: Counter, total_now: int,
                     set_label: str = "") -> None:
    """Draw a semi-transparent per-class count panel in the top-left corner."""
    row_h = 26
    pad = 12
    header = "YOLO-World - open vocabulary"
    lines = [header] + [f"{n}: 999" for n in class_names]
    if set_label:
        lines.append(set_label)
    widest = max(lines,
                 key=lambda s: cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX,
                                               0.6, 2)[0][0])
    text_w = cv2.getTextSize(widest, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
    panel_w = text_w + 70
    panel_h = pad * 2 + row_h * (len(class_names) + 2)
    if set_label:
        panel_h += row_h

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
    if set_label:
        y += row_h
        cv2.putText(frame, set_label, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
                    cv2.LINE_AA)


def draw_switch_banner(frame: np.ndarray, text: str) -> None:
    """Centred banner shown briefly after a prompt switch."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    h, w = frame.shape[:2]
    x = (w - tw) // 2
    y = h - 24
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 14, y - th - 12), (x + tw + 14, y + 8),
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 230, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Simulation renderer (internal logic check only -- never a demo)
# ---------------------------------------------------------------------------
# Pedestrians walk left -> right on the pavement; cars drive right -> left.
SIM_PEDESTRIANS = [
    # x0, speed px/s, scale, shirt (BGR), trousers (BGR), skin (BGR)
    (60, 55, 1.00, (40, 40, 200), (30, 30, 30), (190, 200, 230)),
    (500, 42, 0.92, (200, 90, 40), (60, 60, 70), (170, 190, 220)),
    (950, 62, 1.05, (240, 240, 240), (40, 40, 90), (200, 205, 225)),
]
SIM_CARS = [
    # x0, speed px/s, body (BGR), length
    (1250, 190, (30, 30, 210), 210),   # red car, near lane
    (700, 150, (210, 120, 30), 190),   # blue car, far lane
]


def _draw_figure(frame: np.ndarray, cx: int, ground_y: int, scale: float,
                 shirt, trousers, skin, phase: float) -> None:
    """Draw one walking figure (head, torso, swinging legs/arms)."""
    h = int(150 * scale)
    head_r = int(13 * scale)
    head_cx, head_cy = cx, ground_y - h + head_r
    torso_top = head_cy + head_r + 2
    torso_bot = ground_y - int(62 * scale)
    hip_y = torso_bot

    # Legs swing with the walk phase; arms swing opposite.
    swing = int(16 * scale * math.sin(phase))
    leg_w = max(5, int(9 * scale))
    cv2.line(frame, (cx - 4, hip_y), (cx - 4 + swing, ground_y), trousers,
             leg_w)
    cv2.line(frame, (cx + 4, hip_y), (cx + 4 - swing, ground_y), trousers,
             leg_w)
    # Torso
    cv2.rectangle(frame, (cx - int(16 * scale), torso_top),
                  (cx + int(16 * scale), torso_bot), shirt, -1)
    # Arms
    cv2.line(frame, (cx - int(14 * scale), torso_top + 6),
             (cx - int(16 * scale) - swing // 2, hip_y - 6), shirt,
             max(4, int(7 * scale)))
    cv2.line(frame, (cx + int(14 * scale), torso_top + 6),
             (cx + int(16 * scale) + swing // 2, hip_y - 6), shirt,
             max(4, int(7 * scale)))
    # Head + hair
    cv2.circle(frame, (head_cx, head_cy), head_r, skin, -1)
    cv2.ellipse(frame, (head_cx, head_cy - 3), (head_r, head_r - 3),
                0, 180, 360, (30, 30, 30), -1)


def _draw_car(frame: np.ndarray, cx: int, ground_y: int, length: int,
              body, heading_left: bool = True) -> None:
    """Draw one side-view car (body, windows, wheels, shadow)."""
    h = int(length * 0.34)
    x1, x2 = cx - length // 2, cx + length // 2
    y2 = ground_y
    y1 = ground_y - h
    # Shadow
    cv2.ellipse(frame, (cx, ground_y + 4), (length // 2, 7), 0, 0, 360,
                (0, 0, 0), -1)
    # Body
    cv2.rectangle(frame, (x1, y1 + h // 3), (x2, y2), body, -1)
    cv2.rectangle(frame, (x1 + length // 5, y1),
                  (x2 - length // 5, y1 + h // 3 + 6), body, -1)
    # Windows
    win = (200, 220, 235)
    cv2.rectangle(frame, (x1 + length // 5 + 8, y1 + 8),
                  (cx - 6, y1 + h // 3), win, -1)
    cv2.rectangle(frame, (cx + 6, y1 + 8),
                  (x2 - length // 5 - 8, y1 + h // 3), win, -1)
    # Headlight / taillight
    front = x1 if heading_left else x2
    back = x2 if heading_left else x1
    cv2.circle(frame, (front + (6 if heading_left else -6), y1 + h // 2 + 8),
               6, (220, 240, 255), -1)
    cv2.rectangle(frame, (back - 6, y1 + h // 2 + 4),
                  (back + 2, y1 + h // 2 + 14), (30, 30, 200), -1)
    # Wheels
    for wx in (x1 + length // 5, x2 - length // 5):
        cv2.circle(frame, (wx, y2 - 2), 15, (20, 20, 20), -1)
        cv2.circle(frame, (wx, y2 - 2), 6, (180, 180, 180), -1)


def _draw_cone(frame: np.ndarray, cx: int, ground_y: int) -> None:
    """Draw one orange traffic cone with a white band."""
    pts = np.array([[cx - 22, ground_y], [cx + 22, ground_y],
                    [cx + 7, ground_y - 58], [cx - 7, ground_y - 58]],
                   dtype=np.int32)
    cv2.fillPoly(frame, [pts], (20, 110, 245))
    band = np.array([[cx - 14, ground_y - 26], [cx + 14, ground_y - 26],
                     [cx + 10, ground_y - 38], [cx - 10, ground_y - 38]],
                    dtype=np.int32)
    cv2.fillPoly(frame, [band], (240, 240, 240))
    cv2.rectangle(frame, (cx - 26, ground_y - 4), (cx + 26, ground_y + 2),
                  (20, 110, 245), -1)


def _draw_backpack(frame: np.ndarray, cx: int, ground_y: int) -> None:
    """Draw one backpack standing on the pavement."""
    cv2.rectangle(frame, (cx - 20, ground_y - 46), (cx + 20, ground_y),
                  (35, 35, 40), -1)
    cv2.ellipse(frame, (cx, ground_y - 46), (20, 10), 0, 180, 360,
                (35, 35, 40), -1)
    cv2.rectangle(frame, (cx - 20, ground_y - 30), (cx + 20, ground_y - 20),
                  (200, 60, 40), -1)
    cv2.rectangle(frame, (cx - 8, ground_y - 52), (cx + 8, ground_y - 44),
                  (25, 25, 30), -1)


def make_sim_frame(t: float) -> np.ndarray:
    """Render the simulated street scene at video time t (seconds).

    Only pixels are produced here -- the detector judges this frame exactly
    as it judges real footage; no ground-truth boxes leave this function.
    """
    w, h = SIM_WIDTH, SIM_HEIGHT
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky
    for y in range(0, 250):
        frame[y, :] = (235 - y // 4, 215 - y // 6, 175 - y // 8)
    # Buildings left and right with windows
    for bx, bw, bh in ((0, 210, 250), (1070, 210, 250)):
        cv2.rectangle(frame, (bx, 250 - bh), (bx + bw, 250), (120, 110, 105),
                      -1)
        for wy in range(250 - bh + 18, 240, 42):
            for wx in range(bx + 16, bx + bw - 20, 42):
                cv2.rectangle(frame, (wx, wy), (wx + 24, wy + 28),
                              (90, 130, 170), -1)
    # Distant tree line
    cv2.rectangle(frame, (210, 218), (1070, 250), (60, 120, 60), -1)
    # Pavement
    cv2.rectangle(frame, (0, 250), (w, 330), (170, 170, 165), -1)
    # Road
    cv2.rectangle(frame, (0, 330), (w, h), (70, 70, 70), -1)
    # Lane dashes
    for x in range(0, w, 90):
        cv2.rectangle(frame, (x, 512), (x + 45, 522), (230, 230, 230), -1)
    # Crosswalk stripes (left half)
    for i in range(6):
        cv2.rectangle(frame, (60 + i * 52, 340), (60 + i * 52 + 30, 470),
                      (225, 225, 225), -1)

    # Traffic cone on the road edge + backpack on the pavement (static)
    _draw_cone(frame, 1080, 505)
    _draw_backpack(frame, 330, 330)

    # Cars (near lane y=640, far lane y=470), driving right -> left
    for x0, speed, body, length in SIM_CARS:
        lane_y = 640 if body == (30, 30, 210) else 470
        span = w + 2 * length
        cx = int(((x0 - speed * t) % span) - length)
        _draw_car(frame, cx, lane_y, length, body, heading_left=True)

    # Pedestrians walking left -> right on the pavement
    for x0, speed, scale, shirt, trousers, skin in SIM_PEDESTRIANS:
        span = w + 260
        cx = int(((x0 + speed * t) % span) - 130)
        phase = 2 * math.pi * (t * 1.6 + x0 / 300.0)
        _draw_figure(frame, cx, 330, scale, shirt, trousers, skin, phase)

    return frame


# ---------------------------------------------------------------------------
# Shared detection pipeline (real + simulation use the same path)
# ---------------------------------------------------------------------------
def parse_classes(raw: str | None) -> list[str]:
    """Split the --classes string into a clean list of text prompts."""
    text = raw if raw else DEFAULT_CLASSES
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if not classes:
        raise ValueError("--classes was given but contained no class names.")
    return classes


class EventLog:
    """Timestamped event log (video time), written next to the output video."""

    def __init__(self, path: str | None):
        self.path = path
        self.handle = open(path, "w", encoding="utf-8") if path else None

    def log(self, t: float, message: str) -> None:
        if self.handle:
            self.handle.write(f"[{t:7.2f}s] {message}\n")
            self.handle.flush()

    def close(self) -> None:
        if self.handle:
            self.handle.close()
            self.handle = None


def run(args: argparse.Namespace) -> None:
    from ultralytics import YOLOWorld  # imported here so --help stays fast

    classes = parse_classes(args.classes)
    classes2 = parse_classes(args.classes2) if args.classes2 else None
    switch_at = args.switch_at
    if classes2 is not None and switch_at is None:
        switch_at = 15.0  # sensible default: halfway through a 30 s demo
    if classes2 is None and switch_at is not None:
        print("--switch-at given without --classes2; ignoring the switch.")
        switch_at = None

    simulate = args.simulate
    duration = args.duration
    if simulate and duration is None:
        duration = 30.0

    print(f"Loading YOLO-World model ({MODEL_NAME}) ...")
    model = YOLOWorld(resolve_model_path())
    model.set_classes(classes)
    print(f"Detecting (no retraining): {', '.join(classes)}")
    if classes2:
        print(f"Prompt switch at {switch_at:.1f}s to: {', '.join(classes2)}")

    # ---- frame source -----------------------------------------------------
    cap = None
    is_webcam = False
    if simulate:
        width, height, fps = SIM_WIDTH, SIM_HEIGHT, SIM_FPS
        total_frames = int(duration * fps)
        source_label = "simulation (rendered street scene)"
    else:
        source = resolve_source(args.source)
        cap = open_capture(source)
        is_webcam = isinstance(source, int)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = 0 if is_webcam else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_label = str(source)

    output = args.output
    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        if cap is not None:
            cap.release()
        raise RuntimeError(f"Could not create output video: {output}")

    stem = os.path.splitext(output)[0]
    events_path = args.events_log or (stem + "_events.log")
    summary_path = args.summary or (stem + "_summary.txt")
    events = EventLog(events_path)

    print(f"Input : {source_label}  ({width}x{height} @ {fps:.1f} fps"
          + (f", {total_frames} frames" if total_frames else "") + ")")
    print(f"Output: {output}")
    print(f"Events: {events_path}")
    if not args.no_display:
        print("Preview open -- press Q or Esc to stop.")

    events.log(0.0, f"START source={source_label} "
                    f"prompts=[{', '.join(classes)}]"
                    + (f" switch@{switch_at:.1f}s to "
                       f"[{', '.join(classes2)}]" if classes2 else "")
                    + (f" detect-every={args.detect_every}"
                       if args.detect_every > 1 else ""))

    # Statistics
    frames_done = 0
    total_per_class: Counter = Counter()      # detection instances, all frames
    frames_with_class: Counter = Counter()    # frames each class appeared in
    peak_simultaneous = 0
    peak_frame = 0
    seen_classes: set[str] = set()
    loop_resets = 0
    switched = False
    banner_text = ""
    banner_until = -1.0
    started = time.time()
    last_counts: Counter = Counter()
    last_boxes = None

    current_classes = classes
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(current_classes))]

    try:
        while True:
            if simulate:
                t = frames_done / fps
                if t >= duration:
                    break
                frame = make_sim_frame(t)
            else:
                ok, frame = cap.read()
                if not ok:
                    if args.loop and not is_webcam and duration is not None:
                        # Loop back to the start until --duration is reached.
                        cap.release()
                        cap = open_capture(source)
                        loop_resets += 1
                        t_now = frames_done / fps
                        events.log(t_now, "LOOP RESET back to start of clip")
                        ok, frame = cap.read()
                        if not ok:
                            break
                    else:
                        break
                t = frames_done / fps

            frames_done += 1

            # Prompt switch (time-based, mid-video).
            if (classes2 is not None and not switched
                    and t >= switch_at):
                model.set_classes(classes2)
                current_classes = classes2
                colours = [PALETTE[i % len(PALETTE)]
                           for i in range(len(current_classes))]
                switched = True
                last_boxes = None
                last_counts = Counter()
                banner_text = ("PROMPTS CHANGED: " + ", ".join(classes2))
                banner_until = t + 2.5
                events.log(t, "PROMPT SWITCH to ["
                           + ", ".join(classes2) + "]")
                print(f"  ... prompt switch at {t:.1f}s: "
                      f"{', '.join(classes2)}")

            # Inference (every Nth frame; boxes are held between rounds).
            if (frames_done - 1) % args.detect_every == 0:
                result = model.predict(frame, conf=args.conf,
                                       imgsz=args.imgsz,
                                       verbose=False)[0]
                last_boxes = result.boxes
                live_counts = draw_detections(frame, last_boxes,
                                              current_classes, colours)
                last_counts = live_counts
            else:
                live_counts = draw_detections(frame, last_boxes,
                                              current_classes, colours)

            now_total = int(sum(live_counts.values()))
            total_per_class.update(live_counts)
            for name in live_counts:
                frames_with_class[name] += 1
                if name not in seen_classes:
                    seen_classes.add(name)
                    events.log(t, f"FIRST SEEN {name}")
            if now_total > peak_simultaneous:
                peak_simultaneous = now_total
                peak_frame = frames_done

            set_label = ""
            if classes2:
                set_label = ("PROMPT SET 2/2" if switched
                             else f"PROMPT SET 1/2 - switch at "
                                  f"{switch_at:.1f}s")
            draw_count_panel(frame, current_classes, colours, live_counts,
                             now_total, set_label)
            if banner_text and t <= banner_until:
                draw_switch_banner(frame, banner_text)
            writer.write(frame)

            if (not simulate and not is_webcam and total_frames
                    and frames_done % 150 == 0):
                print(f"  ... {frames_done} frames "
                      f"({frames_done / total_frames:.0%})", flush=True)
            if duration is not None and not simulate and not is_webcam \
                    and t >= duration:
                break

            if not args.no_display:
                cv2.imshow("YOLO-World Open-Vocabulary Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("Stopped by user.")
                    events.log(t, "STOPPED BY USER (Q/Esc)")
                    break
    finally:
        if cap is not None:
            cap.release()
        writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.time() - started
    video_seconds = frames_done / fps if fps else 0.0

    summary_lines = [
        "Open-Vocabulary Detection (YOLO-World) - run summary",
        f"Source: {source_label}",
        f"Frames processed : {frames_done}",
        f"Video length     : {video_seconds:.1f} s",
        f"Processing time  : {elapsed:.1f} s"
        + (f" ({frames_done / elapsed:.1f} fps)" if elapsed > 0 else ""),
        f"Prompt set 1     : {', '.join(classes)}",
    ]
    if classes2:
        summary_lines.append(
            f"Prompt set 2     : {', '.join(classes2)} "
            f"(switched at {switch_at:.1f} s, "
            f"{'switched' if switched else 'NOT reached'})")
    if loop_resets:
        summary_lines.append(f"Loop resets      : {loop_resets}")
    summary_lines.append("Detections per class (instances across all frames):")
    seen_names: set[str] = set()
    for name in list(classes) + (list(classes2) if classes2 else []):
        if name in seen_names:
            continue
        seen_names.add(name)
        summary_lines.append(
            f"  {name:<22} {total_per_class.get(name, 0):>6}   "
            f"(present in {frames_with_class.get(name, 0)} frames)")
    summary_lines += [
        f"Peak simultaneous objects: {peak_simultaneous} "
        f"(frame {peak_frame})",
        f"Annotated video saved to: {output}",
        f"Event log: {events_path}",
    ]
    summary_text = "\n".join(summary_lines)

    print("\n================ SUMMARY ================")
    print(summary_text)
    print("=========================================")

    events.log(video_seconds, "END "
               + f"frames={frames_done} peak={peak_simultaneous} "
               + (f"switch={'yes' if switched else 'no'}"
                  if classes2 else "single prompt set"))
    events.close()
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(summary_text + "\n")
    print(f"Summary saved to: {summary_path}")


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
    p.add_argument("--classes2", default=None,
                   help="Second prompt set for a live mid-video switch, "
                        "e.g. \"yellow taxi,traffic light,backpack\". "
                        "Requires --switch-at (defaults to 15 s).")
    p.add_argument("--switch-at", type=float, default=None,
                   help="Video time in seconds at which to switch to "
                        "--classes2 (default: 15).")
    p.add_argument("--simulate", action="store_true",
                   help="Run on a rendered street scene instead of a video "
                        "(internal logic check only -- never a demo).")
    p.add_argument("--output", default="open_vocab_output.mp4",
                   help="Where to save the annotated video "
                        "(default: open_vocab_output.mp4).")
    p.add_argument("--events-log", default=None,
                   help="Timestamped event log path (default: alongside the "
                        "output video, <output>_events.log).")
    p.add_argument("--summary", default=None,
                   help="End-of-run summary text path (default: alongside "
                        "the output video, <output>_summary.txt).")
    p.add_argument("--conf", type=float, default=CONFIDENCE,
                   help=f"Confidence threshold (default: {CONFIDENCE}).")
    p.add_argument("--imgsz", type=int, default=IMAGE_SIZE,
                   help=f"Inference image size (default: {IMAGE_SIZE}).")
    p.add_argument("--detect-every", type=int, default=1,
                   help="Run inference every Nth frame, holding boxes "
                        "between rounds (default: 1 = every frame).")
    p.add_argument("--loop", action="store_true",
                   help="Loop the video until --duration is reached.")
    p.add_argument("--duration", type=float, default=None,
                   help="Stop after this many video seconds (simulation "
                        "default: 30).")
    p.add_argument("--no-display", action="store_true",
                   help="Do not open the preview window (batch/headless use).")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
