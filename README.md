# YOLO-World Open-Vocabulary Object Detection

**Type what you want to find — the model finds it. No retraining, no dataset, no labelling.**

A normal object detector (plain YOLOv8, SSD, Faster R-CNN) can only detect the fixed list of classes it was trained on — usually the 80 COCO categories. If a client needs *"red delivery van"*, *"cardboard box"*, *"worker with a helmet"* or *"traffic cone"*, a fixed-class model has no output for it at all. Getting one the classic way means collecting images, labelling them, and training a new model for every new request.

This project uses **YOLO-World**, an open-vocabulary detector. It connects a vision model to a text encoder, so you describe the objects in plain English and the model grounds those words in the video:

```bash
python open_vocab_detector.py --source street.mp4 --classes "person,red bus,traffic cone,backpack"
```

One command, any objects, on any video — with labelled boxes, a live per-class count panel, and an annotated output video.

![Demo](https://img.shields.io/badge/model-YOLO--World%20v2-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-green) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red)

---

## Why this matters commercially

- **New client request = new text prompt, not a new project.** A retailer asking for *"shopping cart"*, a warehouse asking for *"forklift"* and a traffic firm asking for *"white van"* are all served by the same script in minutes.
- **Attribute-specific detection.** Prompts can carry colours and types — *"red car"*, *"blue truck"*, *"delivery van"* — which fixed COCO models cannot separate.
- **Find things COCO never labelled.** Traffic cones, forklifts, excavators, wheelchairs, strollers, parcels, safety vests… if you can name it, you can try it.
- **Fast prototyping and quoting.** Run a client's sample clip with their own words before committing to a full custom-trained model.

---

## Features

- 🔤 **Open-vocabulary detection** with YOLO-World (`yolov8s-worldv2`) — arbitrary text prompts via `--classes`
- 🎬 **Any video source** — file-picker dialog, webcam, or a video file path
- 🖥️ **Runs directly from Windows CMD** — double-click friendly argument handling, no code edits needed
- 📊 **Live per-class count panel** drawn on the video, plus boxes with class name and confidence
- 💾 **Annotated output video** written automatically
- 📈 **End-of-run summary** — frames processed, detections per class, frames each class appeared in, peak simultaneous objects
- 💻 **CPU-friendly defaults** — `yolov8s-worldv2` at `imgsz 640`, `conf 0.25` (raise `--conf` for busy scenes)

---

## Installation

```bash
git clone https://github.com/alishan24456-glitch/yolo-world-open-vocab-detection.git
cd yolo-world-open-vocab-detection
pip install -r requirements.txt
```

The model weights (`yolov8s-worldv2.pt`, ~26 MB, plus the text-encoder weights) download automatically on the first run.

**Requirements:** Python 3.9+, `ultralytics`, `opencv-python`, `numpy`. No GPU required.

---

## Usage

### 1. File picker (easiest)

```bash
python open_vocab_detector.py
```

Running with no arguments opens a file-picker dialog — choose any video. The same picker opens explicitly with:

```bash
python open_vocab_detector.py --source pick
```

### 2. Webcam

```bash
python open_vocab_detector.py --source 0
```

### 3. Video file

```bash
python open_vocab_detector.py --source traffic.mp4
```

### 4. Custom classes — the whole point

```bash
python open_vocab_detector.py --source street.mp4 --classes "person,red bus,traffic cone,backpack"
python open_vocab_detector.py --source warehouse.mp4 --classes "forklift,cardboard box,pallet,person"
python open_vocab_detector.py --source site.mp4 --classes "worker,helmet,excavator,truck" --conf 0.3
```

If `--classes` is omitted, the defaults are `person, car, bus, truck, motorcycle, bicycle`.

### Options

| Argument      | Default                  | Description                                             |
|---------------|--------------------------|---------------------------------------------------------|
| `--source`    | *(picker)*               | `pick`, a webcam index (`0`), or a video file path      |
| `--classes`   | `person, car, bus, …`    | Comma-separated text prompts to detect                  |
| `--output`    | `open_vocab_output.mp4`  | Path of the annotated output video                      |
| `--conf`      | `0.25`                   | Confidence threshold                                    |
| `--imgsz`     | `640`                    | Inference size (raise for small/distant objects)        |
| `--no-display`| off                      | Skip the preview window (batch processing)              |

Press **Q** or **Esc** in the preview window to stop early — the summary still prints and the video up to that point is saved.

---

## Example prompts buyers actually ask for

| Use case            | Example `--classes`                                              |
|---------------------|------------------------------------------------------------------|
| Retail analytics    | `person, shopping cart, shelf, checkout counter`                 |
| Traffic monitoring  | `car, red car, white van, truck, bus, motorcycle, traffic cone`  |
| Warehouse / logistics | `forklift, pallet, cardboard box, delivery truck, person`      |
| Construction safety | `worker, helmet, safety vest, excavator, crane`                  |
| Parking             | `car, empty parking space, licence plate` *(experimental)*       |
| Home / office       | `person, laptop, mobile phone, chair, dog`                        |

Tip: short, concrete noun phrases work best ("red bus", "delivery truck"). Very abstract prompts ("danger", "happiness") will not ground reliably — that is a property of the model, not the script.

---

## Output

The annotated video contains:

- A coloured bounding box per detection, labelled `class + confidence`
- A top-left panel with the **live count of every requested class** in the current frame and the total

On completion the terminal prints a summary like:

```
================ SUMMARY ================
Frames processed : 625
Classes requested: 6
Detections per class (instances across all frames):
  person                 6213   (present in 618 frames)
  car                     402   (present in 210 frames)
  ...
Peak simultaneous objects: 26 (frame 341)
Annotated video saved to: open_vocab_output.mp4
=========================================
```

---

## Tech stack

- **YOLO-World v2** (`ultralytics` `YOLOWorld`) — open-vocabulary detection
- **OpenCV** — video I/O, drawing, preview window
- **NumPy** — frame handling
- **Tkinter** — built-in file-picker dialog (no extra install)

---

## Notes & honest limits

- Open-vocabulary models trade a little precision for enormous flexibility: expect slightly noisier boxes than a model trained specifically on your classes. For production-grade counting of one fixed thing, a custom-trained YOLO model is still the right tool — this script is how you prototype, demo, and handle *new* requests instantly.
- Colour prompts ("red bus") work, but depend on lighting and how distinctive the colour is in the footage.
- On CPU, expect a few frames per second at `imgsz 640` with the small model — fine for recorded video; for real-time webcam use, a GPU helps.

---

## Author

**Abdul Hanan — Computer Vision Developer**
GitHub: https://github.com/alishan24456-glitch

*Part of a portfolio of applied computer-vision projects: real-time detection and tracking, lane detection for self-driving simulators, people/vehicle counting, PPE safety checks, driver-drowsiness detection, and instance segmentation — all built with Python, OpenCV, PyTorch and YOLO.*
