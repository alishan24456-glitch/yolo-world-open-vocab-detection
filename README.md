# Open-Vocabulary Object Detection (YOLO-World)

**Type what you want to find — the model finds it. No retraining, no dataset, no labelling.**

This is queue project **#52a — open-vocabulary-detection** (Trending-Gap Block): text-prompt detection of ANY object, YOLO-World style. It is distinct from `vision-language-video-search` — that project scores whole frames to *search* a video; this one draws boxes for typed classes, live, with no retraining.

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
- 🔀 **Live prompt switching** — a second prompt set (`--classes2` + `--switch-at`) swaps what the model looks for mid-video, no restart
- 🎭 **Simulation mode** (`--simulate`) — a rendered street scene through the same detect + draw path, for internal logic checks
- 🎬 **Any video source** — file-picker dialog, webcam, or a video file path
- 🖥️ **Runs directly from Windows CMD** — double-click friendly argument handling, no code edits needed
- 📊 **Live per-class count panel** drawn on the video, plus boxes with class name and confidence
- 💾 **Annotated output video** written automatically
- 📝 **Timestamped event log + summary text** written next to the output video
- 📈 **End-of-run summary** — frames processed, detections per class, frames each class appeared in, peak simultaneous objects
- 💻 **CPU-friendly defaults** — `yolov8s-worldv2` at `imgsz 640`, `conf 0.25` (raise `--conf` for busy scenes)

---

## Installation

```bash
git clone https://github.com/alishan24456-glitch/yolo-world-open-vocab-detection.git
cd yolo-world-open-vocab-detection
pip install -r requirements.txt
```

The model weights (`yolov8s-worldv2.pt`, ~26 MB, plus the text-encoder weights) download automatically on the first run — the weights file is deliberately NOT in the repo: at 25.9 MB it is over GitHub's 25 MB web-upload cap, and `.gitignore` excludes `*.pt` and `weights/`. Run the script from this directory so it finds the cached weights; on a fresh machine Ultralytics fetches them once and caches them. Verified on this build: the model loads from the local `yolov8s-worldv2.pt` plus the cached `weights/clip/ViT-B-32.pt` (338 MB, also git-ignored).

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

### 5. Live prompt switching — same footage, new words, new boxes

```bash
python open_vocab_detector.py --source street.mp4 \
    --classes "person,car,bus,truck" \
    --classes2 "taxi,traffic light,backpack,bicycle" --switch-at 8
```

At the switch time the model swaps prompt sets mid-video (a banner flashes on screen and the switch is written to the event log). No retraining, no restart — this is the demo's centrepiece.

### 6. Simulation mode (internal logic check only — never a demo)

```bash
python open_vocab_detector.py --simulate
python open_vocab_detector.py --simulate --classes "person,car,traffic cone,backpack" --duration 30
```

Renders a street scene (walking figures, cars, a traffic cone, a backpack) and feeds those rendered frames through the same YOLO-World detect + draw path as real footage, so the pipeline is verified end to end. The simulation is judged through the rendered pixels only — no ground-truth boxes leave the renderer. Demos are always rendered from real footage; the simulation render is never delivered as one.

### Options

| Argument      | Default                  | Description                                             |
|---------------|--------------------------|---------------------------------------------------------|
| `--source`    | *(picker)*               | `pick`, a webcam index (`0`), or a video file path      |
| `--classes`   | `person, car, bus, …`    | Comma-separated text prompts to detect                  |
| `--classes2`  | —                        | Second prompt set for a live mid-video switch           |
| `--switch-at` | `15`                     | Video time (s) at which to switch to `--classes2`       |
| `--simulate`  | off                      | Rendered street scene instead of a video file           |
| `--output`    | `open_vocab_output.mp4`  | Path of the annotated output video                      |
| `--events-log`| `<output>_events.log`    | Timestamped event log (first-seen, switches, loop resets) |
| `--summary`   | `<output>_summary.txt`   | End-of-run summary text                                 |
| `--conf`      | `0.25`                   | Confidence threshold                                    |
| `--imgsz`     | `640`                    | Inference size (raise for small/distant objects)        |
| `--detect-every` | `1`                   | Run inference every Nth frame, holding boxes between rounds |
| `--loop`      | off                      | Loop the video until `--duration` is reached            |
| `--duration`  | —                        | Stop after this many video seconds (sim default: 30)    |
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

## Demo — verified 3 December 2026

Real-footage demo: a New York City intersection (Mixkit video 4272, "Traffic light directing traffic", 1280×720, 30 fps, 26.7 s, used in full, no looping) — yellow taxi cabs, parked cars, pedestrians crossing, a traffic light that changes green → amber → red, and a black box truck. Free-license Mixkit footage; the clip is fresh, never used by any earlier project. (Note: Pexels discovery was blocked on this run — the Pexels search page fetch failed and the search index returns no Pexels video pages — so a free-license Mixkit clip was used instead; see `project-demos/real-footage/raw/SOURCES.md` entry 43.)

The demo shows **live prompt switching**: prompt set 1 runs 0–8 s, then the model swaps to prompt set 2 for the rest of the clip — same footage, new words, new boxes, with a "PROMPTS CHANGED" banner on screen.

| Prompt set | Prompts | Result (instances / frames present) |
|---|---|---|
| 1 (0–8 s) | person, car, bus, truck | person 1,024 / 240 · car 1,224 / 240 · bus 0 / 0 · truck 240 / 240 |
| 2 (8–26.7 s) | taxi, traffic light, backpack, bicycle | taxi 443 / 437 · traffic light 194 / 118 · backpack 166 / 150 · bicycle 0 / 0 |

Full run: 801 frames, 26.7 s, peak 13 simultaneous objects (frame 9), processing 3.9 fps on CPU (`imgsz 960`, inference every 2nd frame). Demo: `files/project-demos/open-vocabulary-detection-demo.mp4` (+ H.264 LinkedIn copy in `linkedin-h264/`, codec-verified h264), event log and summary alongside. Frames inspected at 4 s (set 1), 8.5 s (switch banner), 18 s, 20 s and 25 s (set 2).

What the demo honestly shows: `car` and `person` fire on every set-1 frame; the black box truck reads as `truck` in all 240 set-1 frames; after the switch, `taxi` tracks the yellow cabs, `traffic light` boxes the signal (intermittently — see limits), and `backpack` finds the crossing man's backpack at 0.54. What it does **not** show: `bus` never fires (there is no bus in the clip — correct negative); `bicycle` never fires (no bicycles — the model does not hallucinate one); the prompt `yellow taxi` was probed and never fires, while plain `taxi` does — colour adjectives can weaken grounding, so the demo uses `taxi`.

Simulation check (internal logic only, never a demo): the rendered street scene, 30 s / 900 frames, prompts `person, car, traffic cone, backpack` — person 1,608 (816 frames), car 1,158 (728 frames), traffic cone 12 (12 frames), backpack 0, peak 6. The model reads the drawn figures and cars as real objects through the same pipeline; the drawn backpack never grounds.

## Output

The annotated video contains:

- A coloured bounding box per detection, labelled `class + confidence`
- A top-left panel with the **live count of every requested class** in the current frame and the total, plus which prompt set is active
- A **"PROMPTS CHANGED" banner** for 2.5 s after a prompt switch

On completion the terminal prints a summary like the verified run's:

```
================ SUMMARY ================
Frames processed : 801
Video length     : 26.7 s
Prompt set 1     : person, car, bus, truck
Prompt set 2     : taxi, traffic light, backpack, bicycle (switched at 8.0 s, switched)
Detections per class (instances across all frames):
  person                   1024   (present in 240 frames)
  car                      1224   (present in 240 frames)
  bus                         0   (present in 0 frames)
  truck                     240   (present in 240 frames)
  taxi                      443   (present in 437 frames)
  traffic light             194   (present in 118 frames)
  backpack                  166   (present in 150 frames)
  bicycle                     0   (present in 0 frames)
Peak simultaneous objects: 13 (frame 9)
Annotated video saved to: open-vocabulary-detection-demo.mp4
=========================================
```

A timestamped event log (`*_events.log`: run start, first-seen per class, prompt switch, loop resets) and the same summary as text (`*_summary.txt`) are written next to the output video.

---

## Tech stack

- **YOLO-World v2** (`ultralytics` `YOLOWorld`) — open-vocabulary detection
- **OpenCV** — video I/O, drawing, preview window
- **NumPy** — frame handling
- **Tkinter** — built-in file-picker dialog (no extra install)

---

## Notes & honest limits

- Open-vocabulary models trade a little precision for enormous flexibility: expect slightly noisier boxes than a model trained specifically on your classes. For production-grade counting of one fixed thing, a custom-trained YOLO model is still the right tool — this script is how you prototype, demo, and handle *new* requests instantly.
- Colour prompts ("red bus") work, but depend on lighting and how distinctive the colour is in the footage. Measured on the demo clip: `yellow taxi` never fires while plain `taxi` fires in 437/561 frames — adding the colour adjective weakened the grounding, so use the plain noun first and add the colour only if it still fires.
- **Duplicate boxes:** the traffic light sometimes draws two near-identical boxes (with colliding labels) — a YOLO-World NMS quirk on that object, visible at 8.5 s in the demo.
- **Labels depend on inference size:** at `imgsz 640` the black box truck at the top of the demo clip reads as `bus`; at `imgsz 960` (used for the demo) it reads as `truck`. The same prompt can label the same object differently at different sizes.
- **Intermittent grounding:** `traffic light` fires in only 118/561 set-2 frames — it drops out whenever the taxi sits directly behind the signal housing, and a `taxi` box sometimes swallows the housing with the cab. `taxi` itself misses a few frames at ~10 s while passing behind the light pole.
- **Correct negatives are a feature:** `bus` and `bicycle` score 0 on this clip because neither is in it — the model does not invent them.
- On CPU, expect a few frames per second at `imgsz 640` with the small model — fine for recorded video; for real-time webcam use, a GPU helps. Measured on this shared CPU: ~0.2–0.5 s per inference at `imgsz 640`, ~0.4–0.6 s at `imgsz 960` (the demo used `imgsz 960` with inference every 2nd frame: 3.9 fps overall).
- Simulation limits: the drawn backpack never grounds as `backpack`, and the white-shirt figure is missed in some frames (low contrast against the pavement). The simulation verifies the pipeline, not the drawings.

---

## Author

**Abdul Hanan — Computer Vision Developer**
GitHub: https://github.com/alishan24456-glitch

*Part of a portfolio of applied computer-vision projects: real-time detection and tracking, lane detection for self-driving simulators, people/vehicle counting, PPE safety checks, driver-drowsiness detection, and instance segmentation — all built with Python, OpenCV, PyTorch and YOLO.*
