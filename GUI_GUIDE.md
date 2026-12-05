# Leather Defect Plotter — Web GUI & Settings Guide

This guide explains every section, preset, calibration control, and output view in the **Stop-Inspect-Plotter** Web GUI ([index.html](experiments/gui/templates/index.html)).

---

## Launching the GUI

From inside `Leather-Defect-Plotter/`:

```bash
.venv/bin/python experiments/run_gui.py --port 8001
```

Optional flags:
- `--host 0.0.0.0`: expose the GUI on your local network.
- `--port 8001`: change the HTTP port (default `8001`).
- `--no-browser`: start the server without opening a browser tab automatically.

---

## Top Status Bar

- **Device**: Active PyTorch compute backend (`XPU`, `CUDA`, `MPS`, or `CPU`).
- **Scale**: Active pixel-to-millimetre calibration (`px/mm` or `Homography`) and configured belt travel offset.
- **Models**: Currently cached preset in memory and current process RAM (RSS) usage.
- **Unload Models**: Frees loaded model weights from RAM/VRAM and clears the device cache.
- **Status pill**: Live progress and error/completion messages.

---

## Left Sidebar

### 1. Capture & Model

- **Image Source Tabs**
  - **Sample**: Choose any sample image from `sample_images/` (defaults to `gptALL.png`).
  - **Upload**: Upload a stopped-belt photo (`.png`, `.jpg`, `.jpeg`, `.webp`, `.avif`, `.bmp`).
  - **Camera**:
    - **Start Cam / Capture**: Uses your browser webcam (`navigator.mediaDevices.getUserMedia`). Stop the conveyor belt, then click **Capture**.
    - **USB index + Grab USB**: Captures a single frame from an OpenCV camera index (`0`, `1`, …) on the host machine.
- **Detection preset**
  - **`ungated`** *(Recommended)*: SAM 2.1 hide + topological holes + DINOv2 anomaly + GroundingDINO + RF-DETR + SAM 2.1 refinement + Layer-2 fusion gate.
  - **`sam2_sam3`**: SAM 2.1 hide + topological holes + SAM 3 concept segmentation + DINOv2 + RF-DETR + SAM 2.1 refinement. *(Requires Hugging Face access to `facebook/sam3`.)*
  - **`sam3_hybrid`**: SAM 3 hide + topological holes + SAM 3 concept segmentation + DINOv2 + RF-DETR + SAM 2.1 refinement. *(Requires `facebook/sam3` access.)*
  - **`fast_anomaly`**: Lab/Calibrated hide + topological holes + DINOv2 anomaly + RF-DETR + Layer-2 fusion gate (skips GroundingDINO and SAM 3 for faster passes).
  - **`baseline`**: Runs the unmodified `leather_defect_detector` RF-DETR baseline for side-by-side comparison.
- **Hide isolation**
  - **`auto`**: Uses each preset's default hide segmenter.
  - **`sam2`**: SAM 2.1 + GroundingDINO universal hide segmentation (best for dark hides or busy backgrounds).
  - **`sam3`**: SAM 3 concept-prompted hide segmentation.
  - **`calibrated`**: Uses your saved conveyor belt ROI, belt color, or empty-belt reference image (fastest; falls back to `lab` if no belt calibration is saved).
  - **`lab`**: Classical CIE Lab + GrabCut segmentation.
- **Advanced model options** *(optional overrides)*
  - **Clean reference hide**: Upload a defect-free leather image so DINOv2 scores anomalies against that reference instead of intra-hide self-similarity.
  - **RF-DETR conf** (default `0.20`): Minimum proposal confidence for RF-DETR.
  - **DINOv2 thresh** (default `0.55`): Anomaly heatmap threshold for DINOv2 blobs.
  - **SAM 3 thresh** (default `0.30`): Concept segmentation threshold for SAM 3.
  - **Fusion min conf** (default `0.45`): Minimum confidence for single-source detections in the Layer-2 fusion gate.
- **Inspect & Generate G-Code**: Runs the selected pipeline and updates all inspection, toolpath, and G-code views.

---

### 2. Plotter & Belt Offset

Settings here are saved in `experiments/gui/calibration_profile/`. Clicking **Save** persists them and regenerates G-code immediately without re-running the AI.

- **Scale (px/mm)**: Top-down camera resolution (default `2.0`). Ignored when a 4-point homography is active.
- **Belt $\Delta X$ / $\Delta Y$ (mm)**: Physical conveyor advance distance from the camera zone origin `(0, 0)` to the downstream out-of-view plotter origin `(0, 0)`.
- **Bed Width / Bed Height (mm)**: Usable plotter bed travel limits (default `600 × 600 mm`).
- **Origin, axes, homography & belt mask**
  - **Plotter X / Y offset (mm)**: Fine origin adjustment added after belt travel.
  - **Swap X/Y, Flip X, Flip Y**: Adjusts axis orientation between camera coordinates and plotter axes before adding belt travel and plotter offset.
  - **Target W / H (mm) + `4-Pt Homography` / `Clear Homog`**:
    1. Enter the physical width and height (mm) of a rectangular calibration target in the image.
    2. Click **4-Pt Homography**, then click its **4 corners clockwise** (`Top-Left → Top-Right → Bottom-Right → Bottom-Left`) on the **Inspection** canvas.
    3. Click **Clear Homog** to return to scalar `px/mm`.
  - **Belt ROI (4 pts)**: Click 4 corners around the active conveyor belt to mask out surrounding machinery.
  - **Pick Belt Color**: Click a uniform belt/mat area in the image to sample its RGB color for `calibrated` hide isolation.
  - **Empty belt photo**: Upload an image of the empty conveyor belt for background differencing.
- **Save / Reset**: Save the active calibration or reset all calibration settings to defaults.

---

### 3. G-Code Options

Changing any option automatically regenerates the G-code for the current job (or click **Update G-Code**).

- **Pen / tool mode**
  - **`z_axis`**: Uses `G0 Z<up>` and `G1 Z<down>` moves.
  - **`servo_m3`**: Uses `M3 S<on>` and `M5` spindle/servo commands.
  - **`laser_m3`**: Uses `M3 S<on>` and `M5` commands for laser/solenoid markers.
- **Mark style**: `Outline`, `Outline + X`, `Crosshair (X)`, or `Circle`.
- **Margin (mm)**: Outward polygon expansion around each defect outline (default `2.0 mm`).
- **Feedrates, Z/S & path tuning**
  - **Cross / Circle (mm)**: Radius/half-size for `Circle` and `Crosshair` marks.
  - **Rapid (mm/min)** / **Mark (mm/min)**: Travel (`G0`) and marking (`G1`) feedrates.
  - **Z Up / S Off** & **Z Down / S On**: Z heights (in `z_axis` mode) or S PWM values (in `servo_m3` / `laser_m3` mode).
  - **Shortest path**: Nearest-neighbor ordering of defects to minimize travel distance.
  - **Clamp to bed**: Clamps coordinates inside `[0..Bed Width, 0..Bed Height]`.
  - **Return X0 Y0**: Appends a final return-to-origin move.

---

## Right Workspace

### Summary Bar
Displays **Status** (`CLEAN` / `DEFECT_FOUND`), **Defects** count, **Usable** leather percentage, **Hide** method & area %, and **Time / Mem** (latency and peak device memory).

### Viewer Tabs
- **Inspection**: Annotated HUD showing the hide boundary, defect polygons, labels, and centroids (also used for clicking calibration points).
- **Anomaly Map**: DINOv2 surface anomaly heatmap overlay (available on hybrid presets).
- **Plotter Bed**: 2D preview of the plotter bed, travel moves, and marking paths.
- **G-Code**: Generated GRBL/Marlin G-code with **Download .gcode**, **Copy**, and **JSON** (`targets.json`) export buttons.
- **Order Nesting**: Uncertainty-propagated cutting placement demo using `N`-pass MC-Dropout variance and production order grade profiles (`ORD-AUTO-001`, `ORD-FURN-002`, `ORD-FASH-003`, `ORD-FOOT-004`):
  - **View Mode**: Choose **Compare Two Orders** (side-by-side 2×2 grid + instant `Show:` toggle for `2×2 Comparison`, `Only <Strict>`, or `Only <Permissive>`) or **Single Order Only** (full-resolution layout for one order).
  - **MC Passes (N)** & **Dropout (p)**: Number of stochastic forward passes and decoder dropout rate.
  - **Automatic Inspection Defect Reuse**: If you run **Inspect & Generate G-Code** on an image first and then run **Order Nesting** on the same image, all detected defects from that inspection (including SAM 3 / GroundingDINO scratches) are carried into the order severity and placement optimizer.

### Defects & Plotter Coordinates Table
Lists every detected defect with its **ID**, **Class**, **Conf**, contributing **Sources**, **Camera (mm)** centroid, **Plotter (mm)** centroid, **Area (mm²)**, and **Bed** bounds status.
