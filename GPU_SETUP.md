# GPU & Hardware Setup Guide (Intel Arc XPU, NVIDIA CUDA, Apple MPS, CPU)

This guide explains how to install and configure **Leather Defect Plotter** on **Intel Arc XPU**, **NVIDIA CUDA**, **Apple Silicon GPU (MPS)**, or **CPU**.

---

## How Device Selection Works

Device selection is handled in [device.py](experiments/core/device.py) and configured in [default.yaml](experiments/configs/default.yaml):

```yaml
device:
  preferred: "xpu"
  dtype: "float16"
  fallback_dtype: "float32"
  unload_between_stages: true
```

- When `preferred` is `"xpu"` or `"cuda"` and that backend is unavailable, `select_device()` automatically falls back to the best available device (`xpu` → `cuda` → `cpu`).
- **Important for macOS:** Automatic fallback (`select_device(None)`) checks `xpu`, then `cuda`, then `cpu`—it does **not** auto-select `mps` unless `preferred: "mps"` is explicitly set in `experiments/configs/default.yaml`.
- `preferred_dtype()` uses `float16` on `xpu` and `cuda`, and `float32` on `mps` and `cpu`.

---

## 1. Intel Arc XPU (Linux / Windows)

`requirements.txt` is pre-configured for Intel Arc XPU:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify XPU is detected:

```bash
.venv/bin/python -c "import torch; print('xpu:', hasattr(torch, 'xpu') and torch.xpu.is_available())"
```

Keep `preferred: "xpu"` in [default.yaml](experiments/configs/default.yaml). For 14–16 GB VRAM systems, leave `unload_between_stages: true` for CLI benchmarks so heavy stages unload sequentially.

---

## 2. NVIDIA CUDA (Linux / Windows)

Do **not** install the Intel XPU PyTorch wheel on a CUDA machine. Instead, install PyTorch for your CUDA version first, then install the remaining dependencies without the XPU index line:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Example for CUDA 12.4 (adjust cu121/cu124/cu126 for your NVIDIA driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install remaining packages (skipping the --extra-index-url xpu line and torch/torchvision):
grep -vE "^(--extra-index-url|torch|torchvision)" requirements.txt | pip install -r /dev/stdin
```

Verify CUDA is detected:

```bash
.venv/bin/python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

Update `experiments/configs/default.yaml`:

```yaml
device:
  preferred: "cuda"
```

*(Even without editing `default.yaml`, `select_device("xpu")` will warn/skip unavailable XPU and automatically select `cuda:0`.)*

---

## 3. Apple Silicon GPU — MPS (macOS)

On macOS (`arm64` M1/M2/M3/M4), install standard PyTorch from PyPI (do **not** use the `--extra-index-url https://download.pytorch.org/whl/xpu` line):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

pip install torch torchvision
grep -vE "^(--extra-index-url|torch|torchvision)" requirements.txt | pip install -r /dev/stdin
```

Verify MPS is available:

```bash
.venv/bin/python -c "import torch; print('mps:', torch.backends.mps.is_available())"
```

To use the Apple GPU instead of CPU, edit `experiments/configs/default.yaml`:

```yaml
device:
  preferred: "mps"
```

Launch the GUI as usual:

```bash
.venv/bin/python experiments/run_gui.py --port 8001
```

---

## 4. CPU-Only Setup

If no GPU is available:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
grep -vE "^(--extra-index-url)" requirements.txt | pip install -r /dev/stdin
```

Set `preferred: "cpu"` in `experiments/configs/default.yaml` (or leave it as-is—unavailable `xpu`/`cuda` falls back to `cpu` automatically). For faster CPU runs, use the **`fast_anomaly`** or **`baseline`** presets in the GUI.

---

## 5. Model Weights & Gated Models Checklist

- **`checkpoint_best_total-2.pth` (`137 MB`)**: Must be placed in the root of `Leather-Defect-Plotter/` (if cloning from GitHub, ensure Git LFS is installed or download the checkpoint separately).
- **Gated `facebook/sam3` model**: Presets `ungated`, `fast_anomaly`, `baseline`, and **Order Nesting** (`sam2` / `lab` hide modes) work without a Hugging Face token. If you use `sam2_sam3` or `sam3_hybrid`, log in with your own Hugging Face account that has access to `facebook/sam3`:

```bash
.venv/bin/hf auth login
```
