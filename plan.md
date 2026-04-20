# VSR Inference Preprocessing — Implementation Plan

**Your role:** Produce valid, normalized lip-ROI tensors from raw video so the model builder can feed them into the VSR model.  
**Not your role:** Feature extraction (CNN/HOG), augmentation, training data, HDF5 output, model architecture.

---

## What You Need to Coordinate With the Model Builder First

Before writing any code, agree on these output contract questions:

- [ ] **Output shape**: `(T, H, W, C)` — what T (frames per window)? What H×W? Grayscale or RGB?
  - Paper default: `(29, 96, 96, 1)` float32 grayscale
- [ ] **Normalization**: Does the model expect z-score normalized values, or raw [0, 1] floats?
  - Paper default: z-score using pre-computed per-channel mean/std
- [ ] **Delivery format**: Does the model read a numpy array live (same process), or a file, or a socket/stream?
- [ ] **Frame rate**: 25 fps assumed — confirm this matches training data.

---

## Modules You Will Implement

### Stage 1 — `stream_reader.py`

**What it does:** Opens a video file or webcam and yields frames at a fixed FPS.

**Inputs:** File path (string) or camera index (int, e.g. `0`)  
**Outputs:** `(frame_bgr, timestamp_ms)` tuples — one per frame

**Tasks:**
- [ ] Use `cv2.VideoCapture` to open the source
- [ ] Measure wall-clock time between yields to enforce 25 fps (drop frames if source is faster, do not duplicate if slower)
- [ ] Attach a timestamp (ms from video start) to each frame
- [ ] Handle source-not-found gracefully (clear error message)

**Dependencies:** OpenCV (`cv2`)

---

### Stage 2 — `face_localizer.py`

**What it does:** Given a frame, returns the lip bounding box and key landmark points.

**Inputs:** `frame_bgr` — one frame as a NumPy array (H×W×3 uint8)  
**Outputs:**
- `LipBBox`: `(x, y, w, h, confidence)` — the lip region bounding box
- `landmarks`: array of 2D pixel coordinates for the 41 lip points

**Tasks:**
- [ ] Initialize MediaPipe FaceMesh with `refine_landmarks=True`
- [ ] Convert BGR frame to RGB before passing to MediaPipe (it requires RGB)
- [ ] Extract the 41 lip landmark indices from the 468 MediaPipe points:
  - Outer contour: `[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]`
  - Inner contour: `[191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]`
  - Alignment anchors: `[61, 291, 0, 17]` (left corner, right corner, nasal base, chin tip)
- [ ] Compute bounding box from min/max of landmark x/y + 20% padding on each edge
- [ ] Clamp bounding box to frame boundaries (prevent out-of-bounds crop)
- [ ] If MediaPipe confidence < 0.75: fall back to dlib 68-point detector (points 48–67 are lips)
  - dlib fallback is slower (~25 ms) but more robust under partial occlusion
- [ ] If no face detected for ≤3 consecutive frames: reuse last valid bbox
- [ ] If no face detected for >3 consecutive frames: mark frame as invalid, skip it

**Dependencies:** `mediapipe`, `dlib` (optional fallback), `opencv-python`

---

### Stage 3 — `lip_cropper.py`

**What it does:** Takes a frame + landmark points and produces a stabilized 96×96 lip crop.

**Inputs:** `frame_bgr`, `LipBBox`, `landmarks`  
**Outputs:** `crop` — NumPy array (96, 96, 3) uint8

**Tasks:**
- [ ] Use the 4 alignment anchors (left corner 61, right corner 291, nasal base 0, chin tip 17) to compute an affine transform:
  - Map source anchor positions → fixed target positions in 96×96 space:
    - Left corner → (16, 48)
    - Right corner → (80, 48)
    - Top center → (48, 20)
    - Bottom center → (48, 76)
  - Use `cv2.estimateAffinePartial2D` (rotation + scale only, no shear) with LMEDS
  - Apply with `cv2.warpAffine` at output size 96×96
- [ ] Fallback: if affine estimation fails (fewer than 4 valid landmarks), do a simple `cv2.resize` of the raw bounding box crop
- [ ] Optionally convert to grayscale using BT.601 weights: `L = 0.299R + 0.587G + 0.114B`
  - This is NOT a simple average — use the weighted formula or `cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`

**Dependencies:** `opencv-python`, `numpy`

---

### Stage 4 — `temporal_segmenter.py`

**What it does:** Buffers individual crops and emits a window of T consecutive frames when ready.

**Inputs:** one `crop` (96×96) per call  
**Outputs:** `window` — NumPy array (T, 96, 96, C) when buffer is full; `None` otherwise

**Tasks:**
- [ ] Use `collections.deque(maxlen=T)` as a ring buffer (T=29 by default)
- [ ] On each call: append the new crop, increment a counter
- [ ] When buffer is full AND `frames_since_last_emit >= stride` (stride=10): emit the window
- [ ] Reset `frames_since_last_emit = 0` after each emit

> **Note:** The stride=10 / window=29 values should be confirmed with the model builder — they must match what was used during training.

**Dependencies:** `numpy`, standard library (`collections`)

---

### Stage 5 — `normalizer.py`

**What it does:** Converts a uint8 window to a normalized float32 tensor.

**Inputs:** `window` — (T, 96, 96, C) uint8  
**Outputs:** `tensor` — (T, 96, 96, C) float32, values approximately in [-3, 3]

**Tasks:**
- [ ] Divide by 255.0 to get [0, 1] range
- [ ] Apply z-score: `x_norm = (x - mean) / (std + 1e-6)`
  - `mean` and `std` are pre-computed constants loaded from a file (e.g. `stats.npz`)
  - These stats are computed from the training dataset by the model builder — **they will give you this file**
- [ ] If no stats file is provided yet: use a simple [0,1] → [-1,1] rescale as a placeholder: `x_norm = x / 255.0 * 2 - 1`
- [ ] Ensure output dtype is `float32`

**Dependencies:** `numpy`

---

## Output to the Model Builder

Once all stages are connected, the pipeline delivers:

```
tensor: np.ndarray, shape (29, 96, 96, 1), dtype float32
```

This is handed off to the model. The exact handoff mechanism (function call, file, queue) is TBD with the model builder.

---

## Minimal Pipeline Integration (`pipeline.py`)

A single script that wires all stages together:

```python
reader    → face_localizer → lip_cropper → temporal_segmenter → normalizer → [output]
```

Run modes:
- **File mode**: process a video file end-to-end
- **Live mode**: process webcam stream frame-by-frame

---

## Dependency List

```
opencv-python
mediapipe
dlib          # optional, for fallback detection
numpy
```

---

## What Is NOT Your Responsibility

- Data augmentation (temporal stretch, frame dropout, flipping) — training pipeline only
- CNN/HOG/pixel feature extraction — model builder decides
- HDF5 / NPZ output files — not needed for inference
- Viseme label mapping — model builder handles labels
- Model architecture, training, evaluation
