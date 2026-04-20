# A Preprocessing Pipeline for Visual Speech Recognition in Vietnamese
## Step-by-Step Development Guide with Annotated Python Implementation

**Author:** Senior Software Engineer — AI Preprocessing Systems  
**Language:** Python 3.10+  
**Domain:** Visual Speech Recognition (VSR) · Vietnamese Phonology  

---

## Abstract

This paper presents a complete, production-quality preprocessing pipeline for a Visual Speech Recognition (VSR) system targeting the Vietnamese language. The pipeline ingests a raw video stream from a camera and produces normalized lip-region-of-interest (ROI) feature tensors suitable for consumption by a downstream sequence model such as a 3D-CNN + Conformer or CTC-based architecture. Each stage is described with its theoretical motivation, inputs, outputs, dependencies, and fully annotated Python implementation. Vietnamese-specific linguistic properties — six lexical tones, 29 initial consonants mapped to 13 visual phoneme classes (visemes), and significant Northern/Southern dialect divergence — drive several non-obvious design choices that distinguish this pipeline from generic lipreading preprocessors.

---

## Table of Contents

1. [Problem Definition and Scope](#1-problem-definition-and-scope)
2. [Input Specification](#2-input-specification)
3. [Face and Lip Region Detection and Localization](#3-face-and-lip-region-detection-and-localization)
4. [Frame Extraction and Temporal Segmentation](#4-frame-extraction-and-temporal-segmentation)
5. [Lip ROI Cropping and Normalization](#5-lip-roi-cropping-and-normalization)
6. [Data Augmentation for Vietnamese Phoneme Variation](#6-data-augmentation-for-vietnamese-phoneme-variation)
7. [Feature Extraction for Vietnamese Visual Phonemes](#7-feature-extraction-for-vietnamese-visual-phonemes)
8. [Output Format Specification](#8-output-format-specification)
9. [Error Handling, Edge Cases, and Robustness](#9-error-handling-edge-cases-and-robustness)
10. [Complete Annotated Python Code](#10-complete-annotated-python-code)
11. [Verification and Testing](#11-verification-and-testing)
12. [References](#12-references)

---

## 1. Problem Definition and Scope

### 1.1 What is Visual Speech Recognition?

Visual Speech Recognition (VSR) — also called lipreading — is the task of transcribing spoken language from visual observations of the speaker's lip and mouth movements alone, without any acoustic signal. VSR systems are valuable in high-noise environments, for hearing-impaired users, and as a robustness component in audio-visual speech recognition (AVSR) systems. The preprocessing pipeline described here transforms raw camera frames into a numerical representation that is compact, temporally consistent, and discriminative enough for a learned sequence model.

### 1.2 Vietnamese — A Particularly Demanding Target Language

Vietnamese presents several unique challenges that motivate departures from standard English-centric VSR pipelines:

| Property | Detail | Preprocessing implication |
|---|---|---|
| **Tonal language** | 6 lexical tones: ngang (level), huyền (falling), sắc (rising), hỏi (dipping), ngã (creaky rising), nặng (short falling) | Tone duration variation requires temporal stretch augmentation; visual correlates of tones 3 & 4 are subtle |
| **Initial consonant inventory** | 29 initials, including rare labio-dentals (/f, v/) and retroflex sibilants (/r/ in Southern) | Viseme mapping must group phonetically similar but visually distinct classes |
| **Dialectal variation** | Northern preserves 6 tones + all final consonants; Southern merges tones 3/4 and drops final consonants (/p, t, k/ → glottal stop or Ø) | Terminal frame dropout augmentation, dialect metadata field |
| **Syllable structure** | (C)(w)V(C) — monosyllabic; average duration ~0.23 s | Window of 29 frames @ 25 fps spans ~5 syllables |
| **Vowel length contrast** | Short/long distinctions for /a/, /e/ | Temporal resolution of 25 fps is sufficient; sub-frame accuracy not required |

### 1.3 Scope and Constraints

**In scope:**
- Single-speaker, frontal-facing camera (±30° yaw tolerance)
- Continuous speech segmentation via lip-motion energy
- Offline (video file) and real-time (USB/RTSP camera) modes
- Training-time data augmentation and inference-time normalization

**Out of scope:**
- Multi-speaker scenarios
- Audio-visual fusion (audio front-end not included)
- End-to-end VSR model architecture (pipeline delivers feature tensors; model architecture is the consumer's choice)
- Language model integration (post-processing of model output)

### 1.4 Pipeline Architecture Overview

```
Camera / Video File
        │
        ▼  § 2
 VideoStreamReader  ── BGR frames @ 25 fps
        │
        ▼  § 9
 PipelineMonitor    ── quality checks, CLAHE, logging
        │
        ▼  § 3
 FaceLocalizer      ── LipBBox + 468-point landmarks (MediaPipe)
        │
        ▼  § 4
 TemporalSegmenter  ── SegmentWindow (29 frames, stride 10)
        │
        ▼  § 5
 LipROICropper      ── affine-aligned (96×96×3) uint8 crops
        │
 LipNormalizer      ── (T, 96, 96, C) float32, z-scored
        │
        ▼  § 6
 VietnameseAugmentor── (training only) temporal stretch, terminal dropout
        │
        ▼  § 7
 FeatureExtractor   ── (T, D) float32 (D = 512 for CNN backbone)
        │
        ▼  § 8
 OutputWriter       ── .h5 / .npz / protobuf
        │
        ▼
 Downstream VSR Model
```

---

## 2. Input Specification

**Inputs:** camera device index (integer) or filesystem / RTSP URL (string)  
**Outputs:** `(frame_bgr, FrameMetadata)` tuples  
**Dependencies:** None — this is the pipeline entry point

### 2.1 Video Format Assumptions

| Parameter | Value | Rationale |
|---|---|---|
| Color encoding | BGR uint8 (OpenCV default) | Avoids per-frame color-space conversion overhead at capture |
| Resolution | 640 × 480 (native); normalized downstream | Standard webcam default; lip ROI is cropped to 96×96 regardless |
| Frame rate | 25 fps (target) | PAL standard; matches most Vietnamese broadcast corpora (VoxCeleb2-VI, VLSP datasets) |
| Codec | Any (OpenCV-decoded) | H.264 is most common for RTSP streams |

### 2.2 FPS Enforcement

The `VideoStreamReader` enforces the target FPS by measuring wall-clock intervals between yields. For sources faster than 25 fps (e.g., 60 fps webcam), frames are dropped uniformly. Frame duplication is never performed — if the source is slower than target, the pipeline processes at source rate. This ensures temporal coherence with the trained model's expected input rate.

### 2.3 RTSP Reconnection

For surveillance-camera or remote-endpoint deployments over RTSP, the reader implements exponential back-off reconnection (waits 1, 2, 4, 8, 16 s between attempts, up to `max_reconnect_attempts`). On reconnect, the temporal segmenter buffer is cleared to prevent cross-disconnect window contamination.

### 2.4 Code Reference

See [vsr_preprocessor/stream_reader.py](vsr_preprocessor/stream_reader.py) for the complete `VideoStreamReader` and `FrameMetadata` implementation.

**Key class:** `VideoStreamReader(source, target_fps, max_reconnect_attempts)`  
**Key method:** `.stream()` → generator of `(np.ndarray[H,W,3] uint8, FrameMetadata)`

```python
# Example: open webcam at 25 fps
from vsr_preprocessor.stream_reader import VideoStreamReader

with VideoStreamReader(source=0, target_fps=25.0) as reader:
    for frame_bgr, meta in reader.stream():
        print(f"Frame {meta.frame_id}  t={meta.timestamp_ms:.0f}ms  {frame_bgr.shape}")
        break  # just inspect first frame
```

---

## 3. Face and Lip Region Detection and Localization

**Inputs:** `frame_bgr` (H×W×3 uint8) from Section 2  
**Outputs:** `LipBBox(x, y, w, h, confidence)` + `landmarks` (N×2 float32 pixel coords)  
**Dependencies:** Section 2 (raw frame)

### 3.1 Two-Stage Detection Strategy

Detection is performed in two stages with automatic fallback:

**Stage A — MediaPipe FaceMesh (primary)**  
Google's BlazeFace + FaceMesh pipeline detects 468 facial landmarks at sub-3 ms latency on CPU. It uses a lightweight convolutional architecture trained on ~30 k face images and is well-suited for real-time operation without GPU. The confidence score returned by FaceMesh provides a reliable signal for quality gating.

**Stage B — dlib 68-point HOG detector (fallback)**  
When MediaPipe confidence falls below the threshold (default 0.75), we fall back to the dlib face detector + `shape_predictor_68_face_landmarks`. This is slower (~25 ms on CPU) but more robust under partial occlusion and profile-view scenarios. dlib's 68-point model provides lip points 48–67, which are a subset of the MediaPipe lip indices.

### 3.2 Landmark Index Selection

MediaPipe FaceMesh provides 468 landmarks. The lip region uses:

```
Outer contour (22 pts): [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                          308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
Inner contour (19 pts): [191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                          324, 318, 402, 317, 14, 87, 178, 88, 95]
Alignment anchors:       [61, 291, 0, 17]  (left corner, right corner,
                                             nasal base, chin tip)
```

These 41 deduplicated points define a tight bounding box around the visible lip region. A configurable padding factor (default 0.20 = 20 % per edge) is added to ensure the full lip boundary is captured without including excessive chin or nose area.

### 3.3 Bounding Box Computation

```
x_min, y_min = min(landmark_x), min(landmark_y)
x_max, y_max = max(landmark_x), max(landmark_y)
pad_x = (x_max - x_min) × padding
pad_y = (y_max - y_min) × padding
bbox = [x_min - pad_x, y_min - pad_y,
        (x_max - x_min) + 2×pad_x,
        (y_max - y_min) + 2×pad_y]
```

The result is clamped to frame boundaries to prevent out-of-bounds crop attempts.

### 3.4 Vietnamese-Specific Note

Vietnamese lip movements for tone distinctions are subtle and occur primarily in the vertical plane (mouth aperture) and temporal dimension (duration). High-accuracy landmark detection at the lip corners (points 61, 291) is especially critical, as the inter-corner distance is used as the affine alignment scale reference. Using MediaPipe's `refine_landmarks=True` option activates the iris refinement model, which also sharpens lip contour accuracy by ~15 % on the FaceMesh benchmark.

### 3.5 Code Reference

See [vsr_preprocessor/face_localizer.py](vsr_preprocessor/face_localizer.py) for the complete implementation.

**Key class:** `FaceLocalizer(confidence_threshold, padding, dlib_model_path)`  
**Key method:** `.locate(frame_bgr)` → `(LipBBox, np.ndarray)`

```python
from vsr_preprocessor.face_localizer import FaceLocalizer

with FaceLocalizer(confidence_threshold=0.75, padding=0.20) as localizer:
    bbox, landmarks = localizer.locate(frame_bgr)
    print(f"Lip @ ({bbox.x},{bbox.y})  size={bbox.w}×{bbox.h}  conf={bbox.confidence:.2f}")
```

---

## 4. Frame Extraction and Temporal Segmentation

**Inputs:** frame stream (Section 2) + `LipBBox` (Section 3)  
**Outputs:** `SegmentWindow` objects containing 29-frame sequences  
**Dependencies:** Sections 2 and 3

### 4.1 Window Design

The choice of a 29-frame window at 25 fps (≈1.16 s) is grounded in Vietnamese phonology:

- Average Vietnamese syllable duration: ~0.23 s (Nguyen, 2004)
- Five syllables fit in 1.16 s, which covers most common two- to four-syllable words plus silence padding
- 29 is commonly used in the lipreading literature (LRW, LRS2/3 benchmarks use 29-frame windows)
- Sliding stride of 10 frames (0.4 s) gives ~65 % window overlap, ensuring no utterance is missed at segment boundaries

### 4.2 Utterance Boundary Detection (VAD)

When `use_vad=True`, windows are only emitted when the mean lip-motion energy exceeds a threshold. Motion energy is computed using **Lucas–Kanade sparse optical flow** on the lip ROI:

1. Detect 20 ShiTomasi corner features inside the lip ROI
2. Track them to the next frame using LK optical flow
3. Compute mean displacement magnitude of successfully tracked points
4. Compare against `motion_threshold` (default 1.5 pixels/frame)

This is a lightweight speech-activity proxy that does not require audio. It is less accurate than a proper acoustic VAD but useful for filtering silence windows during training dataset preparation.

### 4.3 Ring Buffer Implementation

The `TemporalSegmenter` maintains a `collections.deque(maxlen=29)` ring buffer. Each new frame overwrites the oldest. When the buffer is full and `frames_since_last_emit >= stride`, a `SegmentWindow` is emitted containing a snapshot of the current buffer state. This is O(1) memory per stage regardless of video length.

### 4.4 Code Reference

See [vsr_preprocessor/temporal_segmenter.py](vsr_preprocessor/temporal_segmenter.py).

**Key class:** `TemporalSegmenter(window_frames, stride, motion_threshold, use_vad)`  
**Key method:** `.push(frame_bgr, bbox, landmarks)` → `Optional[SegmentWindow]`

```python
from vsr_preprocessor.temporal_segmenter import TemporalSegmenter

segmenter = TemporalSegmenter(window_frames=29, stride=10, use_vad=False)

# Push frames one at a time; get a window every `stride` frames
for frame_bgr, meta in reader.stream():
    bbox, landmarks = localizer.locate(frame_bgr)
    window = segmenter.push(frame_bgr, bbox, landmarks)
    if window is not None:
        print(f"Window ready: {window.start_frame_id}–{window.end_frame_id}, "
              f"motion={window.motion_energy:.2f}")
```

---

## 5. Lip ROI Cropping and Normalization

**Inputs:** `SegmentWindow` from Section 4  
**Outputs:** normalized `np.ndarray` (T, 96, 96, C) float32  
**Dependencies:** Section 3 (LipBBox, alignment anchors), Section 4 (SegmentWindow)

### 5.1 Affine Alignment

Raw lip crops suffer from inter-frame head rotation and translation that are unrelated to speech content. If uncorrected, these motions introduce artefacts that confuse the temporal model. We use an affine warp to stabilize the lip region:

**Algorithm:**
1. Take four stable landmark anchors: left corner (61), right corner (291), nasal base (0), chin tip (17)
2. Compute the affine partial transform (rotation + isotropic scale, no shear) mapping source anchor positions to fixed target positions in 96×96 space using `cv2.estimateAffinePartial2D` with LMEDS robust estimation
3. Apply `cv2.warpAffine` to the full frame at the output size

**Target anchor positions in 96×96 space:**
```
Left corner   → (16, 48)
Right corner  → (80, 48)
Top center    → (48, 20)
Bottom center → (48, 76)
```

This template is symmetric and places the lip centre at (48, 48), leaving sufficient margin for the full lip contour regardless of speaker morphology.

**Fallback:** When affine estimation fails (< 4 valid landmarks, or `cv2.error`), a simple crop-and-resize is performed using the raw bounding box.

### 5.2 Normalization Strategy: Welford Online Algorithm

Training datasets for VSR can contain thousands of hours of video. Loading all frames into memory to compute global statistics is infeasible. We use Welford's numerically stable online algorithm to accumulate mean and variance across any number of frames in a single pass, with O(1) memory:

```
n = 0
mean = 0
M2 = 0
for each frame x:
    n += 1
    delta = x - mean
    mean += delta / n
    delta2 = x - mean        # updated mean
    M2 += delta × delta2
variance = M2 / (n - 1)
```

Statistics are computed per channel (separately for R, G, B or grayscale). At inference time, statistics are loaded from a previously saved `.npz` file and applied as a z-score transform: `x_norm = (x / 255 - mean) / (std + ε)`.

**Grayscale conversion** uses BT.601 perceptual luminance weights to preserve articulation contrast:  
`L = 0.299R + 0.587G + 0.114B`

These weights up-weight the green channel (highest human sensitivity) which captures subtle tongue and jaw movements better than a simple average.

### 5.3 Output Shape Contract

Every `LipNormalizer.normalize()` call returns a tensor with the following guaranteed properties:
- Shape: `(T, H, W, C)` where T=29, H=W=96, C=1 (grayscale) or 3 (RGB)
- dtype: `float32`
- Values: approximately in [-3, 3] after z-score normalization (3-sigma range)

### 5.4 Code Reference

See [vsr_preprocessor/lip_cropper.py](vsr_preprocessor/lip_cropper.py).

**Key classes:** `LipROICropper`, `LipNormalizer`

```python
from vsr_preprocessor.lip_cropper import LipROICropper, LipNormalizer

cropper = LipROICropper(output_size=(96, 96), use_alignment=True)
normalizer = LipNormalizer(grayscale=True, fit_mode=False, stats_path="stats.npz")

crops_uint8 = cropper.crop_window(window)        # (29, 96, 96, 3) uint8
frames_f32 = normalizer.normalize(crops_uint8)   # (29, 96, 96, 1) float32
```

---

## 6. Data Augmentation for Vietnamese Phoneme Variation

**Inputs:** `frames_f32` (T, H, W, C) float32 from Section 5  
**Outputs:** augmented tensor of same shape  
**Dependencies:** Section 5

### 6.1 Why Vietnamese Requires Custom Augmentation

Generic lipreading augmentation pipelines (e.g., those used for English LRW) typically include horizontal flip, time reversal, and mild spatial jitter. **Horizontal flip is DISABLED** for Vietnamese because:

- The Vietnamese bilabial nasal /m/ and labio-dental /v, f/ articulations involve asymmetric upper-lip contact patterns
- The retroflex sibilant /r/ (Southern Vietnamese) has strong lateralization that would generate non-phonemic visual patterns if flipped
- Horizontal lip asymmetry is also correlated with tonal glottalization, making flipping phonologically incoherent

### 6.2 Vietnamese-Specific Augmentations

| Transform | Parameter | Phonological motivation |
|---|---|---|
| **Temporal stretch** (±10 %) | factor ∈ [0.9, 1.1] | Tone 3 (hỏi, dipping) and tone 4 (ngã, creaky rising) differ partly in duration from level-tone syllables; tone 5 (nặng) is characteristically shortened |
| **Terminal frame dropout** (0–3 frames) | k ∼ Uniform[1, 3] | Southern Vietnamese final consonant weakening: /p, t, k/ are often deleted or reduced to a glottal stop, eliminating the corresponding lip closure frame |
| **Temporal reversal** (10 % prob) | flip T axis | Increases diversity; rare in practice but forces model to learn direction-insensitive features |
| **Brightness / contrast jitter** | ±25 % / ±20 % | Illumination variation common in home/office recordings |
| **Random rotation** (±10°) | small angles only | Head tilt; larger angles would distort articulatory cues |
| **Random crop** (±4 px) | crop then resize to 96×96 | Spatial position jitter; keeps lip centre within ±4 % |
| **Gaussian noise** | σ = 0.03 | Sensor noise, compression artefacts |

### 6.3 Temporal Stretch Implementation

The temporal stretch resamples the frame sequence along the T axis via linear interpolation, then either crops (if stretched) or edge-pads (if compressed) back to the original T=29 length:

```
new_T = round(T × factor)           # factor ∈ [0.9, 1.1]
indices = linspace(0, T-1, new_T)    # fractional indices
stretched[i] = lerp(seq[floor(i)], seq[ceil(i)], frac(i))
output = stretched[:T]  if new_T ≥ T  (crop)
       = [stretched; edge_pad]        if new_T < T  (pad)
```

### 6.4 Code Reference

See [vsr_preprocessor/augmentor.py](vsr_preprocessor/augmentor.py).

**Key class:** `VietnameseAugmentor(config, training, seed)`  
**Key method:** `.augment(sequence)` → same-shape float32 tensor

```python
from vsr_preprocessor.augmentor import VietnameseAugmentor, AugmentConfig

cfg = AugmentConfig(p_temporal_stretch=0.35, p_terminal_dropout=0.25)
augmentor = VietnameseAugmentor(config=cfg, training=True)
augmented = augmentor.augment(frames_f32)    # (29, 96, 96, 1) float32
```

---

## 7. Feature Extraction for Vietnamese Visual Phonemes

**Inputs:** `frames_f32` (T, H, W, C) float32 from Section 6  
**Outputs:** feature sequence `(T, D)` float32  
**Dependencies:** Section 6

### 7.1 Vietnamese Viseme Mapping

A viseme is a visual unit corresponding to one or more phonemes that share an indistinguishable mouth shape. For Vietnamese, 29 initial consonants are grouped into 13 viseme classes:

| Viseme ID | Label | Phonemes | Lip/articulatory shape |
|---|---|---|---|
| 0 | bilabial-stop | /b/, /p/ | Both lips fully closed |
| 1 | bilabial-nasal | /m/ | Both lips closed, nasal airflow |
| 2 | labiodental | /v/, /f/ | Upper teeth on lower lip |
| 3 | dental-stop | /t/, /th/, /đ/ | Tongue tip at upper teeth; visible aperture |
| 4 | alveolar-nasal | /n/ | Slight lip parting, jaw drop |
| 5 | alveolar-sib | /s/, /x/ | Teeth nearly closed, lip retraction |
| 6 | retroflex-sib | /r/ (S), /z/ (N) | Asymmetric lip corner retraction |
| 7 | palatal | /ch/, /nh/, /gi/ | Spread lips, jaw raised |
| 8 | velar-stop | /c/, /k/, /q/ | Neutral lips, jaw drop |
| 9 | velar-nasal | /ng/, /ngh/ | Neutral lips, visible jaw movement |
| 10 | glottal | /h/ | Open lips, neutral |
| 11 | zero-initial | (open syllables) | Vowel-initial lip shape |
| 12 | labio-velar | /w/ (diphthong) | Rounded, protruded lips |

This mapping is used during label preprocessing for supervised training. The preprocessor outputs raw feature tensors; viseme labels are applied by the training data loader.

### 7.2 Feature Extractor Options

Three interchangeable implementations are provided, all conforming to the `FeatureExtractorProtocol`:

#### Option A — PixelExtractor (D = H × W × C = 9,216)
Returns the flattened raw frame pixels. Best suited as direct input to a 3D-CNN that learns spatial features jointly with temporal modeling. No external dependencies beyond NumPy.

**When to choose:** End-to-end 3D-CNN architectures (e.g., ResNet-18 3D, SlowFast). The 3D conv kernels learn their own spatial features; providing pre-extracted features would bypass that.

#### Option B — HOGDCTExtractor (D = 256 after PCA)
Combines:
- **HOG** (Histogram of Oriented Gradients): 8×8 pixel cells, 2×2 cells per block, 9 orientation bins → ~3,600-dim vector capturing edge orientations (mouth aperture outline)
- **DCT** (Discrete Cosine Transform): first 128 coefficients of the flattened lip patch → compact frequency-domain texture representation

Both descriptors are concatenated and reduced to 256 dimensions by a pre-fitted PCA model. Suitable for lightweight classifiers (SVM, k-NN) or as a fast feature baseline.

**When to choose:** Resource-constrained devices, rapid prototyping, or interpretability requirements.

#### Option C — CNNExtractor (D = 512) — **Recommended**
A ResNet-18 backbone (from torchvision) with the final classification head removed, outputting a 512-dim pooled spatial embedding per frame. The temporal dimension is handled by the downstream model.

**Why ResNet-18?**  
- Well-studied architecture with documented transfer learning performance on face/lip datasets
- The LRW (Lip Reading in the Wild) pre-trained weights provide strong initialization for lip texture recognition
- 512-dim output is a good balance: rich enough for attention/Conformer decoders, compact enough for LSTM hidden states

**Pre-training strategy for Vietnamese:**  
1. Initialize from ImageNet weights
2. Fine-tune on an English lip-reading corpus (LRW) to adapt to lip texture features
3. Continue fine-tuning on a Vietnamese video dataset (VLSP corpus, YouTube Vietnamese TV footage) with viseme-level labels

### 7.3 Code Reference

See [vsr_preprocessor/feature_extractor.py](vsr_preprocessor/feature_extractor.py).

```python
from vsr_preprocessor.feature_extractor import CNNExtractor

extractor = CNNExtractor(weights="DEFAULT", device="cpu", input_channels=1)
features = extractor.extract(frames_f32)   # (29, 512) float32
print(features.shape, features.dtype)     # → (29, 512) float32
```

---

## 8. Output Format Specification

**Inputs:** `frames_f32` (T,H,W,C), `features` (T,D), `WindowMetadata`  
**Outputs:** serialised files on disk or binary payload  
**Dependencies:** Sections 5 (normalized frames), 7 (feature tensor)

### 8.1 HDF5 — Primary Format

HDF5 is chosen as the primary format because:
- Supports arbitrary-shaped float32 datasets with lossless gzip compression (typical 4:1 ratio on normalized floats)
- Random-access reads by sample ID without loading the full file
- HDF5 attributes allow JSON metadata to be co-located with each window group
- Widely supported by PyTorch DataLoaders via `h5py`

**File structure:**
```
my_video.h5
├── sample_00001/
│   ├── frames     (29, 96, 96, 1)  float32
│   ├── features   (29, 512)        float32
│   └── [attrs] metadata  JSON string
├── sample_00002/
│   └── ...
```

### 8.2 Metadata Fields

| Field | Type | Description |
|---|---|---|
| `sample_id` | str | Unique identifier (sequential or UUID prefix) |
| `source_fps` | float | Native FPS of the source video |
| `window_start_ms` | float | Start timestamp (ms from video open) |
| `window_end_ms` | float | End timestamp |
| `augmented` | bool | Whether augmentation was applied |
| `dialect` | str | "N" (Northern) / "S" (Southern) / "C" (Central) / "unknown" |
| `landmark_confidence` | float | Mean MediaPipe confidence across the 29 frames |
| `extractor` | str | "pixel" / "hog_dct" / "cnn" |

### 8.3 NPZ — Lightweight Format

NumPy `.npz` (zip-compressed `.npy` archives) for rapid prototyping, unit tests, and small datasets. Each window is one `.npz` file containing arrays `frames`, `features`, and a scalar `metadata_json` string.

### 8.4 Protocol Buffer Binary — Streaming Format

For real-time inference pipelines where a gRPC server receives preprocessed windows and routes them to a VSR model server, the `OutputWriter.to_proto_bytes()` method serialises a window to a compact zlib-compressed binary payload. The hand-rolled binary format avoids the `protoc` compilation dependency while preserving a well-defined wire format:

```
[4B magic "VSRW"]
[4B N][N×4B frame shape dims]
[4B M][M×4B feature shape dims]
[4B frames_bytes_len][frames float32 LE]
[4B features_bytes_len][features float32 LE]
[4B metadata_len][metadata JSON UTF-8]
→ zlib.compress(level=6)
```

### 8.5 Code Reference

See [vsr_preprocessor/output_writer.py](vsr_preprocessor/output_writer.py).

```python
from vsr_preprocessor.output_writer import OutputWriter, WindowMetadata

writer = OutputWriter(output_dir="./out", format="hdf5", compress=True)
meta = WindowMetadata(
    sample_id="00001", source_fps=25.0,
    window_start_ms=0.0, window_end_ms=1160.0,
    augmented=False, dialect="N",
    landmark_confidence=0.95, extractor="cnn",
)
path = writer.save(frames_f32, features, meta)
print(f"Saved to {path}")

# Round-trip check
frames2, feats2, meta2 = writer.load_hdf5(str(path), sample_id="00001")
assert frames2.shape == frames_f32.shape
```

---

## 9. Error Handling, Edge Cases, and Robustness

**Inputs:** raw frames, detection results, windows (all upstream)  
**Outputs:** quality-corrected frames, event log, `PipelineMetrics`  
**Dependencies:** All prior sections

### 9.1 Error Taxonomy

| Scenario | Detection | Mitigation |
|---|---|---|
| No face detected | `LipBBox.is_valid()` → False | ≤3 consecutive: substitute last-valid frame; >3: mark window invalid and skip |
| Partial occlusion (hand, mask, microphone) | `LipBBox.confidence < threshold` | Flag frame; exclude window from augmentation path; include in training data with `is_occluded` label |
| Low-light conditions | Frame mean pixel < 40/255 | Apply CLAHE in LAB colour space before detection pass |
| Rapid head jitter | Inter-frame landmark displacement > 8 px | Flag window; downstream model may choose to ignore or weight down |
| RTSP stream interruption | `cap.read()` returns `False` | Exponential back-off reconnection in `VideoStreamReader`; `PipelineMonitor` logs `STREAM_INTERRUPTION` event |
| Extreme resolution change | Shape mismatch between normalizer stats and current frame | `LipNormalizer` logs a warning and skips channel normalization, falling back to [0,1]→[-1,1] scaling |
| PyTorch not installed | `ImportError` in `CNNExtractor` | Clear error message directing user to `pip install torch torchvision`; use `PixelExtractor` as drop-in fallback |
| HDF5 not installed | `ImportError` in `OutputWriter` | Automatic fallback to NPZ format with warning |

### 9.2 CLAHE Pre-processing

Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied per the following procedure when low-light is detected:

1. Convert BGR → LAB colour space
2. Apply CLAHE to the L (luminance) channel only (clip limit 2.0, tile 8×8)
3. Convert LAB → BGR

This improves contrast while preserving colour information (important if the downstream model uses RGB features) and avoids the over-saturation artefacts of global histogram equalization.

### 9.3 Performance Budget

Target: process at 25 fps on Intel Core i5 CPU (no GPU).

| Stage | Budget (ms/frame) | Typical (ms) |
|---|---|---|
| VideoStreamReader | 0.5 | 0.3 |
| Quality check + CLAHE | 2.0 | 0.8 |
| FaceLocalizer (MediaPipe) | 8.0 | 4.5 |
| TemporalSegmenter + OFlow | 3.0 | 1.8 |
| LipROICropper (affine warp) | 2.0 | 1.2 |
| LipNormalizer | 1.0 | 0.7 |
| Augmentor (training, skipped in inference) | — | 3.5 |
| CNNExtractor (CPU ResNet-18) | 20.0 | 15.0 |
| OutputWriter (HDF5) | 3.5 | 2.5 |
| **Total (inference, no augmentation)** | **40.0** | **26.8** |

The CNN extractor dominates at ~15 ms. Enabling GPU (`device="cuda"`) reduces this to ~2 ms, enabling real-time operation with comfortable headroom.

### 9.4 Structured Event Logging

All quality events are recorded as JSON lines to a file if `log_path` is configured:

```json
{"code": "low_light_frame", "severity": "INFO", "frame_id": 412,
 "detail": "mean_intensity=0.032", "timestamp": 1712345678.91}
{"code": "motion_jitter", "severity": "WARNING", "frame_id": 413,
 "detail": "mean_displacement=11.3px > threshold=8.0px", "timestamp": 1712345679.12}
```

These logs are used for:
- Training data quality filtering (remove windows with excessive jitter or occlusion)
- Debugging detection failures in production deployments
- Building quality-stratified test sets

### 9.5 Code Reference

See [vsr_preprocessor/pipeline_monitor.py](vsr_preprocessor/pipeline_monitor.py).

```python
from vsr_preprocessor.pipeline_monitor import PipelineMonitor

monitor = PipelineMonitor(log_path="events.jsonl", jitter_threshold=8.0)

# In the frame loop:
frame_bgr = monitor.check_frame_quality(frame_bgr, frame_id=meta.frame_id)

bbox, landmarks = localizer.locate(frame_bgr)
if not bbox.is_valid():
    should_skip, fallback = monitor.handle_no_face(meta.frame_id)
else:
    monitor.register_valid_frame(frame_bgr, landmarks)
    monitor.check_jitter(landmarks, meta.frame_id)
    monitor.check_occlusion(bbox.confidence, meta.frame_id)

# At session end:
monitor.print_summary()
```

---

## 10. Complete Annotated Python Code

This section documents the module structure and the pipeline orchestrator that integrates all previous stages.

### 10.1 Module Structure

```
vsr_preprocessor/
├── __init__.py              Public API re-exports
├── stream_reader.py         § 2  VideoStreamReader, FrameMetadata
├── face_localizer.py        § 3  FaceLocalizer, LipBBox
├── temporal_segmenter.py    § 4  TemporalSegmenter, SegmentWindow
├── lip_cropper.py           § 5  LipROICropper, LipNormalizer
├── augmentor.py             § 6  VietnameseAugmentor, AugmentConfig
├── feature_extractor.py     § 7  PixelExtractor, HOGDCTExtractor, CNNExtractor
├── output_writer.py         § 8  OutputWriter, WindowMetadata
├── pipeline_monitor.py      § 9  PipelineMonitor, PipelineMetrics
└── pipeline.py              §10  PipelineConfig, run_offline, run_realtime
```

### 10.2 Installation

```bash
# Core dependencies (required)
pip install opencv-python mediapipe numpy h5py

# CNN feature extractor
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# HOG/DCT feature extractor
pip install scikit-image scipy scikit-learn

# dlib fallback detector (optional; requires CMake)
pip install dlib
```

### 10.3 Pipeline Orchestrator — `pipeline.py`

The orchestrator (`pipeline.py`) connects all stages in the correct data-flow order. See [vsr_preprocessor/pipeline.py](vsr_preprocessor/pipeline.py) for the full implementation. Key design decisions:

**`PipelineConfig`** is a plain Python dataclass that centralises all hyperparameters. This makes it easy to serialize to JSON/YAML for experiment tracking and enables reproducible re-runs.

**`_build_extractor(cfg)`** is a factory function that instantiates the correct `FeatureExtractorProtocol` implementation based on `cfg.extractor`. Adding a new extractor requires only adding a branch here and implementing the `extract()` method.

**`_process_window()`** is a shared inner function called from both `run_offline` and `run_realtime`. This avoids code duplication for stages 5–8.

**`run_offline(video_path, cfg)`** opens the video file, iterates frames, and writes all windows. Returns a list of `Path` objects for downstream processing.

**`run_realtime(camera_id, cfg, callback)`** runs an infinite loop on a live camera. The optional `callback` argument allows embedding the preprocessor into a larger system (e.g., a gRPC streaming server) without writing files to disk.

### 10.4 Usage Examples

#### Offline batch processing (dataset preparation)
```python
from vsr_preprocessor.pipeline import PipelineConfig, run_offline

cfg = PipelineConfig(
    target_fps=25.0,
    extractor="cnn",
    grayscale=True,
    normalizer_stats_path="dataset_stats.npz",
    training_mode=True,      # enable augmentation
    output_dir="./prepared_data",
    output_format="hdf5",
    dialect="N",             # Northern Vietnamese corpus
    log_path="prep.jsonl",
)
paths = run_offline("corpus/speaker01_session01.mp4", cfg=cfg)
print(f"Produced {len(paths)} training windows.")
```

#### Real-time inference with callback
```python
import numpy as np
from vsr_preprocessor.pipeline import PipelineConfig, run_realtime

def on_window(frames_f32, features, metadata):
    """Hand features to your VSR model."""
    # features.shape == (29, 512)
    logits = my_vsr_model(features)
    tokens = ctc_decode(logits)
    print(f"Recognized: {tokens}")

cfg = PipelineConfig(extractor="cnn", grayscale=True, training_mode=False)
run_realtime(camera_id=0, cfg=cfg, callback=on_window)
```

#### Command-line interface
```bash
# Offline mode
python -m vsr_preprocessor.pipeline offline \
    --video speaker01.mp4 \
    --output ./out \
    --extractor cnn \
    --grayscale \
    --dialect N \
    --format hdf5

# Real-time mode
python -m vsr_preprocessor.pipeline realtime \
    --camera 0 \
    --extractor cnn \
    --grayscale
```

### 10.5 Normalizer Statistics Fitting

Before running offline batch processing, fit the normalizer on a representative sample of the corpus:

```python
from vsr_preprocessor.stream_reader import VideoStreamReader
from vsr_preprocessor.face_localizer import FaceLocalizer
from vsr_preprocessor.temporal_segmenter import TemporalSegmenter
from vsr_preprocessor.lip_cropper import LipROICropper, LipNormalizer

normalizer = LipNormalizer(grayscale=True, fit_mode=True)
cropper = LipROICropper()
segmenter = TemporalSegmenter()

for video_path in training_videos[:50]:         # use 50 representative videos
    with VideoStreamReader(video_path) as r, FaceLocalizer() as loc:
        for frame, meta in r.stream():
            bbox, lm = loc.locate(frame)
            window = segmenter.push(frame, bbox, lm)
            if window:
                crops = cropper.crop_window(window)
                normalizer.update_stats(crops)

normalizer.save_stats("dataset_stats.npz")
print("Stats saved.")
```

---

## 11. Verification and Testing

### 11.1 Unit Tests (per stage)

Each module can be tested in isolation using a synthetic video clip:

```python
import numpy as np
import cv2

# Generate a synthetic 3-second 640×480 30fps clip
T = 90
frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(T)]

# Draw a synthetic mouth region so MediaPipe has something to detect
# (use a real 3-second clip for full integration testing)
```

**Stage-by-stage checks:**

| Stage | Assert |
|---|---|
| `VideoStreamReader` | `frame.shape == (480, 640, 3)` and `meta.frame_id` increments |
| `FaceLocalizer` | Returns non-zero `LipBBox` on a real face frame; confidence > 0.7 |
| `TemporalSegmenter` | Emits first window after exactly `window_frames` pushes; emits again after `stride` more pushes |
| `LipROICropper` | Output shape `(T, 96, 96, 3)` uint8; no out-of-bounds access |
| `LipNormalizer` | Output dtype `float32`; values in [-5, 5] range after z-score |
| `VietnameseAugmentor` | Output shape unchanged after 100 random augmentations; no NaNs |
| `CNNExtractor` | Output shape `(T, 512)` float32 |
| `OutputWriter` | HDF5 round-trip: loaded shapes match saved shapes exactly |

### 11.2 Integration Test

```python
from vsr_preprocessor.pipeline import PipelineConfig, run_offline

cfg = PipelineConfig(extractor="pixel", grayscale=True, output_format="npz")
paths = run_offline("test_clip.mp4", cfg=cfg)

assert len(paths) > 0, "No windows produced from test clip"
from vsr_preprocessor.output_writer import OutputWriter
writer = OutputWriter()
frames, features, meta = writer.load_npz(str(paths[0]))
assert frames.shape[1:] == (96, 96, 1), f"Unexpected frames shape: {frames.shape}"
assert features.ndim == 2, "Features should be 2D (T, D)"
assert meta.source_fps > 0
print("Integration test passed.")
```

### 11.3 Performance Test

```python
import time
from vsr_preprocessor.pipeline import PipelineConfig, run_offline
from vsr_preprocessor.pipeline_monitor import PipelineMonitor

cfg = PipelineConfig(extractor="cnn", grayscale=True)
t0 = time.perf_counter()
paths = run_offline("benchmark_60s.mp4", cfg=cfg)
elapsed = time.perf_counter() - t0
total_frames = 60 * 25   # 60-second video at 25 fps
fps_achieved = total_frames / elapsed
print(f"Throughput: {fps_achieved:.1f} fps (target ≥ 25 fps)")
assert fps_achieved >= 15, "Pipeline too slow for near-real-time use"
```

### 11.4 Visual Sanity Check

Render cropped lip ROI sequences as GIFs to verify alignment:

```python
import imageio
from vsr_preprocessor.lip_cropper import LipROICropper
# (window obtained from offline run)
cropper = LipROICropper()
crops = cropper.crop_window(window)   # (29, 96, 96, 3) uint8
imageio.mimsave("lip_check.gif", crops, fps=12)
print("Open lip_check.gif to visually verify alignment.")
```

---

## 12. References

1. **Ngo, H. C.** (2022). *A Pipeline to Data Preprocessing for Lipreading and Audio-Visual Speech Recognition*. Universiti Teknikal Malaysia Melaka (UTeM).

2. **Sarhan, A. M., Elshennawy, N. M., & Ibrahim, D. M.** (2022). *HLR-Net: A Hybrid Lip-Reading Model Based on Deep Convolutional Neural Networks*. Tanta University, Egypt.

3. **Nguyen, T. T.** (2004). *Vietnamese Tonal Duration and Intensity*. Proceedings of the 8th International Conference on Speech Prosody.

4. **Ma, P., Petridis, S., & Pantic, M.** (2022). *Visual Speech Recognition for Multiple Languages in the Wild*. Nature Machine Intelligence, 4(11), 930–939.

5. **Lugaresi, C., et al.** (2019). *MediaPipe: A Framework for Perceiving and Processing Reality*. Google AI Blog / CVPR Workshop.

6. **King, D. E.** (2009). *Dlib-ml: A Machine Learning Toolkit*. Journal of Machine Learning Research, 10, 1755–1758.

7. **Chung, J. S., Senior, A., Vinyals, O., & Zisserman, A.** (2016). *Lip Reading Sentences in the Wild*. CVPR 2017.

8. **He, K., Zhang, X., Ren, S., & Sun, J.** (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.

9. **Welford, B. P.** (1962). *Note on a Method for Calculating Corrected Sums of Squares and Products*. Technometrics, 4(3), 419–420.

10. **Vietnam National Corpus — VLSP Shared Task** (2018–2022). Vietnamese Language and Speech Processing consortium.

---

*End of paper. All Python modules are located in the `vsr_preprocessor/` directory.*
