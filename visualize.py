"""
Visualization tool for the VSR preprocessing pipeline.

Shows three panels in a single window:
  Left   — original webcam frame with lip landmarks and bounding box drawn
  Middle — the affine-aligned 96x96 lip crop (upscaled for visibility)
  Right  — the normalized float32 tensor mapped back to uint8 for display

Press Q to quit.

Usage:
    python visualize.py
    python visualize.py --source 0
    python visualize.py --source path/to/video.mp4
"""

import argparse
import sys

import cv2
import numpy as np

# Make sure the package is importable when running from the project root
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from vsr_preprocessor.face_localizer import FaceLocalizer, download_model
from vsr_preprocessor.lip_cropper import LipROICropper
from vsr_preprocessor.normalizer import LipNormalizer
from vsr_preprocessor.stream_reader import VideoStreamReader
from vsr_preprocessor.temporal_segmenter import TemporalSegmenter

CROP_DISPLAY_SIZE = 288   # upscale 96x96 → 288x288 for readability
PANEL_H = 360
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray, color=(0, 255, 0)) -> None:
    for x, y in landmarks.astype(int):
        cv2.circle(frame, (x, y), 1, color, -1)


def draw_bbox(frame: np.ndarray, bbox, color=(0, 200, 255)) -> None:
    x, y, w, h = int(bbox.x), int(bbox.y), int(bbox.w), int(bbox.h)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"conf={bbox.confidence:.2f}", (x, y - 6),
                FONT, 0.45, color, 1, cv2.LINE_AA)


def make_crop_panel(crop_uint8: np.ndarray) -> np.ndarray:
    """Upscale the 96x96 crop to CROP_DISPLAY_SIZE for display."""
    if crop_uint8.ndim == 2:
        display = cv2.cvtColor(crop_uint8, cv2.COLOR_GRAY2BGR)
    else:
        display = crop_uint8.copy()
    display = cv2.resize(display, (CROP_DISPLAY_SIZE, CROP_DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)
    cv2.putText(display, "96x96 lip crop", (6, 20), FONT, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return display


def make_tensor_panel(tensor: np.ndarray) -> np.ndarray:
    """Map a float32 tensor frame back to uint8 BGR for display.

    Uses the middle frame of the window as a representative sample.
    """
    mid = tensor[len(tensor) // 2]          # (96, 96, 1) float32
    frame_f = mid[..., 0]                   # (96, 96)
    lo, hi = frame_f.min(), frame_f.max()
    normalized = (frame_f - lo) / (hi - lo + 1e-6)  # stretch to [0, 1]
    uint8 = (normalized * 255).astype(np.uint8)
    bgr = cv2.cvtColor(uint8, cv2.COLOR_GRAY2BGR)
    bgr = cv2.resize(bgr, (CROP_DISPLAY_SIZE, CROP_DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)
    cv2.putText(bgr, f"tensor [{lo:.2f}, {hi:.2f}]", (6, 20), FONT, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
    cv2.putText(bgr, "(mid frame, stretched)", (6, 38), FONT, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
    return bgr


def fit_to_height(frame: np.ndarray, h: int) -> np.ndarray:
    """Resize frame to target height, preserving aspect ratio."""
    fh, fw = frame.shape[:2]
    scale = h / fh
    return cv2.resize(frame, (int(fw * scale), h))


def main():
    parser = argparse.ArgumentParser(description="VSR Preprocessing Visualizer")
    parser.add_argument("--source", default="0", help="Camera index or video file path")
    parser.add_argument("--stats", default=None, help="Path to normalization stats .npz")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    download_model()

    cropper   = LipROICropper(grayscale=True)
    segmenter = TemporalSegmenter(window_frames=29, stride=10)
    normalizer = LipNormalizer(stats_path=args.stats)

    last_crop_panel   = np.zeros((CROP_DISPLAY_SIZE, CROP_DISPLAY_SIZE, 3), dtype=np.uint8)
    last_tensor_panel = np.zeros((CROP_DISPLAY_SIZE, CROP_DISPLAY_SIZE, 3), dtype=np.uint8)
    cv2.putText(last_crop_panel,   "waiting for crop...",   (10, CROP_DISPLAY_SIZE // 2), FONT, 0.5, (100, 100, 100), 1)
    cv2.putText(last_tensor_panel, "waiting for window...", (10, CROP_DISPLAY_SIZE // 2), FONT, 0.5, (100, 100, 100), 1)

    reader = VideoStreamReader(source=source, target_fps=25.0)

    with reader, FaceLocalizer() as localizer:
        for frame_bgr, meta in reader.stream():
            annotated = frame_bgr.copy()

            result = localizer.locate(frame_bgr, timestamp_ms=int(meta.timestamp_ms))

            if result is not None:
                draw_landmarks(annotated, result.landmarks, color=(0, 255, 0))
                draw_landmarks(annotated, result.anchor_landmarks, color=(0, 0, 255))
                draw_bbox(annotated, result.bbox)

                crop = cropper.crop(frame_bgr, result)
                last_crop_panel = make_crop_panel(crop)

                window = segmenter.push(crop, meta.frame_id)
                if window is not None:
                    tensor = normalizer.normalize(window)
                    last_tensor_panel = make_tensor_panel(tensor)
            else:
                cv2.putText(annotated, "No face detected", (20, 40),
                            FONT, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.putText(annotated, f"frame {meta.frame_id}", (10, annotated.shape[0] - 10),
                        FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

            # Resize left panel to a fixed height, keep aspect ratio
            left = fit_to_height(annotated, PANEL_H)

            # Pad/resize crop panels to same height
            mid   = fit_to_height(last_crop_panel, PANEL_H)
            right = fit_to_height(last_tensor_panel, PANEL_H)

            # Add column labels at the bottom
            def label(panel, text):
                out = panel.copy()
                cv2.putText(out, text, (6, out.shape[0] - 8),
                            FONT, 0.45, (220, 220, 50), 1, cv2.LINE_AA)
                return out

            left  = label(left,  "Original + landmarks")
            mid   = label(mid,   "Affine crop (96x96)")
            right = label(right, "Normalized tensor")

            combined = np.hstack([left, mid, right])
            cv2.imshow("VSR Preprocessing Visualizer  [Q to quit]", combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
