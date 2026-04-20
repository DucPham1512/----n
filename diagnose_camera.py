"""Run this to find the working camera configuration on your system."""
import cv2

BACKENDS = {
    "DSHOW": cv2.CAP_DSHOW,
    "MSMF":  cv2.CAP_MSMF,
    "ANY":   cv2.CAP_ANY,
}

DEVICE_NAMES = [
    "video=Integrated Camera",
    "video=HP Wide Vision FHD Camera",
    "video=USB Camera",
    "video=Webcam",
]

print("=" * 60)
print("Testing by INDEX")
print("=" * 60)
for i in range(4):
    for name, backend in BACKENDS.items():
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ret, frame = cap.read()
            frame_ok = ret and frame is not None and frame.mean() > 1.0
            print(f"  [OK] index={i}  backend={name}  frame_valid={frame_ok}")
            cap.release()
        else:
            print(f"  [--] index={i}  backend={name}  (did not open)")

print()
print("=" * 60)
print("Testing by DEVICE NAME (DirectShow)")
print("=" * 60)
for dname in DEVICE_NAMES:
    cap = cv2.VideoCapture(dname, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        frame_ok = ret and frame is not None and frame.mean() > 1.0
        print(f"  [OK] name='{dname}'  frame_valid={frame_ok}")
        cap.release()
    else:
        print(f"  [--] name='{dname}'  (did not open)")

print()
print("Copy the [OK] line with frame_valid=True and tell me the result.")
