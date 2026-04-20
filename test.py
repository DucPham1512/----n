import cv2

for i in range(5):
    for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            print(f"Camera index={i}  backend={'DSHOW' if backend == cv2.CAP_DSHOW else 'MSMF'}")
            cap.release()
            break