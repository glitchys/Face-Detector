# camera_test.py
import cv2
IDX = 1 # try 0 first; if black/failed, change to 1 and run again
cap = cv2.VideoCapture(IDX, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    cap = cv2.VideoCapture(IDX)  # fallback
print("Opened:", cap.isOpened())
for _ in range(60):
    ok, frame = cap.read()
    if not ok or frame is None:
        print("Read failed")
        break
    cv2.imshow(f"Camera {IDX} (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
