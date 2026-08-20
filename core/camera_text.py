import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Camera opened:", cap.isOpened())
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Requested FPS:", cap.get(cv2.CAP_PROP_FPS))

frame_count = 0
start_time = time.perf_counter()

while True:
    success, frame = cap.read()

    if not success:
        print("Frame read failed")
        break

    frame_count += 1

    elapsed = time.perf_counter() - start_time

    if elapsed >= 1:
        fps = frame_count / elapsed
        print(f"Actual camera FPS: {fps:.1f}")
        frame_count = 0
        start_time = time.perf_counter()

    cv2.imshow("Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()