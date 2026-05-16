# save as: collect_images.py
from picamera2 import Picamera2
import cv2, time, os

SAVE_DIR  = "dataset/images"
MAX_FRAMES = 100

os.makedirs(SAVE_DIR, exist_ok=True)

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (1280, 960)}
))
picam2.start()
time.sleep(2)

print(f"📸 Manual capture mode — images saved to '{SAVE_DIR}/'")
print("   Arrange your Hot Wheels, then:")
print("   ENTER = capture image | Q = quit\n")

i = 0
while i < MAX_FRAMES:
    # Show live preview
    frame = picam2.capture_array()
    # frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    preview = frame.copy()
    cv2.putText(preview,
                f"[{i}/{MAX_FRAMES}] ENTER=capture  Q=quit",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2)
    cv2.imshow("Collect Images", preview)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        print("\n⏹  Stopped early by user")
        break

    elif key == 13:  # ENTER
        path = f"{SAVE_DIR}/frame_{i:04d}.jpg"
        cv2.imwrite(path, frame)
        print(f"  ✅ [{i+1}/{MAX_FRAMES}] Saved {path}")
        i += 1

picam2.stop()
cv2.destroyAllWindows()

print(f"\n✅ Done! {i} images saved to '{SAVE_DIR}/'")
print("   Copy the 'dataset' folder to your laptop and upload to Roboflow")