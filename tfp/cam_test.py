from picamera2 import Picamera2
import cv2

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (640, 480)}
))
picam2.start()

print("Camera started — press 's' to save an image, 'q' to quit")

frame = picam2.capture_array()
# frame = cv2.cvtColor(frame, cv2.COLOR_RGB2RGR)
cv2.imwrite("my_photo.jpg", frame)
print("Image saved as 'my_photo.jpg'!")

picam2.stop()
print("Done")