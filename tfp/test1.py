import subprocess
import os

# 1. Kill any zombie camera processes first
os.system("sudo pkill -9 rpicam")

# 2. Build the rpicam command
# We use 'rpicam-vid' because it handles continuous streams better
command = [
    "rpicam-vid",
    "-t", "0",                          # Run forever
    "--inline",                         # Keep stream data together
    "--autofocus-mode", "continuous",   # Enable Cam 3's autofocus
    "--width", "1280",
    "--height", "720",
    "--preview", "0,0,1280,720"         # Show window at x,y,w,h
]

print("Launching rpicam-vid feed...")
print("If no window appears, check your HDMI cable / Desktop connection.")

try:
    # This will open a hardware-accelerated window on your Pi's desktop
    process = subprocess.Popen(command)
    process.wait()
except KeyboardInterrupt:
    print("\nClosing feed...")
    process.terminate()