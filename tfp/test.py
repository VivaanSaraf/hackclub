import cv2
import numpy as np
import json

# ── Config ──────────────────────────────────────────────
ZONES = [
    "left_road_top_lane",      # → going right
    "left_road_bottom_lane",   # ← going left
    "right_road_top_lane",     # → going right
    "right_road_bottom_lane",  # ← going left
    "vertical_road_left_lane", # ↑ going up
    "vertical_road_right_lane",# ↓ going down
    "intersection_box",        # center zone
]
OUTPUT_FILE = "zones.json"

# ── State ────────────────────────────────────────────────
current_points = []
all_zones = {}
current_zone_idx = 0
frame_display = None

def mouse_click(event, x, y, flags, param):
    global current_points, frame_display
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append((x, y))
        cv2.circle(frame_display, (x, y), 5, (0, 255, 0), -1)
        if len(current_points) > 1:
            cv2.line(frame_display,
                     current_points[-2],
                     current_points[-1],
                     (0, 255, 0), 2)
        cv2.imshow("Calibration", frame_display)

def main():
    global current_points, all_zones, current_zone_idx, frame_display

    cap = cv2.VideoCapture(0)
    ret, base_frame = cap.read()
    cap.release()

    if not ret:
        print("Camera read failed"); return

    for zone_name in ZONES:
        current_points = []
        frame_display = base_frame.copy()

        print(f"\n>>> Click polygon for: [{zone_name}]")
        print("    Left-click = add point | ENTER = confirm | R = reset")

        cv2.namedWindow("Calibration")
        cv2.setMouseCallback("Calibration", mouse_click)

        while True:
            cv2.putText(frame_display,
                        f"Zone: {zone_name}  Points: {len(current_points)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 200, 255), 2)
            cv2.imshow("Calibration", frame_display)
            key = cv2.waitKey(1) & 0xFF

            if key == 13 and len(current_points) >= 3:  # ENTER
                # Close the polygon visually
                cv2.line(frame_display,
                         current_points[-1],
                         current_points[0],
                         (0, 255, 0), 2)
                cv2.imshow("Calibration", frame_display)
                cv2.waitKey(300)
                all_zones[zone_name] = current_points
                print(f"    ✓ Saved {len(current_points)} points")
                break
            elif key == ord('r'):  # Reset
                current_points = []
                frame_display = base_frame.copy()
                print("    ↺ Reset")

        cv2.destroyAllWindows()

    # Save to JSON
    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_zones, f, indent=2)
    print(f"\n✅ All zones saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
