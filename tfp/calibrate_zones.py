import cv2
import numpy as np
import json
import time
from picamera2 import Picamera2

# ── Zone names for your T-junction ──────────────────────
# detection_border MUST be first — it defines the active area
ZONES = [
    "detection_border",         # 🔲 outer boundary — only detect inside this
    "left_road_top_lane",       # → going right
    "left_road_bottom_lane",    # ← going left
    "right_road_top_lane",      # → going right
    "right_road_bottom_lane",   # ← going left
    "vertical_road_left_lane",  # ↑ going up
    "vertical_road_right_lane", # ↓ going down
    "intersection_box",         # center zone
]

ZONE_INSTRUCTIONS = {
    "detection_border":         "🔲 Click corners of the ENTIRE ROAD PAPER boundary",
    "left_road_top_lane":       "→  Click the TOP lane of the LEFT road (cars go RIGHT)",
    "left_road_bottom_lane":    "←  Click the BOTTOM lane of the LEFT road (cars go LEFT)",
    "right_road_top_lane":      "→  Click the TOP lane of the RIGHT road (cars go RIGHT)",
    "right_road_bottom_lane":   "←  Click the BOTTOM lane of the RIGHT road (cars go LEFT)",
    "vertical_road_left_lane":  "↑  Click the LEFT lane of the VERTICAL road (cars go UP)",
    "vertical_road_right_lane": "↓  Click the RIGHT lane of the VERTICAL road (cars go DOWN)",
    "intersection_box":         "⬛ Click the CENTER intersection box",
}

ZONE_COLORS = {
    "detection_border":         (0, 255, 255),   # cyan
    "left_road_top_lane":       (0, 255, 0),
    "left_road_bottom_lane":    (0, 255, 0),
    "right_road_top_lane":      (0, 200, 100),
    "right_road_bottom_lane":   (0, 200, 100),
    "vertical_road_left_lane":  (100, 255, 0),
    "vertical_road_right_lane": (100, 255, 0),
    "intersection_box":         (0, 200, 255),
}

OUTPUT_FILE = "zones.json"

current_points = []
frame_display  = None
base_frame     = None


def mouse_click(event, x, y, flags, param):
    global current_points, frame_display
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append((x, y))
        color = param.get("color", (0, 255, 0))
        cv2.circle(frame_display, (x, y), 6, color, -1)
        cv2.circle(frame_display, (x, y), 6, (255, 255, 255), 1)
        cv2.putText(frame_display, str(len(current_points)),
                    (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        if len(current_points) > 1:
            cv2.line(frame_display,
                     current_points[-2], current_points[-1], color, 2)
        cv2.imshow("Calibration", frame_display)


def draw_all_saved_zones(frame, saved_zones):
    for name, points in saved_zones.items():
        poly  = np.array(points, dtype=np.int32)
        color = ZONE_COLORS.get(name, (180, 180, 180))
        cv2.polylines(frame, [poly], True, color, 1)
        M = cv2.moments(poly)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(frame, name.replace("_", " "),
                        (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3, color, 1)


def capture_frame(picam2):
    frame = picam2.capture_array()
    # return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


def main():
    global current_points, frame_display, base_frame

    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (1280, 980)}
    ))
    picam2.start()
    print("📷 Camera warming up...")
    time.sleep(2)

    base_frame = capture_frame(picam2)
    picam2.stop()
    print("✅ Frame captured — starting calibration\n")

    all_zones = {}

    for zone_name in ZONES:
        current_points = []
        frame_display  = base_frame.copy()
        draw_all_saved_zones(frame_display, all_zones)

        color       = ZONE_COLORS.get(zone_name, (0, 255, 0))
        instruction = ZONE_INSTRUCTIONS.get(zone_name, zone_name)
        idx         = ZONES.index(zone_name) + 1

        print(f"\n{'─'*60}")
        print(f"  Zone {idx}/{len(ZONES)}: {zone_name}")
        print(f"  {instruction}")
        print(f"  ENTER=confirm | R=reset | S=skip")
        print(f"{'─'*60}")

        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Calibration", 1280, 960)
        cv2.setMouseCallback("Calibration", mouse_click, {"color": color})

        while True:
            display = frame_display.copy()

            cv2.rectangle(display, (0, 0), (1280, 75), (20, 20, 20), -1)
            cv2.putText(display,
                        f"[{idx}/{len(ZONES)}]  {zone_name.replace('_',' ').upper()}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(display, instruction,
                        (10, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (200, 200, 200), 1)
            cv2.rectangle(display, (0, 920), (1280, 960), (20, 20, 20), -1)
            cv2.putText(display,
                        f"Points: {len(current_points)}   ENTER=confirm  R=reset  S=skip",
                        (10, 948), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (180, 180, 180), 1)

            if len(current_points) >= 3:
                cv2.line(display, current_points[-1], current_points[0], color, 1)

            cv2.imshow("Calibration", display)
            key = cv2.waitKey(20) & 0xFF

            if key == 13 and len(current_points) >= 3:   # ENTER
                cv2.line(frame_display,
                         current_points[-1], current_points[0], color, 2)
                overlay = frame_display.copy()
                cv2.fillPoly(overlay, [np.array(current_points)], color)
                cv2.addWeighted(overlay, 0.15, frame_display, 0.85, 0, frame_display)
                cv2.imshow("Calibration", frame_display)
                cv2.waitKey(400)
                all_zones[zone_name] = current_points
                print(f"  ✓ Saved [{zone_name}] — {len(current_points)} points")
                break

            elif key == ord('r'):
                current_points = []
                frame_display  = base_frame.copy()
                draw_all_saved_zones(frame_display, all_zones)
                print("  ↺ Reset — click again")

            elif key == ord('s'):
                print(f"  ⏭ Skipped [{zone_name}]")
                break

        cv2.destroyAllWindows()

    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_zones, f, indent=2)

    print(f"\n{'═'*60}")
    print(f"✅  Calibration complete! {len(all_zones)} zones saved to '{OUTPUT_FILE}'")
    for name, pts in all_zones.items():
        print(f"  • {name:<30} {len(pts)} points")
    print(f"{'═'*60}")

    # Show final overview
    final = base_frame.copy()
    draw_all_saved_zones(final, all_zones)
    cv2.putText(final, "Calibration Complete — press any key to exit",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.namedWindow("Calibration Result", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibration Result", 1280, 960)
    cv2.imshow("Calibration Result", final)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()