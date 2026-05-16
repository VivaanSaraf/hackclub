import cv2
import numpy as np
import json
import time
from picamera2 import Picamera2

# ── Calibration items for the T-junction ────────────────
# detection_border MUST be first — it defines the active area
CALIBRATION_ITEMS = [
    {
        "name": "detection_border",
        "kind": "polygon",
        "min_points": 4,
        "max_points": 4,
        "color": (0, 255, 255),
        "instruction": "🔲 Click the 4 corners of the ENTIRE ROAD PAPER boundary",
    },
    {
        "name": "left_road_top_lane",
        "kind": "line",
        "min_points": 2,
        "color": (0, 255, 0),
        "instruction": "→  Click 2+ points along the TOP lane on the LEFT side (cars go RIGHT)",
    },
    {
        "name": "left_road_bottom_lane",
        "kind": "line",
        "min_points": 2,
        "color": (0, 255, 0),
        "instruction": "←  Click 2+ points along the BOTTOM lane on the LEFT side (cars go LEFT)",
    },
    {
        "name": "right_road_top_lane",
        "kind": "line",
        "min_points": 2,
        "color": (0, 200, 100),
        "instruction": "→  Click 2+ points along the TOP lane on the RIGHT side (cars go RIGHT)",
    },
    {
        "name": "right_road_bottom_lane",
        "kind": "line",
        "min_points": 2,
        "color": (0, 200, 100),
        "instruction": "←  Click 2+ points along the BOTTOM lane on the RIGHT side (cars go LEFT)",
    },
    {
        "name": "vertical_road_left_lane",
        "kind": "line",
        "min_points": 2,
        "color": (100, 255, 0),
        "instruction": "↑  Click 2+ points along the LEFT lane of the VERTICAL road (cars go UP)",
    },
    {
        "name": "vertical_road_right_lane",
        "kind": "line",
        "min_points": 2,
        "color": (100, 255, 0),
        "instruction": "↓  Click 2+ points along the RIGHT lane of the VERTICAL road (cars go DOWN)",
    },
    {
        "name": "left_center_divider",
        "kind": "line",
        "min_points": 2,
        "color": (180, 180, 180),
        "instruction": "║  Click 2+ points along the LEFT road center divider",
    },
    {
        "name": "right_center_divider",
        "kind": "line",
        "min_points": 2,
        "color": (180, 180, 180),
        "instruction": "║  Click 2+ points along the RIGHT road center divider",
    },
    {
        "name": "vertical_center_divider",
        "kind": "line",
        "min_points": 2,
        "color": (180, 180, 180),
        "instruction": "║  Click 2+ points along the VERTICAL road center divider",
    },
    {
        "name": "intersection_box",
        "kind": "polygon",
        "min_points": 4,
        "max_points": 4,
        "color": (0, 200, 255),
        "instruction": "⬛ Click the 4 corners of the CENTER intersection box",
    },
]

ITEMS_BY_NAME = {item["name"]: item for item in CALIBRATION_ITEMS}
ZONE_COLORS = {item["name"]: item["color"] for item in CALIBRATION_ITEMS}

OUTPUT_FILE = "zones.json"

current_points = []
frame_display  = None
base_frame     = None


def mouse_click(event, x, y, flags, param):
    global current_points, frame_display
    if event == cv2.EVENT_LBUTTONDOWN:
        max_points = param.get("max_points")
        if max_points is not None and len(current_points) >= max_points:
            return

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


def draw_saved_item(frame, name, points):
    item  = ITEMS_BY_NAME.get(name, {})
    kind  = item.get("kind", "polygon")
    color = ZONE_COLORS.get(name, (180, 180, 180))
    poly  = np.array(points, dtype=np.int32)

    if kind == "polygon" and len(poly) >= 3:
        cv2.polylines(frame, [poly], True, color, 1)
        M = cv2.moments(poly)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(frame, name.replace("_", " "),
                        (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3, color, 1)
        return

    if len(poly) >= 2:
        cv2.polylines(frame, [poly], False, color, 2)
        mid = tuple(np.mean(poly, axis=0).astype(int))
        cv2.putText(frame, name.replace("_", " "),
                    (mid[0] - 40, mid[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, color, 1)


def draw_all_saved_zones(frame, saved_zones):
    for name, points in saved_zones.items():
        draw_saved_item(frame, name, points)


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

    for item in CALIBRATION_ITEMS:
        zone_name = item["name"]
        current_points = []
        frame_display  = base_frame.copy()
        draw_all_saved_zones(frame_display, all_zones)

        color          = item["color"]
        instruction    = item["instruction"]
        required_pts   = item["min_points"]
        max_points     = item.get("max_points")
        idx            = CALIBRATION_ITEMS.index(item) + 1
        point_hint     = f"{required_pts}" if max_points == required_pts else f"{required_pts}+"

        print(f"\n{'─'*60}")
        print(f"  Zone {idx}/{len(CALIBRATION_ITEMS)}: {zone_name}")
        print(f"  {instruction}")
        print(f"  Need {point_hint} points | ENTER=confirm | R=reset | S=skip")
        print(f"{'─'*60}")

        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Calibration", 1280, 960)
        cv2.setMouseCallback(
            "Calibration",
            mouse_click,
            {"color": color, "max_points": max_points},
        )

        while True:
            display = frame_display.copy()

            cv2.rectangle(display, (0, 0), (1280, 75), (20, 20, 20), -1)
            cv2.putText(display,
                        f"[{idx}/{len(CALIBRATION_ITEMS)}]  {zone_name.replace('_',' ').upper()}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(display, instruction,
                        (10, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (200, 200, 200), 1)
            cv2.rectangle(display, (0, 920), (1280, 960), (20, 20, 20), -1)
            cv2.putText(display,
                        f"Points: {len(current_points)}   Need: {point_hint}   ENTER=confirm  R=reset  S=skip",
                        (10, 948), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (180, 180, 180), 1)

            if item["kind"] == "polygon" and len(current_points) >= 3:
                cv2.line(display, current_points[-1], current_points[0], color, 1)
            elif item["kind"] == "line" and len(current_points) >= 2:
                cv2.polylines(display,
                              [np.array(current_points, dtype=np.int32)],
                              False, color, 2)

            cv2.imshow("Calibration", display)
            key = cv2.waitKey(20) & 0xFF

            if key == 13 and len(current_points) >= required_pts:   # ENTER
                if item["kind"] == "polygon":
                    cv2.line(frame_display,
                             current_points[-1], current_points[0], color, 2)
                    overlay = frame_display.copy()
                    cv2.fillPoly(overlay, [np.array(current_points)], color)
                    cv2.addWeighted(overlay, 0.15, frame_display, 0.85, 0, frame_display)
                else:
                    cv2.polylines(frame_display,
                                  [np.array(current_points, dtype=np.int32)],
                                  False, color, 3)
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