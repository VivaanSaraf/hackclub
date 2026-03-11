import cv2
import numpy as np
import json
import time
from picamera2 import Picamera2

# ══════════════════════════════════════════════════════════
#  LOAD ZONES
# ══════════════════════════════════════════════════════════
with open("zones.json") as f:
    raw = json.load(f)

ZONES = {k: np.array(v, dtype=np.int32) for k, v in raw.items()}

# Legal direction for each lane
LANE_DIRECTIONS = {
    "left_road_top_lane":       "right",
    "left_road_bottom_lane":    "left",
    "right_road_top_lane":      "right",
    "right_road_bottom_lane":   "left",
    "vertical_road_left_lane":  "up",
    "vertical_road_right_lane": "down",
}

# Which lanes belong to each signal side
SIGNAL_SIDES = {
    "LEFT":     ["left_road_top_lane",       "left_road_bottom_lane"],
    "RIGHT":    ["right_road_top_lane",       "right_road_bottom_lane"],
    "VERTICAL": ["vertical_road_left_lane",   "vertical_road_right_lane"],
}
SIDE_ORDER = ["LEFT", "RIGHT", "VERTICAL"]   # rotation order

# ══════════════════════════════════════════════════════════
#  SIGNAL TIMER
#  Cycle per side: GREEN(45s) → YELLOW(10s) → RED until next side
#  At any moment exactly ONE side is green/yellow;
#  the other two sides are red.
# ══════════════════════════════════════════════════════════
GREEN_DURATION  = 45   # seconds
YELLOW_DURATION = 10   # seconds
# RED duration = (GREEN + YELLOW) * 2  (while other 2 sides take their turn)

class SignalController:
    def __init__(self):
        self.side_idx   = 0           # which side is currently active
        self.phase      = "GREEN"     # GREEN | YELLOW | RED (transitioning)
        self.phase_start = time.time()

    def update(self):
        elapsed = time.time() - self.phase_start

        if self.phase == "GREEN" and elapsed >= GREEN_DURATION:
            self.phase       = "YELLOW"
            self.phase_start = time.time()

        elif self.phase == "YELLOW" and elapsed >= YELLOW_DURATION:
            # Move to next side, reset to GREEN
            self.side_idx    = (self.side_idx + 1) % len(SIDE_ORDER)
            self.phase       = "GREEN"
            self.phase_start = time.time()

    def get_state(self, side_name):
        """Return signal state (GREEN/YELLOW/RED) for a given side name."""
        active_side = SIDE_ORDER[self.side_idx]
        if side_name == active_side:
            return self.phase          # GREEN or YELLOW
        return "RED"

    def time_remaining(self):
        elapsed = time.time() - self.phase_start
        if self.phase == "GREEN":
            return max(0, GREEN_DURATION - elapsed)
        elif self.phase == "YELLOW":
            return max(0, YELLOW_DURATION - elapsed)
        return 0

    def active_side(self):
        return SIDE_ORDER[self.side_idx]


# ══════════════════════════════════════════════════════════
#  CAMERA
# ══════════════════════════════════════════════════════════
def init_camera():
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (1280, 960)}
    ))
    picam2.start()
    time.sleep(2)
    print("✅ Camera ready")
    return picam2

def read_frame(picam2):
    frame = picam2.capture_array()
    # return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


# ══════════════════════════════════════════════════════════
#  DETECTION BORDER MASK
#  Everything outside the border polygon is ignored
# ══════════════════════════════════════════════════════════
def build_border_mask(frame_shape, border_poly):
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [border_poly], 255)
    return mask

def apply_border_mask(frame, mask):
    """Black out everything outside the detection border."""
    masked = frame.copy()
    masked[mask == 0] = 0
    return masked


# ══════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════
def point_in_zone(point, polygon):
    return cv2.pointPolygonTest(
        polygon, (float(point[0]), float(point[1])), False
    ) >= 0

def get_centroid(bbox):
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)

def get_poly_center(polygon):
    M = cv2.moments(polygon)
    if M["m00"] != 0:
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    return (0, 0)

def side_for_lane(lane_name):
    for side, lanes in SIGNAL_SIDES.items():
        if lane_name in lanes:
            return side
    return None


# ══════════════════════════════════════════════════════════
#  DRAWING
# ══════════════════════════════════════════════════════════
SIGNAL_COLORS = {
    "GREEN":  (0, 220, 0),
    "YELLOW": (0, 210, 255),
    "RED":    (0, 0, 220),
}

def draw_zones(frame, zones, active_violations, signal_ctrl):
    for name, poly in zones.items():
        if name == "detection_border":
            cv2.polylines(frame, [poly], True, (0, 255, 255), 2)
            continue
        if name == "intersection_box":
            color = (200, 200, 0)
        elif name in active_violations:
            color = (0, 0, 255)
        else:
            side  = side_for_lane(name)
            state = signal_ctrl.get_state(side) if side else "RED"
            color = SIGNAL_COLORS.get(state, (100, 100, 100))

        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [poly], True, color, 2)

        cx, cy = get_poly_center(poly)
        cv2.putText(frame, name.replace("_", " "),
                    (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, (255, 255, 255), 1)


def draw_signal_panel(frame, signal_ctrl):
    """Draw a signal status panel for all 3 sides in top-right corner."""
    panel_x, panel_y = frame.shape[1] - 280, 10
    panel_w, panel_h = 270, 110
    cv2.rectangle(frame,
                  (panel_x - 5, panel_y - 5),
                  (panel_x + panel_w, panel_y + panel_h),
                  (20, 20, 20), -1)
    cv2.putText(frame, "SIGNAL STATUS",
                (panel_x, panel_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    for i, side in enumerate(SIDE_ORDER):
        state = signal_ctrl.get_state(side)
        color = SIGNAL_COLORS[state]
        y     = panel_y + 40 + i * 25
        # Indicator circle
        cv2.circle(frame, (panel_x + 10, y), 8, color, -1)
        # Side name + state
        label = f"{side:<10}  {state}"
        cv2.putText(frame, label, (panel_x + 25, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)

    # Timer for active phase
    remaining = signal_ctrl.time_remaining()
    active    = signal_ctrl.active_side()
    phase     = signal_ctrl.phase
    timer_txt = f"{active} {phase}: {remaining:.1f}s"
    cv2.putText(frame, timer_txt,
                (panel_x, panel_y + panel_h - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)


def draw_violation_messages(frame, messages):
    y = 90
    for msg in messages:
        cv2.putText(frame, msg, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y += 32


# ══════════════════════════════════════════════════════════
#  CAR DETECTION — Background Subtraction (border-masked)
# ══════════════════════════════════════════════════════════
bg_sub = cv2.createBackgroundSubtractorMOG2(
    history=200, varThreshold=50, detectShadows=False
)
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

def detect_cars(frame, border_mask):
    # Only look inside the detection border
    masked = apply_border_mask(frame, border_mask)
    fg = bg_sub.apply(masked)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, MORPH_KERNEL)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  MORPH_KERNEL)
    # Also restrict fg to border mask
    fg = cv2.bitwise_and(fg, fg, mask=border_mask)

    contours, _ = cv2.findContours(
        fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cars = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 300 < area < 10000:
            cars.append(cv2.boundingRect(cnt))
    return cars


# ══════════════════════════════════════════════════════════
#  CENTROID TRACKER
# ══════════════════════════════════════════════════════════
class CarTracker:
    def __init__(self, max_dist=60, max_lost=10):
        self.cars     = {}
        self.next_id  = 0
        self.max_dist = max_dist
        self.max_lost = max_lost
        self.lost     = {}

    def update(self, detections):
        new_cars = {}
        used_ids = set()

        for bbox in detections:
            cx, cy    = get_centroid(bbox)
            best_id, best_dist = None, self.max_dist

            for cid, data in self.cars.items():
                if cid in used_ids:
                    continue
                d = np.hypot(cx - data["centroid"][0],
                             cy - data["centroid"][1])
                if d < best_dist:
                    best_id, best_dist = cid, d

            if best_id is not None:
                prev    = self.cars[best_id]["centroid"]
                history = self.cars[best_id].get("history", [])
                history.append(prev)
                if len(history) > 5:
                    history.pop(0)
                new_cars[best_id] = {
                    "centroid": (cx, cy), "prev": prev,
                    "bbox": bbox, "history": history,
                }
                used_ids.add(best_id)
                self.lost[best_id] = 0
            else:
                new_cars[self.next_id] = {
                    "centroid": (cx, cy), "prev": (cx, cy),
                    "bbox": bbox, "history": [],
                }
                self.lost[self.next_id] = 0
                self.next_id += 1

        for cid, data in self.cars.items():
            if cid not in new_cars:
                self.lost[cid] = self.lost.get(cid, 0) + 1
                if self.lost[cid] <= self.max_lost:
                    new_cars[cid] = data

        self.cars = new_cars
        return new_cars


# ══════════════════════════════════════════════════════════
#  VIOLATION CHECKS
# ══════════════════════════════════════════════════════════
def check_stop_line_violation(zone_name):
    """Car is inside the intersection box while its side is RED."""
    return zone_name == "intersection_box"

def check_wrong_way(car_data, zone_name):
    if zone_name not in LANE_DIRECTIONS:
        return False
    history = car_data.get("history", [])
    if len(history) < 3:
        return False
    pts  = history + [car_data["centroid"]]
    vx   = pts[-1][0] - pts[0][0]
    vy   = pts[-1][1] - pts[0][1]
    if np.hypot(vx, vy) < 5:
        return False
    expected = LANE_DIRECTIONS[zone_name]
    if expected == "right" and vx < -3:  return True
    if expected == "left"  and vx >  3:  return True
    if expected == "up"    and vy >  3:  return True
    if expected == "down"  and vy < -3:  return True
    return False


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def main():
    picam2  = init_camera()
    tracker = CarTracker()
    signal_ctrl = SignalController()

    # Build detection border mask once
    if "detection_border" not in ZONES:
        print("⚠️  WARNING: 'detection_border' not found in zones.json")
        print("   Run calibrate_zones.py first and define the border.")
        border_mask = None
    else:
        # Grab a test frame to get frame shape
        test_frame  = read_frame(picam2)
        border_mask = build_border_mask(test_frame.shape, ZONES["detection_border"])
        print("✅ Detection border mask built")

    violation_log      = []
    frame_count        = 0
    violation_cooldown = {}   # car_id → last logged frame

    print("\nControls:  Q = Quit  (signal cycles automatically)")
    print(f"Cycle: GREEN {GREEN_DURATION}s → YELLOW {YELLOW_DURATION}s → next side\n")

    while True:
        frame = read_frame(picam2)
        frame_count += 1

        # Update signal state
        signal_ctrl.update()

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        # ── Detect & track ───────────────────────────────
        if border_mask is not None:
            cars_raw = detect_cars(frame, border_mask)
        else:
            cars_raw = detect_cars(frame,
                                   np.ones(frame.shape[:2], dtype=np.uint8) * 255)
        tracked = tracker.update(cars_raw)

        active_violations  = set()
        violation_messages = []

        for cid, data in tracked.items():
            centroid     = data["centroid"]
            cooldown_ok  = (frame_count - violation_cooldown.get(cid, -999)) > 30

            # Find which zone the car is in
            car_zone = None
            for zone_name, poly in ZONES.items():
                if zone_name == "detection_border":
                    continue
                if point_in_zone(centroid, poly):
                    car_zone = zone_name
                    break

            if car_zone is None:
                continue

            # Which signal side controls this lane?
            car_side  = side_for_lane(car_zone)
            side_state = signal_ctrl.get_state(car_side) if car_side else "GREEN"
            is_red     = (side_state == "RED")

            violations_this_car = []

            # ── Stop line check (only on RED) ────────────
            if is_red and check_stop_line_violation(car_zone):
                violations_this_car.append("STOP LINE")

            # ── Wrong way (always check) ─────────────────
            if check_wrong_way(data, car_zone):
                violations_this_car.append("WRONG WAY")

            if violations_this_car and cooldown_ok:
                active_violations.add(car_zone)
                for v in violations_this_car:
                    msg = f"Car {cid}: {v}  [{car_zone.replace('_',' ')}]"
                    violation_messages.append(msg)
                    print(f"🚨 {msg}")
                    violation_log.append({
                        "type":    v,
                        "car_id":  cid,
                        "zone":    car_zone,
                        "side":    car_side,
                        "signal":  side_state,
                        "pos":     centroid,
                        "frame":   frame_count,
                        "time":    time.strftime("%H:%M:%S"),
                    })
                    snap = frame.copy()
                    cv2.putText(snap, f"VIOLATION: {v}", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.imwrite(
                        f"violation_{cid}_{v.replace(' ','_')}_{frame_count}.jpg",
                        snap
                    )
                violation_cooldown[cid] = frame_count

        # ── Draw detection border ─────────────────────────
        if "detection_border" in ZONES:
            cv2.polylines(frame, [ZONES["detection_border"]], True,
                          (0, 255, 255), 2)

        # ── Draw zones ────────────────────────────────────
        draw_zones(frame, ZONES, active_violations, signal_ctrl)

        # ── Draw cars ─────────────────────────────────────
        for cid, data in tracked.items():
            x, y, w, h = data["bbox"]
            recent_violation = any(
                log["car_id"] == cid and (frame_count - log["frame"]) < 30
                for log in violation_log
            )
            color = (0, 0, 255) if recent_violation else (255, 140, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"Car {cid}", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            # Velocity arrow
            prev = data["prev"]
            cx, cy = data["centroid"]
            if np.hypot(cx - prev[0], cy - prev[1]) > 2:
                cv2.arrowedLine(frame, prev, (cx, cy),
                                (0, 255, 255), 2, tipLength=0.4)

        # ── HUD ───────────────────────────────────────────
        draw_signal_panel(frame, signal_ctrl)
        draw_violation_messages(frame, violation_messages)

        cv2.putText(frame,
                    f"Cars: {len(tracked)}  Frame: {frame_count}  "
                    f"Violations: {len(violation_log)}",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Traffic Violation System", frame)

    # ── Cleanup ───────────────────────────────────────────
    picam2.stop()
    cv2.destroyAllWindows()

    with open("violations.json", "w") as f:
        json.dump(violation_log, f, indent=2)

    print(f"\n📋 Session ended — {len(violation_log)} violations logged → violations.json")


if __name__ == "__main__":
    main()