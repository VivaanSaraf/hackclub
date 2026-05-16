import cv2
import numpy as np
import json
import os
import time
from picamera2 import Picamera2
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════

# Trained single-class Hot Wheels detector exported from Roboflow/Ultralytics.
MODEL_PATH     = "car_90_10_best.pt"
CAR_CLASSES    = {0}
CONF_THRESHOLD = 0.25


# YOLO input size — 320 is faster, 640 is more accurate
YOLO_IMGSZ = 320
HEADLESS = not bool(os.environ.get("DISPLAY"))
HEADLESS_MAX_FRAMES = int(os.environ.get("HEADLESS_MAX_FRAMES", "0"))

# ══════════════════════════════════════════════════════════
#  LOAD ZONES
# ══════════════════════════════════════════════════════════
with open("zones.json") as f:
    raw = json.load(f)

ZONES = {k: np.array(v, dtype=np.int32) for k, v in raw.items()}

LANE_DIRECTIONS = {
    "left_road_top_lane":       "right",
    "left_road_bottom_lane":    "left",
    "right_road_top_lane":      "right",
    "right_road_bottom_lane":   "left",
    "vertical_road_left_lane":  "up",
    "vertical_road_right_lane": "down",
}

SIGNAL_SIDES = {
    "LEFT":     ["left_road_top_lane",      "left_road_bottom_lane"],
    "RIGHT":    ["right_road_top_lane",     "right_road_bottom_lane"],
    "VERTICAL": ["vertical_road_left_lane", "vertical_road_right_lane"],
}
SIDE_ORDER = ["LEFT", "RIGHT", "VERTICAL"]

# ══════════════════════════════════════════════════════════
#  SIGNAL CONTROLLER
# ══════════════════════════════════════════════════════════
GREEN_DURATION  = 45
YELLOW_DURATION = 10

class SignalController:
    def __init__(self):
        self.side_idx    = 0
        self.phase       = "GREEN"
        self.phase_start = time.time()

    def update(self):
        elapsed = time.time() - self.phase_start
        if self.phase == "GREEN" and elapsed >= GREEN_DURATION:
            self.phase       = "YELLOW"
            self.phase_start = time.time()
        elif self.phase == "YELLOW" and elapsed >= YELLOW_DURATION:
            self.side_idx    = (self.side_idx + 1) % len(SIDE_ORDER)
            self.phase       = "GREEN"
            self.phase_start = time.time()

    def get_state(self, side_name):
        if side_name is None:
            return "RED"
        if side_name == SIDE_ORDER[self.side_idx]:
            return self.phase
        return "RED"

    def time_remaining(self):
        elapsed = time.time() - self.phase_start
        if self.phase == "GREEN":
            return max(0, GREEN_DURATION  - elapsed)
        return max(0, YELLOW_DURATION - elapsed)

    def active_side(self):
        return SIDE_ORDER[self.side_idx]


# ══════════════════════════════════════════════════════════
#  CAMERA
# ══════════════════════════════════════════════════════════
def init_camera():
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (1280, 980)}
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
# ══════════════════════════════════════════════════════════
def build_border_mask(frame_shape, border_poly):
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [border_poly], 255)
    return mask


# ══════════════════════════════════════════════════════════
#  YOLO CAR DETECTION
# ══════════════════════════════════════════════════════════
def load_model():
    print(f"⏳ Loading YOLO model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    # Warm up the model so first real frame isn't slow
    dummy = np.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), dtype=np.uint8)
    model(dummy, imgsz=YOLO_IMGSZ, verbose=False)
    print("✅ YOLO model ready")
    return model

def detect_cars_yolo(model, frame, border_mask):
    """
    Run YOLOv8n on frame, return list of dicts:
      { "bbox": (x,y,w,h), "conf": float, "class_id": int }
    Only returns detections whose centroid is inside the border mask.
    """
    results = model(
        frame,
        imgsz=YOLO_IMGSZ,
        conf=CONF_THRESHOLD,
        classes=list(CAR_CLASSES),
        verbose=False,
    )[0]

    detections = []
    for box in results.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls not in CAR_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w  = x2 - x1
        h  = y2 - y1
        cx = x1 + w // 2
        cy = y1 + h // 2

        # Skip if centroid is outside the detection border
        if border_mask is not None:
            # clamp to frame bounds
            bcy = min(max(cy, 0), border_mask.shape[0] - 1)
            bcx = min(max(cx, 0), border_mask.shape[1] - 1)
            if border_mask[bcy, bcx] == 0:
                continue

        detections.append({
            "bbox":     (x1, y1, w, h),
            "conf":     conf,
            "class_id": cls,
        })

    return detections


# ══════════════════════════════════════════════════════════
#  CENTROID TRACKER
# ══════════════════════════════════════════════════════════
def get_centroid(bbox):
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)

class CarTracker:
    def __init__(self, max_dist=80, max_lost=15):
        self.cars     = {}
        self.next_id  = 0
        self.max_dist = max_dist
        self.max_lost = max_lost
        self.lost     = {}

    def update(self, detections):
        """detections: list of dicts from detect_cars_yolo"""
        new_cars = {}
        used_ids = set()

        for det in detections:
            bbox     = det["bbox"]
            cx, cy   = get_centroid(bbox)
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
                if len(history) > 8:
                    history.pop(0)
                new_cars[best_id] = {
                    "centroid": (cx, cy),
                    "prev":     prev,
                    "bbox":     bbox,
                    "conf":     det["conf"],
                    "history":  history,
                }
                used_ids.add(best_id)
                self.lost[best_id] = 0
            else:
                new_cars[self.next_id] = {
                    "centroid": (cx, cy),
                    "prev":     (cx, cy),
                    "bbox":     bbox,
                    "conf":     det["conf"],
                    "history":  [],
                }
                self.lost[self.next_id] = 0
                self.next_id += 1

        # Keep recently lost cars to avoid ID flicker
        for cid, data in self.cars.items():
            if cid not in new_cars:
                self.lost[cid] = self.lost.get(cid, 0) + 1
                if self.lost[cid] <= self.max_lost:
                    new_cars[cid] = data

        self.cars = new_cars
        return new_cars


# ══════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════
def point_in_zone(point, polygon):
    return cv2.pointPolygonTest(
        polygon, (float(point[0]), float(point[1])), False
    ) >= 0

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

def find_car_zone(centroid):
    """Return the zone name the centroid falls in (skip border)."""
    for zone_name, poly in ZONES.items():
        if zone_name == "detection_border":
            continue
        if point_in_zone(centroid, poly):
            return zone_name
    return None


# ══════════════════════════════════════════════════════════
#  VIOLATION CHECKS
# ══════════════════════════════════════════════════════════
def check_stop_line(zone_name):
    """True if car is inside the intersection box."""
    return zone_name == "intersection_box"

def check_wrong_way(car_data, zone_name):
    if zone_name not in LANE_DIRECTIONS:
        return False
    history = car_data.get("history", [])
    if len(history) < 4:
        return False
    pts = history + [car_data["centroid"]]
    vx  = pts[-1][0] - pts[0][0]
    vy  = pts[-1][1] - pts[0][1]
    if np.hypot(vx, vy) < 8:   # ignore near-stationary
        return False
    expected = LANE_DIRECTIONS[zone_name]
    if expected == "right" and vx < -5:  return True
    if expected == "left"  and vx >  5:  return True
    if expected == "up"    and vy >  5:  return True
    if expected == "down"  and vy < -5:  return True
    return False


# ══════════════════════════════════════════════════════════
#  DRAWING
# ══════════════════════════════════════════════════════════
SIGNAL_COLORS = {
    "GREEN":  (0, 220, 0),
    "YELLOW": (0, 210, 255),
    "RED":    (0, 0, 220),
}

def draw_zones(frame, active_violations, signal_ctrl):
    for name, poly in ZONES.items():
        if name == "detection_border":
            cv2.polylines(frame, [poly], True, (0, 255, 255), 2)
            continue
        if name == "intersection_box":
            color = (0, 200, 200)
        elif name in active_violations:
            color = (0, 0, 255)
        else:
            side  = side_for_lane(name)
            state = signal_ctrl.get_state(side)
            color = SIGNAL_COLORS.get(state, (100, 100, 100))

        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [poly], True, color, 2)

        cx, cy = get_poly_center(poly)
        cv2.putText(frame, name.replace("_", " "),
                    (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, (255, 255, 255), 1)

def draw_cars(frame, tracked, violation_log, frame_count):
    for cid, data in tracked.items():
        x, y, w, h = data["bbox"]
        conf       = data.get("conf", 0)

        recent_viol = any(
            log["car_id"] == cid and (frame_count - log["frame"]) < 45
            for log in violation_log
        )
        color = (0, 0, 255) if recent_viol else (255, 140, 0)

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Label with ID + confidence
        label = f"Car {cid}  {conf:.0%}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x, y - lh - 6), (x + lw + 4, y), color, -1)
        cv2.putText(frame, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Centroid dot
        cx, cy = data["centroid"]
        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

        # Velocity arrow
        prev = data["prev"]
        if np.hypot(cx - prev[0], cy - prev[1]) > 2:
            cv2.arrowedLine(frame, prev, (cx, cy),
                            (0, 255, 255), 2, tipLength=0.5)

        # Zone label next to car
        zone = find_car_zone((cx, cy))
        if zone and zone != "detection_border":
            cv2.putText(frame, f"[{zone.replace('_',' ')}]",
                        (x, y + h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

def draw_signal_panel(frame, signal_ctrl):
    px, py = frame.shape[1] - 285, 10
    cv2.rectangle(frame, (px - 5, py - 5), (px + 275, py + 115), (20, 20, 20), -1)
    cv2.putText(frame, "SIGNAL STATUS", (px, py + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    for i, side in enumerate(SIDE_ORDER):
        state = signal_ctrl.get_state(side)
        color = SIGNAL_COLORS[state]
        y     = py + 42 + i * 26
        cv2.circle(frame, (px + 10, y), 8, color, -1)
        cv2.putText(frame, f"{side:<10}  {state}",
                    (px + 26, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)

    remaining = signal_ctrl.time_remaining()
    cv2.putText(frame,
                f"{signal_ctrl.active_side()} {signal_ctrl.phase}: {remaining:.1f}s",
                (px, py + 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

def draw_violation_messages(frame, messages):
    y = 90
    for msg in messages:
        # Red background pill
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (8, y - th - 4), (14 + tw, y + 4), (0, 0, 180), -1)
        cv2.putText(frame, msg, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        y += 36

def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def main():
    picam2      = init_camera()
    model       = load_model()
    tracker     = CarTracker()
    signal_ctrl = SignalController()

    # Build border mask
    if "detection_border" not in ZONES:
        print("⚠️  No 'detection_border' in zones.json — run calibrate_zones.py first")
        border_mask = None
    else:
        test_frame  = read_frame(picam2)
        border_mask = build_border_mask(test_frame.shape, ZONES["detection_border"])
        print("✅ Detection border mask ready")

    violation_log      = []
    violation_cooldown = {}
    frame_count        = 0

    # FPS tracking
    fps_counter = 0
    fps_timer   = time.time()
    fps         = 0.0

    print("\nPress Q to quit — signal cycles automatically")
    print(f"GREEN={GREEN_DURATION}s  YELLOW={YELLOW_DURATION}s  →  next side\n")
    if HEADLESS:
        print("ℹ️  Headless mode enabled — UI windows are disabled")

    while True:
        t0    = time.time()
        frame = read_frame(picam2)
        frame_count += 1

        signal_ctrl.update()

        key = (cv2.waitKey(1) & 0xFF) if not HEADLESS else -1
        if key == ord('q'):
            break
        if HEADLESS and HEADLESS_MAX_FRAMES and frame_count >= HEADLESS_MAX_FRAMES:
            break

        # ── YOLO detection ───────────────────────────────
        detections = detect_cars_yolo(model, frame, border_mask)
        tracked    = tracker.update(detections)

        # ── Violation checking ───────────────────────────
        active_violations  = set()
        violation_messages = []

        for cid, data in tracked.items():
            centroid    = data["centroid"]
            cooldown_ok = (frame_count - violation_cooldown.get(cid, -9999)) > 45

            car_zone = find_car_zone(centroid)
            if car_zone is None:
                continue

            car_side   = side_for_lane(car_zone)
            side_state = signal_ctrl.get_state(car_side)
            is_red     = (side_state == "RED")

            violations_this_car = []

            if is_red and check_stop_line(car_zone):
                violations_this_car.append("STOP LINE")

            if check_wrong_way(data, car_zone):
                violations_this_car.append("WRONG WAY")

            if violations_this_car and cooldown_ok:
                active_violations.add(car_zone)
                for v in violations_this_car:
                    msg = f"Car {cid}: {v} [{car_zone.replace('_',' ')}]"
                    violation_messages.append(msg)
                    print(f"🚨 {msg}")
                    violation_log.append({
                        "type":   v,
                        "car_id": cid,
                        "zone":   car_zone,
                        "side":   car_side,
                        "signal": side_state,
                        "pos":    centroid,
                        "frame":  frame_count,
                        "time":   time.strftime("%H:%M:%S"),
                    })
                    snap = frame.copy()
                    cv2.putText(snap, f"VIOLATION: {v}", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    ts = time.strftime("%H%M%S")
                    cv2.imwrite(f"violation_{cid}_{v.replace(' ','_')}_{ts}.jpg", snap)
                violation_cooldown[cid] = frame_count

        # ── Draw ────────────────────────────────────────
        draw_zones(frame, active_violations, signal_ctrl)
        draw_cars(frame, tracked, violation_log, frame_count)
        draw_signal_panel(frame, signal_ctrl)
        draw_violation_messages(frame, violation_messages)
        draw_fps(frame, fps)

        # Car + violation count bottom-right
        cv2.putText(frame,
                    f"Cars: {len(tracked)}   Violations: {len(violation_log)}",
                    (frame.shape[1] - 300, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        if not HEADLESS:
            cv2.imshow("Traffic Violation System", frame)

        # FPS calc
        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            fps         = fps_counter / (time.time() - fps_timer)
            fps_counter = 0
            fps_timer   = time.time()

    # ── Cleanup ─────────────────────────────────────────
    picam2.stop()
    if not HEADLESS:
        cv2.destroyAllWindows()

    with open("violations.json", "w") as f:
        json.dump(violation_log, f, indent=2)

    print(f"\n📋 {len(violation_log)} violations logged → violations.json")
    print("   Snapshots saved as violation_*.jpg")


if __name__ == "__main__":
    main()