"""vision.py - camera capture, color/shape detection, pixel <-> mm conversion."""
import threading
import time

import cv2
import numpy as np


class Camera:
    """Reads the webcam in a background thread; latest() returns the newest frame."""

    def __init__(self, index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
            else:
                time.sleep(0.1)

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def close(self):
        self.running = False
        self.cap.release()


def color_mask(hsv, rng):
    """White where the pixel is inside the HSV range.

    rng is {"lo": [h, s, v], "hi": [h, s, v]}. If lo hue > hi hue the range
    wraps around the hue circle (red: 170 -> 10), so it is built from two pieces.
    An older list of [lo, hi] pairs is still accepted.
    """
    if isinstance(rng, (list, tuple)):
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in rng:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        return mask
    (h1, s1, v1), (h2, s2, v2) = rng["lo"], rng["hi"]
    if h1 <= h2:
        return cv2.inRange(hsv, np.array([h1, s1, v1], np.uint8), np.array([h2, s2, v2], np.uint8))
    upper = cv2.inRange(hsv, np.array([h1, s1, v1], np.uint8), np.array([179, s2, v2], np.uint8))
    lower = cv2.inRange(hsv, np.array([0, s1, v1], np.uint8), np.array([h2, s2, v2], np.uint8))
    return cv2.bitwise_or(upper, lower)


def classify_shape(contour):
    """triangle / square / rectangle / circle / other.

    Same idea as the team's contours.classify() (corner count from
    approxPolyDP, square vs rectangle by aspect ratio). The aspect ratio uses
    minAreaRect so a brick lying at an angle is measured along its own sides.
    """
    peri = cv2.arcLength(contour, True)
    if peri == 0:
        return "other"
    area = cv2.contourArea(contour)
    circ = 4 * np.pi * area / (peri * peri)
    if circ > 0.85:
        return "circle"
    n = len(cv2.approxPolyDP(contour, 0.03 * peri, True))
    if n == 3:
        return "triangle"
    if n == 4:
        (_, _), (w, h), _ = cv2.minAreaRect(contour)
        if max(w, h) == 0:
            return "other"
        return "square" if min(w, h) / max(w, h) >= 0.9 else "rectangle"
    if n > 6:
        return "circle"
    return "other"


class Vision:
    def __init__(self, cfg):
        self.cfg = cfg
        self.H = None
        self.H_inv = None
        self.set_calibration(cfg["calibration"]["px"], cfg["calibration"]["mm"])

    def set_calibration(self, px, mm):
        src = np.float32(px)
        dst = np.float32(mm)
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.H_inv = np.linalg.inv(self.H)

    def px_to_mm(self, u, v):
        p = cv2.perspectiveTransform(np.float32([[[u, v]]]), self.H)[0][0]
        return float(p[0]), float(p[1])

    def mm_to_px(self, x, y):
        p = cv2.perspectiveTransform(np.float32([[[x, y]]]), self.H_inv)[0][0]
        return float(p[0]), float(p[1])

    def on_board(self, x, y):
        """True if (x, y) mm is inside the calibrated board (plus a small margin)."""
        pts = self.cfg["calibration"]["mm"]
        m = self.cfg["sorting"]["board_margin_mm"]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return (min(xs) - m <= x <= max(xs) + m) and (min(ys) - m <= y <= max(ys) + m)

    def detect(self, frame, board_only=True):
        """Return a list of {color, shape, px:(u,v), mm:(x,y), area, bbox}.

        Once the camera is calibrated, objects whose centre is off the board are
        left out (board_only=True), so stray things never show up in the
        overlay or the sorter. Before calibration everything is shown, because
        the board is not defined yet.
        """
        v = self.cfg["vision"]
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)
        hide_off_board = board_only and self.cfg["calibration"]["calibrated"]
        found = []
        for color, ranges in v["colors"].items():
            mask = color_mask(hsv, ranges)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area < v["min_area"] or area > v["max_area"]:
                    continue
                m = cv2.moments(c)
                if m["m00"] == 0:
                    continue
                u, w = m["m10"] / m["m00"], m["m01"] / m["m00"]
                x, y = self.px_to_mm(u, w)
                if hide_off_board and not self.on_board(x, y):
                    continue
                found.append({"color": color, "shape": classify_shape(c),
                              "px": (u, w), "mm": (x, y), "area": area,
                              "bbox": cv2.boundingRect(c)})
        return found

    def annotate(self, frame, objects):
        out = frame.copy()
        for i, p in enumerate(self.cfg["calibration"]["px"]):
            cv2.circle(out, (int(p[0]), int(p[1])), 6, (255, 255, 255), 2)
            cv2.putText(out, str(i + 1), (int(p[0]) + 8, int(p[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for o in objects:
            x, y, w, h = o["bbox"]
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 2)
            label = f"{o['color']} {o['shape']} ({o['mm'][0]:.0f},{o['mm'][1]:.0f})"
            cv2.putText(out, label, (x, max(12, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return out
