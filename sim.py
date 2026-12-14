"""sim.py - a fake table so the whole system can run without the arm or camera.

SimWorld keeps a list of objects in mm, draws them as a camera image using the
current calibration, and removes one when the simulated gripper "grabs" it
(sometimes it fails, so retries get exercised).
"""
import random

import cv2
import numpy as np

BGR = {"red": (0, 0, 230), "blue": (230, 70, 0), "yellow": (0, 225, 225)}

START = [
    ("red", "square", 110, -30), ("blue", "circle", 120, 25),
    ("yellow", "rectangle", 100, 40), ("yellow", "circle", 135, -10),
    ("red", "circle", 128, 45), ("blue", "square", 95, -45),
]


class SimWorld:
    def __init__(self, cfg, vision, fail_rate=0.3, seed=1):
        self.cfg = cfg
        self.vision = vision
        self.rng = random.Random(seed)
        self.fail_rate = fail_rate
        self.objects = [{"color": c, "shape": s, "x": x, "y": y} for c, s, x, y in START]
        self.in_bins = []

    def reset(self):
        self.__init__(self.cfg, self.vision, self.fail_rate)

    def frame(self):
        v = self.cfg["vision"]
        img = np.full((v["height"], v["width"], 3), 205, np.uint8)
        for o in self.objects:
            u, w = self.vision.mm_to_px(o["x"], o["y"])
            u, w = int(u), int(w)
            col = BGR[o["color"]]
            if o["shape"] == "square":
                cv2.rectangle(img, (u - 18, w - 18), (u + 18, w + 18), col, -1)
            elif o["shape"] == "rectangle":
                box = cv2.boxPoints(((u, w), (60, 28), 30)).astype(np.int32)
                cv2.fillPoly(img, [box], col)
            elif o["shape"] == "circle":
                cv2.circle(img, (u, w), 20, col, -1)
            else:
                cv2.fillPoly(img, [np.array([[u, w - 16], [u - 15, w + 12], [u + 15, w + 12]])], col)
        return img

    def hook(self, x, y, color):
        """Called when the simulated gripper closes at (x, y)."""
        best = None
        for o in self.objects:
            d = ((o["x"] - x) ** 2 + (o["y"] - y) ** 2) ** 0.5
            if o["color"] == color and d < 15 and (best is None or d < best[0]):
                best = (d, o)
        if best and self.rng.random() >= self.fail_rate:
            self.objects.remove(best[1])
            self.in_bins.append(best[1])
            return True
        return False


class SimCamera:
    def __init__(self, world):
        self.world = world

    def latest(self):
        return self.world.frame()

    def close(self):
        pass
