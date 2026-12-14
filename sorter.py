"""sorter.py - the pick-and-sort state machine.

Loop: park -> look -> choose an object -> pick and place -> park -> look again.
Verification is by camera: if the object is still where it was, the grasp
failed and it is retried (limited by sorting.max_retries); otherwise it counts
as sorted.
"""
import math
import threading
import time
from collections import deque

from servo_arm import Aborted, Unreachable


class Sorter:
    def __init__(self, cfg, arm, camera, vision):
        self.cfg = cfg
        self.arm = arm
        self.camera = camera
        self.vision = vision
        self.state = "IDLE"
        self.log = deque(maxlen=60)
        self.sorted = 0
        self.failed = 0
        self.skipped = 0
        self.thread = None
        self.stop_flag = threading.Event()

    def say(self, msg):
        self.log.append(f"{time.strftime('%H:%M:%S')} {msg}")

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def status(self):
        return {"state": self.state, "sorted": self.sorted, "failed": self.failed,
                "skipped": self.skipped, "log": list(self.log)}

    def start(self, colors, shape="any"):
        if self.running:
            raise RuntimeError("already running")
        if not self.cfg["calibration"]["calibrated"]:
            raise RuntimeError("calibrate the camera first")
        if not colors:
            raise RuntimeError("select at least one color")
        self.sorted = self.failed = self.skipped = 0
        self.arm.stop_event.clear()
        self.stop_flag.clear()
        self.thread = threading.Thread(target=self._run, args=(list(colors), shape),
                                       daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        self.arm.stop_event.set()

    def _look(self):
        """Park the arm out of view, wait, and return fresh detections."""
        self.arm.park()
        settle = 0.0 if self.arm.dry else self.cfg["motion"]["settle_s"]
        time.sleep(settle)
        frame = self.camera.latest()
        if frame is None:
            raise RuntimeError("no camera frame")
        return self.vision.detect(frame)

    def _on_board(self, x, y):
        """Same board check the camera uses (kept here as a second safety net)."""
        return self.vision.on_board(x, y)

    def _near_bin(self, x, y):
        r = self.cfg["sorting"]["bin_ignore_mm"]
        return any(math.hypot(x - bx, y - by) < r for bx, by in self.cfg["bins"].values())

    def _run(self, colors, shape):
        s = self.cfg["sorting"]
        tried = []
        try:
            self.say(f"Start: colors={colors} shape={shape}")
            while not self.stop_flag.is_set():
                self.state = "SCANNING"
                objs = self._look()
                cands = []
                for o in objs:
                    x, y = o["mm"]
                    if o["color"] not in colors:
                        continue
                    if shape != "any" and o["shape"] != shape:
                        continue
                    if not self._on_board(x, y) or self._near_bin(x, y):
                        continue
                    rec = next((t for t in tried if t[2] == o["color"] and
                                math.hypot(t[0] - x, t[1] - y) < s["match_mm"]), None)
                    if rec and rec[3] >= 1 + s["max_retries"]:
                        continue
                    cands.append((math.hypot(x - 120, y), o, rec))
                if not cands:
                    self.state = "DONE"
                    self.say("No more matching objects. Done.")
                    return
                cands.sort(key=lambda c: c[0])
                _, obj, rec = cands[0]
                x, y = obj["mm"]
                color = obj["color"]
                try:
                    self.arm.check_reachable(x, y, color)
                except Unreachable as e:
                    self.skipped += 1
                    tried.append([x, y, color, 99])
                    self.say(f"Skip {color} at ({x:.0f},{y:.0f}): {e}")
                    continue
                if rec is None:
                    rec = [x, y, color, 0]
                    tried.append(rec)
                rec[3] += 1
                self.state = "PICKING"
                self.say(f"Pick {color} {obj['shape']} at ({x:.0f},{y:.0f}) try {rec[3]}")
                self.arm.pick_and_place(x, y, color)
                self.state = "VERIFYING"
                after = self._look()
                still = any(a["color"] == color and
                            math.hypot(a["mm"][0] - x, a["mm"][1] - y) < s["match_mm"]
                            for a in after)
                if still:
                    self.failed += 1
                    self.say("Grasp failed (object still there)")
                else:
                    self.sorted += 1
                    self.say(f"Sorted {color} into its bin")
            self.state = "STOPPED"
            self.say("Stopped.")
        except Aborted:
            self.state = "STOPPED"
            self.say("Stopped (motion aborted).")
        except Exception as e:
            self.state = "ERROR"
            self.say(f"ERROR: {e}")
