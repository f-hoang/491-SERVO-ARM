"""servo_arm.py - servo control and kinematics for the Waveshare 4-DOF arm.

Coordinates (mm), origin on the work surface under the base's turning axis:
    x = forward, y = left (from the arm's point of view), z = height above surface.

Measured: ch0 base (+ = left; faces forward at 90, usable about 45-135), ch1 gripper (90 = open,
56 = fully closed), ch2 shoulder (+ = leans forward; upper arm vertical at 45),
ch3 elbow (+ = raises forearm; forearm level at 90).
Home pose = facing forward, upper arm up, forearm level (an "L"), gripper open.

CLI:  python3 servo_arm.py [--dry] table | check | home | goto X Y Z | grip open|close | demo
START WITH THE ARM (POWER OFF) IN THE HOME POSE: the servos jump to it at startup.
"""
import argparse
import math
import sys
import threading
import time

import config as config_mod

DT = 0.02


class Unreachable(ValueError):
    """Target is outside the arm's reach or a joint's allowed range."""


class Aborted(Exception):
    """Motion stopped by the Stop button."""


def solve_ik(cfg, r, z):
    """Arm-plane IK (elbow-up). r: distance from the base axis, z: tip height.
    Returns (theta1, phi) in degrees: upper-arm tilt from vertical (+ forward)
    and forearm angle above horizontal (+ up)."""
    l1, l2 = cfg["arm"]["l1"], cfg["arm"]["l2"]
    dz = z - config_mod.shoulder_h(cfg)
    d = math.hypot(r, dz)
    if d > l1 + l2 - 1.0 or d < abs(l1 - l2) + 1.0:
        raise Unreachable(f"r={r:.0f} z={z:.0f} out of reach (d={d:.0f})")
    delta = math.atan2(dz, r)
    cos_b = (l1 ** 2 + d ** 2 - l2 ** 2) / (2 * l1 * d)
    beta = math.acos(max(-1.0, min(1.0, cos_b)))
    a1 = delta + beta
    ex, ez = l1 * math.cos(a1), l1 * math.sin(a1)
    a2 = math.atan2(dz - ez, r - ex)
    return 90.0 - math.degrees(a1), math.degrees(a2)


def angles_for(cfg, x, y, z):
    """Servo angles (degrees) for the gripper tip at x, y, z. Raises Unreachable."""
    arm = cfg["arm"]
    base = arm["base_forward"] + math.degrees(math.atan2(y, x))
    r = math.hypot(x, y) - arm["base_offset"]
    theta1, phi = solve_ik(cfg, r, z)
    angles = {"base": base,
              "shoulder": arm["shoulder_vertical"] + theta1,
              "elbow": arm["elbow_level"] + arm["elbow_sign"] * phi}
    for name, a in angles.items():
        j = arm["joints"][name]
        if not j["lo"] <= a <= j["hi"]:
            raise Unreachable(f"{name} needs {a:.0f} deg (allowed {j['lo']}-{j['hi']})")
    return angles


class Arm:
    def __init__(self, cfg, dry=False):
        self.cfg = cfg
        self.dry = dry
        self.stop_event = threading.Event()
        self.lock = threading.RLock()
        self.sim_hook = None
        joints = cfg["arm"]["joints"]
        self.angles = {n: float(j["home"]) for n, j in joints.items()}
        self.servos = {}
        if not dry:
            from adafruit_servokit import ServoKit
            kit = ServoKit(channels=16)
            for n, j in joints.items():
                s = kit.servo[j["ch"]]
                s.actuation_range = 180
                s.set_pulse_width_range(500, 2500)
                self.servos[n] = s
            print("Arm must be in the HOME pose (forward, upper arm up, forearm level). Starting in 3 s (Ctrl+C aborts)")
            time.sleep(3)
            for n in ("base", "shoulder", "elbow", "gripper"):
                self.servos[n].angle = self.angles[n]
                time.sleep(0.3)

    def _write(self, name, angle):
        self.angles[name] = angle
        if not self.dry:
            self.servos[name].angle = angle

    def move(self, targets, speed=None):
        speed = speed or self.cfg["arm"]["speed_deg_s"]
        joints = self.cfg["arm"]["joints"]
        for n, a in targets.items():
            j = joints[n]
            if not j["lo"] <= a <= j["hi"]:
                raise Unreachable(f"{n} {a:.0f} outside {j['lo']}-{j['hi']}")
        with self.lock:
            start = dict(self.angles)
            dist = max(abs(targets[n] - start[n]) for n in targets)
            steps = max(1, int(dist / (speed * DT)))
            for i in range(1, steps + 1):
                if self.stop_event.is_set():
                    raise Aborted()
                f = i / steps
                for n, t in targets.items():
                    self._write(n, start[n] + (t - start[n]) * f)
                if not self.dry:
                    time.sleep(DT)

    def goto(self, x, y, z, speed=None):
        self.move(angles_for(self.cfg, x, y, z), speed)

    def home(self):
        self.move({n: float(j["home"]) for n, j in self.cfg["arm"]["joints"].items()})

    def park(self):
        """Move to the park pose (out of the camera's view) with gripper open."""
        pose = self.cfg.get("park")
        if pose:
            self.move({k: float(v) for k, v in pose.items()})
        else:
            self.home()

    def open_gripper(self):
        self.move({"gripper": self.cfg["arm"]["grip_open"]})

    def close_gripper(self):
        self.move({"gripper": self.cfg["arm"]["grip_closed"]})

    def check_reachable(self, x, y, color):
        m = self.cfg["motion"]
        bx, by = self.cfg["bins"][color]
        for p in ((x, y, m["safe_z"]), (x, y, m["pick_z"]),
                  (bx, by, m["safe_z"]), (bx, by, m["drop_z"])):
            angles_for(self.cfg, *p)

    def pick_and_place(self, x, y, color):
        """Pick the object at (x, y) mm and drop it in the bin for `color`."""
        m = self.cfg["motion"]
        bx, by = self.cfg["bins"][color]
        self.check_reachable(x, y, color)
        self.open_gripper()
        self.goto(x, y, m["safe_z"])
        self.goto(x, y, m["pick_z"])
        self.close_gripper()
        if self.dry and self.sim_hook:
            self.sim_hook(x, y, color)
        elif not self.dry:
            time.sleep(0.4)
        self.goto(x, y, m["safe_z"])
        self.goto(bx, by, m["safe_z"])
        self.goto(bx, by, m["drop_z"])
        self.open_gripper()
        self.goto(bx, by, m["safe_z"])

    def relax(self):
        """Stop the servo pulses (joints go limp). Support the arm first."""
        for s in self.servos.values():
            s.angle = None


def print_table(cfg):
    a = cfg["arm"]
    print(f"L1={a['l1']} L2={a['l2']} shoulder height={config_mod.shoulder_h(cfg)} "
          f"elbow sign={a['elbow_sign']}")
    print(f"{'x':>5} {'y':>5} {'z':>4} | {'base':>5} {'shldr':>5} {'elbow':>5}")
    for z in (cfg["motion"]["safe_z"], cfg["motion"]["pick_z"]):
        for x in (80, 100, 120, 140, 160):
            for y in (-60, 0, 60):
                try:
                    g = angles_for(cfg, x, y, z)
                    print(f"{x:5} {y:5} {z:4.0f} | {g['base']:5.0f} {g['shoulder']:5.0f} {g['elbow']:5.0f}")
                except Unreachable as e:
                    print(f"{x:5} {y:5} {z:4.0f} | X  {e}")


def check(cfg):
    """Report whether every bin and the workspace corners are reachable."""
    m = cfg["motion"]
    print("Bins:")
    for color, (bx, by) in cfg["bins"].items():
        for z in (m["safe_z"], m["drop_z"]):
            try:
                angles_for(cfg, bx, by, z)
            except Unreachable as e:
                print(f"  {color:7} ({bx:.0f},{by:.0f}) z={z:.0f}: UNREACHABLE - {e}")
                break
        else:
            print(f"  {color:7} ({bx:.0f},{by:.0f}): ok")
    print("Workspace corners (pick height):")
    for x, y in cfg["calibration"]["mm"]:
        for z in (m["safe_z"], m["pick_z"]):
            try:
                angles_for(cfg, x, y, z)
            except Unreachable as e:
                print(f"  ({x:.0f},{y:.0f}) z={z:.0f}: UNREACHABLE - {e}")
                break
        else:
            print(f"  ({x:.0f},{y:.0f}): ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry", action="store_true", help="no hardware")
    p.add_argument("cmd", choices=["table", "check", "home", "goto", "grip", "demo"])
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    cfg = config_mod.load()
    if a.cmd == "table":
        print_table(cfg)
        return
    if a.cmd == "check":
        check(cfg)
        return
    arm = Arm(cfg, dry=a.dry)
    try:
        if a.cmd == "home":
            arm.home()
        elif a.cmd == "goto":
            arm.goto(*[float(v) for v in a.args[:3]])
        elif a.cmd == "grip":
            arm.open_gripper() if a.args[0] == "open" else arm.close_gripper()
        elif a.cmd == "demo":
            arm.pick_and_place(110.0, 0.0, "red")
            arm.home()
    except Unreachable as e:
        print("Refusing to move:", e)
        sys.exit(1)
    print("angles:", {k: round(v) for k, v in arm.angles.items()})


if __name__ == "__main__":
    main()
