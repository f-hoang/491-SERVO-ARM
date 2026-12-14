"""Run:  python3 test_all.py   (no hardware needed)"""
import math, time
import config as C
from servo_arm import Arm, angles_for, Unreachable, solve_ik
from vision import Vision
from sim import SimWorld, SimCamera
from sorter import Sorter

cfg = C.load()

for (r, z) in [(100, 12), (120, 30), (140, 12), (90, 70)]:
    t1, phi = solve_ik(cfg, r, z)
    a1 = math.radians(90 - t1); a2 = math.radians(phi)
    rr = cfg["arm"]["l1"]*math.cos(a1) + cfg["arm"]["l2"]*math.cos(a2)
    zz = C.shoulder_h(cfg) + cfg["arm"]["l1"]*math.sin(a1) + cfg["arm"]["l2"]*math.sin(a2)
    assert abs(rr-r) < 0.01 and abs(zz-z) < 0.01, (r, z, rr, zz)
print("IK forward check ok")

t1, phi = solve_ik(cfg, 120, C.shoulder_h(cfg) + 80)
assert abs(t1) < 0.01 and abs(phi) < 0.01
print("90-degree pose ok")

g = angles_for(cfg, 120, 0, 12)
assert abs(g["base"] - 90) < 1e-6, g
t1, phi = solve_ik(cfg, 120, 12)
assert abs(g["shoulder"] - (45 + t1)) < 1e-6 and abs(g["elbow"] - (90 + phi)) < 1e-6
assert abs(angles_for(cfg, 100, 30, 70)["base"] - (90 + math.degrees(math.atan2(30, 100)))) < 1e-6
home = {n: j["home"] for n, j in cfg["arm"]["joints"].items()}
assert home == {"base": 90, "gripper": 90, "shoulder": 45, "elbow": 90}, home
print("measured offsets ok (forward=90, shoulder up=45)")

for p in [(300, 0, 12), (100, 0, 400), (-50, 0, 12)]:
    try:
        angles_for(cfg, *p); raise SystemExit(f"should refuse {p}")
    except Unreachable:
        pass
print("unreachable refused ok")

vis = Vision(cfg)
x, y = 120.0, 10.0
assert all(abs(a-b) < 1e-3 for a, b in zip(vis.px_to_mm(*vis.mm_to_px(x, y)), (x, y)))
world = SimWorld(cfg, vis, fail_rate=0.0)
objs = vis.detect(world.frame())
assert len(objs) == len(world.objects), (len(objs), objs)
for o in world.objects:
    m = [d for d in objs if d["color"] == o["color"] and abs(d["mm"][0]-o["x"]) < 3 and abs(d["mm"][1]-o["y"]) < 3]
    assert m, ("missed", o)
    assert m[0]["shape"] == o["shape"], (o, m[0]["shape"])
print("vision detection ok:", len(objs), "objects, positions within 3 mm, shapes right")

def run(fail_rate, colors, shape="any"):
    cfg2 = C.load(); cfg2["calibration"]["calibrated"] = True
    v = Vision(cfg2); w = SimWorld(cfg2, v, fail_rate=fail_rate, seed=3)
    arm = Arm(cfg2, dry=True); arm.sim_hook = w.hook
    s = Sorter(cfg2, arm, SimCamera(w), v)
    s.start(colors, shape)
    s.thread.join(20)
    return s, w
s, w = run(0.0, ["red", "blue", "yellow"])
assert s.state == "DONE" and s.sorted == 6 and not w.objects, (s.state, s.sorted, w.objects)
s, w = run(0.4, ["red", "blue", "yellow"])
assert s.state == "DONE" and s.sorted + len(w.objects) == 6, (s.state, s.sorted)
print(f"sort ok; with 40% grasp failures: sorted {s.sorted}, failed attempts {s.failed}, left {len(w.objects)}")
s, w = run(0.0, ["red"], "circle")
assert s.sorted == 1 and len(w.objects) == 5, (s.sorted, len(w.objects))
print("trait filter ok (red circles only)")
s, w = run(0.0, ["yellow"], "rectangle")
assert s.sorted == 1 and len(w.objects) == 5, (s.sorted, len(w.objects))
print("trait filter ok (yellow rectangles only)")

cfg4 = C.load(); cfg4["calibration"]["calibrated"] = True
v4 = Vision(cfg4); w4 = SimWorld(cfg4, v4, fail_rate=0.0)
w4.objects.append({"color": "red", "shape": "square", "x": 120.0, "y": 100.0})
arm4 = Arm(cfg4, dry=True); arm4.sim_hook = w4.hook
s4 = Sorter(cfg4, arm4, SimCamera(w4), v4)
s4.start(["red", "blue", "yellow"]); s4.thread.join(20)
assert s4.state == "DONE" and s4.sorted == 6 and len(w4.objects) == 1, (s4.sorted, w4.objects)
print("objects off the board ignored ok")
w5 = SimWorld(cfg4, v4, fail_rate=0.0)
w5.objects.append({"color": "red", "shape": "square", "x": 120.0, "y": 65.0})
shown = v4.detect(w5.frame())
assert len(shown) == 6, len(shown)
assert len(v4.detect(w5.frame(), board_only=False)) == 7
cfgu = C.load(); vu = Vision(cfgu)
assert len(vu.detect(w5.frame())) == 7
print("off-board detections hidden from the overlay ok")

import cv2, numpy as np
from vision import color_mask
hsv = np.zeros((1, 4, 3), np.uint8)
hsv[0] = [[175, 200, 200], [5, 200, 200], [60, 200, 200], [20, 200, 200]]
m = color_mask(hsv, cfg["vision"]["colors"]["red"])[0]
assert list(m) == [255, 255, 0, 0], list(m)
print("red wrap ok")

cfg3 = C.load(); v = Vision(cfg3); w = SimWorld(cfg3, v)
s = Sorter(cfg3, Arm(cfg3, dry=True), SimCamera(w), v)
try:
    s.start(["red"]); raise SystemExit("should refuse")
except RuntimeError as e:
    assert "calibrate" in str(e)
print("uncalibrated start refused ok")

from app import build_app
app = build_app(sim=True)
c = app.test_client()
st = c.get("/api/status").get_json()
assert st["calibrated"] and st["sim"] and "base" in st["limits"]
html = c.get("/").get_data(as_text=True)
assert "491 Servo Arm" in html and "Tap corners" in html and "Start sorting" in html
assert c.post("/api/settings", json={"min_area": 1200}).status_code == 200
assert c.get("/api/status").get_json()["min_area"] == 1200
assert c.post("/api/settings", json={"min_area": 5}).status_code == 400
assert c.post("/api/settings", json={"min_area": 800}).status_code == 200
assert c.post("/api/start", json={"colors": ["red", "blue"], "shape": "any"}).status_code == 200
app.sorter.thread.join(20)
st = c.get("/api/status").get_json()
assert st["state"] == "DONE", st["state"]
assert c.post("/api/joint", json={"name": "base", "angle": 120}).status_code == 200
assert c.post("/api/joint", json={"name": "base", "angle": 200}).status_code == 400
assert c.post("/api/calibrate", json={"px": [[0,0]], "mm": []}).status_code == 400
assert c.get("/").status_code == 200
print("web API ok; final log:", st["log"][-1])
print("ALL TESTS PASSED")
