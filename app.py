"""app.py - web control panel. Open http://<pi-ip>:5000 on a phone or PC.

    python3 app.py            # real arm + webcam
    python3 app.py --dry      # real webcam, arm movements only printed/simulated
    python3 app.py --sim      # no hardware at all (fake table): try the UI anywhere
"""
import argparse
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

import config as config_mod
from servo_arm import Aborted, Arm, Unreachable
from sorter import Sorter
from vision import Camera, Vision


def build_app(sim=False, dry=False, cfg=None):
    cfg = cfg or config_mod.load()
    vision = Vision(cfg)
    if sim:
        from sim import SimCamera, SimWorld
        world = SimWorld(cfg, vision)
        cfg["calibration"]["calibrated"] = True
        camera = SimCamera(world)
        arm = Arm(cfg, dry=True)
        arm.sim_hook = world.hook
    else:
        world = None
        v = cfg["vision"]
        camera = Camera(v["camera_index"], v["width"], v["height"])
        arm = Arm(cfg, dry=dry)
    sorter = Sorter(cfg, arm, camera, vision)
    app = Flask(__name__, static_folder="static")
    latest = {"objects": []}

    def busy():
        return sorter.running

    @app.get("/")
    def index():
        return send_from_directory("static", "index.html")

    @app.get("/video")
    def video():
        def gen():
            while True:
                frame = camera.latest()
                if frame is None:
                    time.sleep(0.1)
                    continue
                objs = vision.detect(frame)
                latest["objects"] = [{"color": o["color"], "shape": o["shape"], "area": int(o["area"]),
                                      "x": round(o["mm"][0]), "y": round(o["mm"][1])}
                                     for o in objs]
                ok, jpg = cv2.imencode(".jpg", vision.annotate(frame, objs))
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                           jpg.tobytes() + b"\r\n")
                time.sleep(0.08)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/status")
    def status():
        s = sorter.status()
        s.update({"busy": busy(), "dry": arm.dry, "sim": sim,
                  "calibrated": cfg["calibration"]["calibrated"],
                  "angles": {k: round(v) for k, v in arm.angles.items()},
                  "limits": {k: [j["lo"], j["hi"]] for k, j in cfg["arm"]["joints"].items()},
                  "objects": latest["objects"],
                  "colors": list(cfg["vision"]["colors"]),
                  "min_area": cfg["vision"]["min_area"],
                  "calibration": cfg["calibration"]})
        return jsonify(s)

    @app.post("/api/start")
    def start():
        d = request.get_json(force=True)
        try:
            sorter.start(d.get("colors", []), d.get("shape", "any"))
        except RuntimeError as e:
            return jsonify(error=str(e)), 409
        return jsonify(ok=True)

    @app.post("/api/stop")
    def stop():
        sorter.stop()
        return jsonify(ok=True)

    def manual(fn):
        if busy():
            return jsonify(error="sorter is running - press Stop first"), 409
        arm.stop_event.clear()
        try:
            fn()
        except (Unreachable, Aborted) as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True, angles={k: round(v) for k, v in arm.angles.items()})

    @app.post("/api/home")
    def home():
        return manual(arm.home)

    @app.post("/api/grip")
    def grip():
        closed = request.get_json(force=True).get("state") == "close"
        return manual(arm.close_gripper if closed else arm.open_gripper)

    @app.post("/api/joint")
    def joint():
        d = request.get_json(force=True)
        return manual(lambda: arm.move({d["name"]: float(d["angle"])}))

    @app.post("/api/settings")
    def settings():
        d = request.get_json(force=True)
        try:
            if "min_area" in d:
                v = int(d["min_area"])
                if not 50 <= v < cfg["vision"]["max_area"]:
                    raise ValueError("min area must be 50 to %d" % cfg["vision"]["max_area"])
                cfg["vision"]["min_area"] = v
        except (ValueError, TypeError) as e:
            return jsonify(error=str(e)), 400
        if not sim:
            config_mod.save(cfg)
        return jsonify(ok=True)

    @app.post("/api/calibrate")
    def calibrate():
        d = request.get_json(force=True)
        try:
            px, mm = d["px"], d["mm"]
            if len(px) != 4 or len(mm) != 4:
                raise ValueError("need exactly 4 points")
            vision.set_calibration(px, mm)
        except Exception as e:
            return jsonify(error=str(e)), 400
        cfg["calibration"].update({"calibrated": True, "px": px, "mm": mm})
        if not sim:
            config_mod.save(cfg)
        return jsonify(ok=True)

    if sim:
        @app.post("/api/sim/reset")
        def sim_reset():
            if busy():
                return jsonify(error="stop first"), 409
            world.reset()
            return jsonify(ok=True)

    app.sorter, app.arm, app.vision, app.world = sorter, arm, vision, world
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args()
    build_app(sim=a.sim, dry=a.dry).run(host=a.host, port=a.port, threaded=True)
