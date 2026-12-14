"""config.py - one place for every setting. Edit config.json, not the code.

config.json only needs the values you want to CHANGE; anything missing falls
back to DEFAULTS below.
"""
import copy
import json
import os

PATH = os.environ.get(
    "SERVO_SORT_CONFIG",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))

DEFAULTS = {
    "arm": {
        "l1": 80.0,
        "l2": 120.0,
        "shoulder_table_h": 100.0,
        "work_raise": 50.0,
        "base_offset": 0.0,
        "base_forward": 90,
        "shoulder_vertical": 45,
        "elbow_level": 90,
        "elbow_sign": 1,
        "grip_open": 90,
        "grip_closed": 62,
        "speed_deg_s": 30.0,
        "joints": {
            "base":     {"ch": 0, "lo": 45, "hi": 135, "home": 90},
            "gripper":  {"ch": 1, "lo": 50, "hi": 95, "home": 90},
            "shoulder": {"ch": 2, "lo": 40, "hi": 150, "home": 45},
            "elbow":    {"ch": 3, "lo": 20, "hi": 160, "home": 90},
        },
    },
    "motion": {
        "safe_z": 70.0,
        "pick_z": 12.0,
        "drop_z": 50.0,
        "settle_s": 0.7,
    },
    "bins": {
        "red": [110.0, 90.0],
        "blue": [110.0, -90.0],
        "yellow": [150.0, -100.0],
    },
    "park": None,
    "vision": {
        "camera_index": 0,
        "width": 640,
        "height": 480,
        "min_area": 800,
        "max_area": 20000,
        "colors": {
            "red":    {"lo": [170, 120, 70], "hi": [10, 255, 255]},
            "blue":   {"lo": [95, 120, 50],  "hi": [130, 255, 255]},
            "yellow": {"lo": [20, 100, 100], "hi": [35, 255, 255]},
        },
    },
    "calibration": {
        "calibrated": False,
        "px": [[120, 300], [520, 300], [520, 60], [120, 60]],
        "mm": [[90, 50], [90, -50], [150, -50], [150, 50]],
    },
    "sorting": {
        "max_retries": 2,
        "bin_ignore_mm": 35.0,
        "match_mm": 15.0,
        "board_margin_mm": 10.0,
    },
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path=None):
    path = path or PATH
    try:
        with open(path) as f:
            return _merge(DEFAULTS, json.load(f))
    except FileNotFoundError:
        return copy.deepcopy(DEFAULTS)


def save(cfg, path=None):
    path = path or PATH
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)


def shoulder_h(cfg):
    return cfg["arm"]["shoulder_table_h"] - cfg["arm"]["work_raise"]
