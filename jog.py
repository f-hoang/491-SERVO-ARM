"""jog.py - move ONE servo channel to angles you type, slowly.

Usage:  python3 jog.py CHANNEL [START [MIN MAX]]
   e.g. python3 jog.py 3              start at 90, allowed 45..135
        python3 jog.py 0 135 100 175  base: start at 135, allowed 100..175
        python3 jog.py 2 45 40 100    shoulder: start at its "L" pose (45)
Then type an angle and press Enter. Type q to quit.

The servo jumps to START the moment the script begins, so put the joint
near START first (power off, by hand). Widen MIN/MAX in small steps only.
"""
import sys
import time
from adafruit_servokit import ServoKit

STEP_DEG = 0.5
STEP_DELAY_S = 0.02

if len(sys.argv) not in (2, 3, 5) or not sys.argv[1].isdigit():
    sys.exit("Usage: python3 jog.py CHANNEL [START [MIN MAX]]")
ch = int(sys.argv[1])
START = float(sys.argv[2]) if len(sys.argv) >= 3 else 90.0
MIN_DEG, MAX_DEG = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) == 5 else (45.0, 135.0)

kit = ServoKit(channels=16)
servo = kit.servo[ch]
servo.actuation_range = 180
servo.set_pulse_width_range(500, 2500)

current = START
servo.angle = current
print(f"Channel {ch} at {current:.0f} deg. Type an angle {MIN_DEG:.0f}-{MAX_DEG:.0f}, or q.")

while True:
    text = input("angle> ").strip().lower()
    if text in ("q", "quit", "exit"):
        break
    try:
        target = float(text)
    except ValueError:
        print("  Type a number or q.")
        continue
    target = max(MIN_DEG, min(MAX_DEG, target))
    step = STEP_DEG if target > current else -STEP_DEG
    while abs(target - current) > STEP_DEG:
        current += step
        servo.angle = current
        time.sleep(STEP_DELAY_S)
    current = target
    servo.angle = current
    print(f"  now at {current:.0f} deg")

print("Done. The servo keeps holding its position (cut VIN to make it limp).")
