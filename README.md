# servo_sort - vision-guided pick and sort for the Waveshare arm

Setup on the Pi (once):
    source ~/arm-env/bin/activate
    pip install -r requirements.txt        # I2C must be enabled (raspi-config)

Try the whole UI with NO hardware (any computer):
    python3 app.py --sim                   # open http://localhost:5000
    python3 test_all.py                    # automatic checks

On the arm (power off: set the arm by hand to the HOME pose - facing forward,
upper arm up, forearm level, gripper open - then power VIN):
    python3 servo_arm.py table             # joint angles for sample points
    python3 servo_arm.py check             # are all bins and workspace corners reachable?
    python3 jog.py 0 90 45 135             # base: confirm it reaches 45 and 135 each way
    python3 jog.py 1                       # find grip_closed, then set it in config.json
    python3 app.py --dry                   # real camera, arm only simulated
    python3 app.py                         # everything real

Order of first-time setup:
 1. 50 mm board in front of the arm, objects 80-160 mm from the base axis.
 2. Tape 4 corners on the board; measure each corner in mm (x forward, y left).
 3. Camera above the board. Open the page, tap the 4 corners, enter the mm, Save.
 4. Put a block under the camera: check the label shows the right x,y (mm).
 5. Manual sliders + Home: confirm each joint moves the right way.
 6. Measure bins (config.json "bins"), set "grip_closed", then Start with one block.

Settings live in config.json (only the values you change; see config.py for all).
STOP aborts the motion; the arm holds position. Unplug VIN to make it limp.

## v5 changes
- Three colors only: red, blue, yellow (green removed; three bins).
- Colors are `{"lo": [h,s,v], "hi": [h,s,v]}`. When lo hue > hi hue the range wraps (red 170 -> 10).
- `min_area` is 800 px (tiny specks are ignored); `max_area` 20000.
- Objects off the board are hidden from the video overlay once calibrated
  (before calibration everything is shown so you can tap the corners).
- Shapes: square, rectangle, circle, triangle, other (square vs rectangle by
  aspect ratio, measured along the brick's own sides so tilted bricks work).
- The arm's own blue parts can still be detected if they are inside the board
  area: park the arm out of view ("park" in config.json) or cover them with tape.

## v5.1 UI
`static/index.html` now uses the team's layout (sidebar with Run / Calibrate tabs,
cards, same styling) wired to this backend. Run tab: min-area slider, detected
objects, color and shape pickers, Start / STOP / Home. Calibrate tab: tap the
4 board corners, enter their mm positions, save; manual joint sliders and gripper.
The team's jog-pair calibration and "pick target" are not used here.
