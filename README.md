Danilo Nieto - Two-Link Arm Simulation

This project simulates a planar two-link arm, compares linear and quintic
trajectory timing for circle and square tracking, and visualizes a humanoid
drawing a circle, square, and custom five-point star in OpenSim. The star is a
visual demonstration; the quantitative timing experiment covers only the
circle and square.

## Stage 1

`stage1_kinematics.py` implements forward and inverse kinematics for a planar
two-link arm. It generates a 12-point circle and solves each waypoint with an
"up" elbow configuration. The script displays an animated arm and saves
`stage1_circle_demo.png` in the project directory.

Run:

```bash
python3 stage1_kinematics.py
```

Run the focused kinematics tests:

```bash
python3 -m unittest discover -s tests -v
```

## Dependencies

- Python 3
- NumPy
- Matplotlib
- OpenSim 4.5 or later (Python bindings and `opensim-cmd` for Stage 6)

## Stage 2

`stage2_trajectories.py` compares linear and fifth-degree Cartesian
trajectories for sampled circle and square paths. Each profile uses equal
segment durations, and square and circle waypoints are closed back to the
initial position.

Run:

```bash
python3 stage2_trajectories.py
```

## Stage 3

`stage3_control.py` applies a joint-space PD controller to Stage 2
trajectories, limits joint velocities, and runs the repeated experiment matrix.
It generates `stage3_results.csv` and `stage3_tracking.png`.

Run:

```bash
python3 stage3_control.py
```

Phase D experiment outputs:

- `stage3_results.csv`: metrics for every repeated trial
- `stage4_phase_d_summary.csv`: mean and standard-deviation summaries
- `stage3_tracking.png`: error, acceleration, jerk, final error, and success plots

## Stage 5

`stage5_animation.py` creates a side-by-side animation of desired and actual
circle and square tracking under linear and quintic trajectories.

Run:

```bash
python3 stage5_animation.py
```

Outputs:

- `stage5_linear_vs_quintic.gif`
- `stage5_tracking_snapshot.png`

## Stage 6

`stage6_opensim.py` builds a stylized humanoid directly in OpenSim. It has a
torso, head, legs, a two-joint drawing arm, hand-mounted pen, and drawing board.
The OpenSim arm link lengths and joint coordinates match the Python planar
model. During live playback, thin stroke segments are added directly to the
board only as the controller-tracked pen reaches them, leaving the page blank
at the start of each loop. The pen is aligned with the board surface, and the
camera faces the drawing plane for a clearer view.

Run the project directly to open the OpenSim visualizer and loop the circle
with quintic timing. Press `Ctrl+C` in the terminal to stop playback:

```bash
python3 stage6_opensim.py
```

The built-in square defaults to linear timing for closer tracking; the circle
and custom waypoint paths retain quintic timing. Choose the square or override
its timing profile:

```bash
python3 stage6_opensim.py --shape square
python3 stage6_opensim.py --shape square --profile quintic
python3 stage6_opensim.py --shape circle --profile linear
```

Play once instead of looping:

```bash
python3 stage6_opensim.py --shape square --once
```

The script uses `Model.setUseVisualizer(True)` and updates the OpenSim model
from the controller-tracked joint positions at 50 frames per second. It loops
by default. Use `--export-files` to also save standalone OpenSim model, joint
states, and marker TRC files under `stage6_opensim/`. The progressive stroke
is drawn by the live visualizer and is not embedded in those exported files.

### Draw a custom closed shape

Provide a CSV with `x,y` columns in meters, in the same arm-base coordinate
frame used by the Python kinematics:

```bash
python3 stage6_opensim.py --waypoints example_star.csv
```

The visualizer vertically centers the shape at shoulder height without scaling
it. Inverse kinematics rejects points outside the two-link workspace. The
included [example_star.csv](./example_star.csv) can be used as a sample path.
The progressive stroke is a visualization effect, not a contact-force or
fluid/ink simulation.