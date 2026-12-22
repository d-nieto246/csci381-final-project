"""Build an OpenSim humanoid scene and export drawing motions."""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import time as wall_clock
import numpy as np

from stage1_kinematics import ArmGeometry
from stage2_trajectories import (
    Trajectory,
    generate_circle_waypoints,
    generate_square_waypoints,
    generate_waypoint_trajectory,
)
from stage3_control import ControllerConfig, simulate_trial

@dataclass(frozen=True)
class OpenSimExport:
    shape: str
    profile: str
    model_path: Path
    states_path: Path
    desired_markers_path: Path
    actual_markers_path: Path


@dataclass(frozen=True)
class Scene:
    shoulder_x: float = 0.21
    shoulder_y: float = 1.29
    board_z: float = -0.18
    board_depth: float = 0.02
    pen_length: float = 0.17
    pen_radius: float = 0.006
    trace_depth_offset: float = 0.001
    trace_line_thickness: float = 3.0


def load_waypoints_csv(path: Path) -> np.ndarray:
    """Load a closed 2D path from a CSV with x,y columns or no header."""
    rows: list[tuple[float, float]] = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        for line_number, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) < 2:
                raise ValueError(f"{path}:{line_number}: expected x,y columns")
            try:
                rows.append((float(row[0]), float(row[1])))
            except ValueError:
                if not rows and line_number == 1:
                    continue
                raise ValueError(
                    f"{path}:{line_number}: waypoint coordinates must be numbers"
                ) from None

    waypoints = np.asarray(rows, dtype=float)
    if waypoints.ndim != 2 or waypoints.shape[0] < 3:
        raise ValueError("A custom path must contain at least three waypoints")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("Waypoint coordinates must be finite")
    return waypoints


def prepare_scene_waypoints(waypoints: np.ndarray) -> np.ndarray:
    """Move the shape's vertical center to the shoulder plane without scaling it."""
    points = np.asarray(waypoints, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("waypoints must be an N-by-2 array with N >= 3")
    if not np.all(np.isfinite(points)):
        raise ValueError("Waypoint coordinates must be finite")
    return points - np.array([0.0, float(np.mean(points[:, 1]))])


def _opensim_module():
    try:
        import opensim
    except ImportError as error:
        raise RuntimeError(
            "OpenSim's Python package is required to build the model. "
            "Install OpenSim 4.5+ in the active Python environment."
        ) from error
    return opensim


def _make_body(opensim, name: str, mass: float):
    return opensim.Body(
        name,
        mass,
        opensim.Vec3(0),
        opensim.Inertia(0.1, 0.1, 0.1),
    )


def _add_brick(
    opensim,
    body,
    half_lengths: tuple[float, float, float],
    color: tuple[float, float, float],
) -> None:
    geometry = opensim.Brick(opensim.Vec3(*half_lengths))
    geometry.setColor(opensim.Vec3(*color))
    body.attachGeometry(geometry)


def _add_sphere(
    opensim,
    body,
    radius: float,
    color: tuple[float, float, float],
) -> None:
    geometry = opensim.Sphere(radius)
    geometry.setColor(opensim.Vec3(*color))
    body.attachGeometry(geometry)


def _add_cylinder(
    opensim,
    body,
    radius: float,
    half_height: float,
    color: tuple[float, float, float],
) -> None:
    geometry = opensim.Cylinder(radius, half_height)
    geometry.setColor(opensim.Vec3(*color))
    body.attachGeometry(geometry)


def _weld_body(
    opensim,
    model,
    parent,
    body,
    name: str,
    parent_location: tuple[float, float, float],
    parent_orientation: tuple[float, float, float] = (0, 0, 0),
    child_location: tuple[float, float, float] = (0, 0, 0),
) -> None:
    model.addBody(body)
    joint = opensim.WeldJoint(
        name,
        parent,
        opensim.Vec3(*parent_location),
        opensim.Vec3(*parent_orientation),
        body,
        opensim.Vec3(*child_location),
        opensim.Vec3(0),
    )
    model.addJoint(joint)


class _ProgressiveStroke:
    def __init__(
        self,
        visualizer,
        trace_points: np.ndarray,
        trace_times: np.ndarray,
        scene: Scene,
    ) -> None:
        points = np.asarray(trace_points, dtype=float)
        times = np.asarray(trace_times, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("trace_points must be an N-by-2 array with N >= 2")
        if (
            times.ndim != 1
            or len(points) != len(times)
            or not np.all(np.isfinite(points))
        ):
            raise ValueError(
                "trace points and times must be finite and have matching lengths"
            )
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
            raise ValueError("trace times must be finite and nondecreasing")

        opensim = _opensim_module()
        self._visible_representation = opensim.DecorativeLine.DrawDefault
        self._hidden_representation = opensim.DecorativeLine.Hide
        trace_z = (
            scene.board_z
            + scene.board_depth / 2
            + scene.trace_depth_offset
        )
        world_points = np.column_stack(
            (
                scene.shoulder_x + points[:, 0],
                scene.shoulder_y + points[:, 1],
                np.full(len(points), trace_z),
            )
        )
        self._visualizer = visualizer
        self._opensim = opensim
        self._world_points = world_points
        self._decoration_ids: list[int] = []
        self._segment_end_times = times[1:]
        self._visible_segment_count = 0
        self._scene = scene

    def update(self, frame_time: float) -> None:
        visible_count = int(
            np.searchsorted(
                self._segment_end_times,
                frame_time,
                side="right",
            )
        )
        if visible_count < self._visible_segment_count:
            for index in range(self._visible_segment_count):
                self._set_visible(index, False)
            self._visible_segment_count = 0

        for index in range(self._visible_segment_count, visible_count):
                if index < len(self._decoration_ids):
                    self._set_visible(index, True)
                else:
                    self._add_segment(index)
        self._visible_segment_count = visible_count

    def _add_segment(self, index: int) -> None:
        start = self._world_points[index]
        end = self._world_points[index + 1]
        line = self._opensim.DecorativeLine(
                self._opensim.Vec3(*map(float, start)),
                self._opensim.Vec3(*map(float, end)),
        )
        line.setColor(self._opensim.Vec3(0.08, 0.13, 0.20))
        line.setLineThickness(self._scene.trace_line_thickness)
        decoration_id = self._visualizer.addDecoration(
                0,
                self._opensim.Transform(),
                line,
        )
        self._decoration_ids.append(int(decoration_id))

    def _set_visible(self, index: int, visible: bool) -> None:
        self._visualizer.updDecoration(
            self._decoration_ids[index]
        ).setRepresentation(
                self._visible_representation
                if visible
                else self._hidden_representation
        )


def _create_humanoid_model(
    waypoints: np.ndarray,
    geometry: ArmGeometry = ArmGeometry(),
    scene: Scene = Scene(),
    use_visualizer: bool = False,
):
    """Create a self-contained stylized humanoid, board, and drawing pen."""
    opensim = _opensim_module()
    points = np.asarray(waypoints, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("waypoints must be an N-by-2 array with N >= 3")
    if not np.all(np.isfinite(points)):
        raise ValueError("waypoints must be finite")

    model = opensim.Model()
    model.setName("StylizedHumanoidDrawing")
    model.setUseVisualizer(use_visualizer)
    ground = model.getGround()

    torso = _make_body(opensim, "torso", 10.0)
    _add_brick(opensim, torso, (0.25, 0.47, 0.13), (0.18, 0.32, 0.55))
    _weld_body(
        opensim,
        model,
        ground,
        torso,
        "torso_weld",
        (0.0, 1.02, 0.0),
    )

    neck = _make_body(opensim, "neck", 0.5)
    _add_brick(opensim, neck, (0.07, 0.10, 0.07), (0.75, 0.57, 0.43))
    _weld_body(
        opensim,
        model,
        torso,
        neck,
        "neck_weld",
        (0.0, 0.54, 0.0),
    )

    head = _make_body(opensim, "head", 3.0)
    _add_sphere(opensim, head, 0.15, (0.84, 0.68, 0.55))
    _weld_body(
        opensim,
        model,
        torso,
        head,
        "head_weld",
        (0.0, 0.75, 0.0),
    )

    for side, x in (("left", -0.14), ("right", 0.14)):
        leg = _make_body(opensim, f"{side}_leg", 4.0)
        _add_brick(opensim, leg, (0.10, 0.34, 0.11), (0.16, 0.24, 0.42))
        _weld_body(
            opensim,
            model,
            torso,
            leg,
            f"{side}_leg_weld",
            (x, -0.66, 0.0),
        )
        foot = _make_body(opensim, f"{side}_foot", 1.0)
        _add_brick(opensim, foot, (0.16, 0.07, 0.12), (0.12, 0.14, 0.19))
        _weld_body(
            opensim,
            model,
            torso,
            foot,
            f"{side}_foot_weld",
            (x + 0.04, -0.96, 0.06),
        )

    left_upper = _make_body(opensim, "left_upper_arm", 1.5)
    _add_brick(opensim, left_upper, (0.25, 0.045, 0.045), (0.82, 0.62, 0.49))
    _weld_body(
        opensim,
        model,
        torso,
        left_upper,
        "left_upper_arm_weld",
        (-0.23, 0.27, 0.0),
        (0.0, 0.0, 0.55),
    )
    left_forearm = _make_body(opensim, "left_forearm", 1.0)
    _add_brick(opensim, left_forearm, (0.20, 0.035, 0.035), (0.84, 0.66, 0.53))
    _weld_body(
        opensim,
        model,
        torso,
        left_forearm,
        "left_forearm_weld",
        (-0.57, 0.10, 0.0),
        (0.0, 0.0, 0.2),
    )

    shoulder = _make_body(opensim, "right_shoulder", 0.2)
    _add_sphere(opensim, shoulder, 0.085, (0.85, 0.65, 0.52))
    _weld_body(
        opensim,
        model,
        torso,
        shoulder,
        "right_shoulder_weld",
        (0.21, 0.27, 0.0),
    )

    upper_arm = _make_body(opensim, "right_upper_arm", 2.0)
    _add_brick(
        opensim,
        upper_arm,
        (geometry.link1 / 2, 0.055, 0.055),
        (0.87, 0.66, 0.52),
    )
    model.addBody(upper_arm)
    shoulder_joint = opensim.PinJoint(
        "shoulder_flexion_joint",
        shoulder,
        opensim.Vec3(0),
        opensim.Vec3(0),
        upper_arm,
        opensim.Vec3(-geometry.link1 / 2, 0, 0),
        opensim.Vec3(0),
    )
    model.addJoint(shoulder_joint)
    shoulder_coordinate = shoulder_joint.updCoordinate()
    shoulder_coordinate.setName("shoulder_flexion")
    shoulder_coordinate.setRangeMin(-np.pi)
    shoulder_coordinate.setRangeMax(np.pi)
    shoulder_coordinate.setDefaultValue(0.0)

    forearm = _make_body(opensim, "right_forearm", 1.4)
    _add_brick(
        opensim,
        forearm,
        (geometry.link2 / 2, 0.045, 0.045),
        (0.91, 0.71, 0.57),
    )
    model.addBody(forearm)
    elbow_joint = opensim.PinJoint(
        "elbow_flexion_joint",
        upper_arm,
        opensim.Vec3(geometry.link1 / 2, 0, 0),
        opensim.Vec3(0),
        forearm,
        opensim.Vec3(-geometry.link2 / 2, 0, 0),
        opensim.Vec3(0),
    )
    model.addJoint(elbow_joint)
    elbow_coordinate = elbow_joint.updCoordinate()
    elbow_coordinate.setName("elbow_flexion")
    elbow_coordinate.setRangeMin(0.0)
    elbow_coordinate.setRangeMax(2.8)
    elbow_coordinate.setDefaultValue(1.0)

    hand = _make_body(opensim, "right_hand", 0.3)
    _add_brick(opensim, hand, (0.085, 0.045, 0.04), (0.86, 0.64, 0.5))
    _weld_body(
        opensim,
        model,
        forearm,
        hand,
        "hand_weld",
        (geometry.link2 / 2, 0.0, 0.0),
    )

    pen = _make_body(opensim, "pen", 0.05)
    _add_cylinder(
        opensim,
        pen,
        scene.pen_radius,
        scene.pen_length / 2,
        (0.16, 0.20, 0.24),
    )
    _weld_body(
        opensim,
        model,
        forearm,
        pen,
        "pen_weld",
        (geometry.link2 / 2, 0.0, 0.0),
        (np.pi / 2, 0.0, 0.0),
        child_location=(0.0, scene.pen_length / 2, 0.0),
    )

    board = _make_body(opensim, "drawing_board", 2.0)
    x_center = float(np.mean(points[:, 0]))
    x_half = max(float(np.ptp(points[:, 0])) / 2 + 0.12, 0.3)
    y_half = max(float(np.ptp(points[:, 1])) / 2 + 0.12, 0.3)
    _add_brick(opensim, board, (x_half, y_half, scene.board_depth / 2), (0.91, 0.90, 0.82))
    _weld_body(
        opensim,
        model,
        ground,
        board,
        "drawing_board_weld",
        (
            scene.shoulder_x + x_center,
            scene.shoulder_y,
            scene.board_z,
        ),
    )

    model.addMarker(
        opensim.Marker(
            "pen_tip",
            pen,
            opensim.Vec3(0.0, -scene.pen_length / 2, 0.0),
        )
    )
    model.finalizeConnections()
    return model


def build_humanoid_model(
    output_path: Path,
    waypoints: np.ndarray,
    geometry: ArmGeometry = ArmGeometry(),
    scene: Scene = Scene(),
) -> Path:
    model = _create_humanoid_model(waypoints, geometry, scene)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.printToXML(str(output_path))
    return output_path


def apply_motion_frame(
    model,
    state,
    joint_angles: np.ndarray,
    frame_time: float,
) -> None:
    """Set one controller-tracked pose in OpenSim."""
    coordinates = model.updCoordinateSet()
    coordinates.get("shoulder_flexion").setValue(
        state,
        float(joint_angles[0]),
        False,
    )
    coordinates.get("elbow_flexion").setValue(
        state,
        float(joint_angles[1]),
        False,
    )

    state.setTime(float(frame_time))
    model.realizePosition(state)


def write_states_sto(
    trajectory: Trajectory,
    output_path: Path,
    controller_config: ControllerConfig = ControllerConfig(),
    geometry: ArmGeometry = ArmGeometry(),
    simulation: tuple | None = None,
    frame_interval: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Write tracked shoulder/elbow coordinates as OpenSim states."""
    if simulation is None:
        simulation = simulate_trial(
            trajectory,
            config=controller_config,
            geometry=geometry,
        )
    time, _, _, actual_q, _, _, _ = simulation
    if frame_interval <= 0:
        raise ValueError("frame_interval must be positive")
    shoulder_flexion = actual_q[:, 0]
    elbow_flexion = actual_q[:, 1]

    if np.any(np.abs(shoulder_flexion) > np.pi):
        raise ValueError("Shoulder motion exceeds the model's [-pi, pi] range")
    if np.any((elbow_flexion < 0.0) | (elbow_flexion > 2.8)):
        raise ValueError("Elbow motion exceeds the model's [0, 2.8] range")

    sample_stride = max(1, int(round(frame_interval / controller_config.dt)))
    sample_indices = np.arange(0, len(time), sample_stride)
    if sample_indices[-1] != len(time) - 1:
        sample_indices = np.append(sample_indices, len(time) - 1)

    with output_path.open("w", newline="", encoding="utf-8") as output:
        output.write("humanoid_drawing_motion\n")
        output.write("version=1\n")
        output.write(f"nRows={len(sample_indices)}\n")
        output.write("nColumns=3\n")
        output.write("inDegrees=no\n")
        output.write("endheader\n")
        coordinate_names = ["shoulder_flexion", "elbow_flexion"]
        output.write("time " + " ".join(coordinate_names) + "\n")
        for index in sample_indices:
            sample_time = time[index]
            row_values = [
                f"{shoulder_flexion[index]:.9f}",
                f"{elbow_flexion[index]:.9f}",
            ]
            output.write(
                f"{sample_time:.6f} " + " ".join(row_values) + "\n"
            )
    return shoulder_flexion, elbow_flexion


def write_marker_trc(
    time: np.ndarray,
    points: np.ndarray,
    output_path: Path,
    scene: Scene = Scene(),
) -> None:
    """Write world-space drawing-tip positions in OpenSim TRC format."""
    if len(time) != len(points):
        raise ValueError("time and points must have matching lengths")
    world_points = np.column_stack(
        (
            scene.shoulder_x + points[:, 0],
            scene.shoulder_y + points[:, 1],
            np.full(len(time), scene.board_z + scene.board_depth / 2),
        )
    )
    rate = 1.0 / float(np.median(np.diff(time)))

    with output_path.open("w", newline="", encoding="utf-8") as output:
        output.write(f"PathFileType\t4\t(X/Y/Z)\t{output_path.name}\n")
        output.write(
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
            "OrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        )
        output.write(
            f"{rate:.6f}\t{rate:.6f}\t{len(time)}\t1\tm\t"
            f"{rate:.6f}\t1\t{len(time)}\n"
        )
        output.write("Frame#\tTime\tpen_tip\t\t\n")
        output.write("\t\tX1\tY1\tZ1\n")
        for frame, (sample_time, point) in enumerate(zip(time, world_points), start=1):
            output.write(
                f"{frame}\t{sample_time:.6f}\t"
                f"{point[0]:.6f}\t{point[1]:.6f}\t{point[2]:.6f}\n"
            )


def create_opensim_exports(
    output_dir: Path = Path("stage6_opensim"),
    segment_duration: float = 1.0,
    custom_waypoints: np.ndarray | None = None,
    geometry: ArmGeometry = ArmGeometry(),
    controller_config: ControllerConfig = ControllerConfig(),
) -> list[OpenSimExport]:
    """Create a custom OpenSim model and motion exports per shape/profile."""
    if segment_duration <= 0:
        raise ValueError("segment_duration must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)

    if custom_waypoints is None:
        shapes = {
            "circle": generate_circle_waypoints(points=12),
            "square": generate_square_waypoints(),
        }
    else:
        shapes = {"custom": np.asarray(custom_waypoints, dtype=float)}

    exports: list[OpenSimExport] = []
    for shape_name, original_waypoints in shapes.items():
        waypoints = prepare_scene_waypoints(original_waypoints)
        for profile in ("linear", "quintic"):
            trajectory = generate_waypoint_trajectory(
                waypoints,
                segment_duration=segment_duration,
                dt=0.01,
                profile=profile,
                geometry=geometry,
            )
            simulation = simulate_trial(
                trajectory,
                config=controller_config,
                geometry=geometry,
            )
            time, desired_position, actual_position, _, _, _, _ = simulation

            prefix = f"{shape_name}_{profile}"
            model_path = output_dir / f"{prefix}_humanoid.osim"
            states_path = output_dir / f"{prefix}_states.sto"
            desired_markers_path = output_dir / f"{prefix}_desired.trc"
            actual_markers_path = output_dir / f"{prefix}_actual.trc"

            build_humanoid_model(
                model_path,
                waypoints,
                geometry=geometry,
            )
            write_states_sto(
                trajectory,
                states_path,
                controller_config,
                geometry,
                simulation,
            )
            write_marker_trc(
                time,
                desired_position,
                desired_markers_path,
            )
            write_marker_trc(
                time,
                actual_position,
                actual_markers_path,
            )
            exports.append(
                OpenSimExport(
                    shape_name,
                    profile,
                    model_path,
                    states_path,
                    desired_markers_path,
                    actual_markers_path,
                )
            )
    return exports


def play_live_visualizer(
    waypoints: np.ndarray,
    segment_duration: float = 1.0,
    profile: str = "quintic",
    loop: bool = True,
    geometry: ArmGeometry = ArmGeometry(),
    controller_config: ControllerConfig = ControllerConfig(),
    scene: Scene = Scene(),
    frame_interval: float = 0.02,
) -> None:
    """Open OpenSim's visualizer and play the controller-tracked motion."""
    controller_config.validate()
    if segment_duration <= 0:
        raise ValueError("segment_duration must be positive")
    if frame_interval <= 0:
        raise ValueError("frame_interval must be positive")

    scene_waypoints = prepare_scene_waypoints(waypoints)
    trajectory = generate_waypoint_trajectory(
        scene_waypoints,
        segment_duration=segment_duration,
        dt=0.01,
        profile=profile,
        geometry=geometry,
    )
    simulation = simulate_trial(
        trajectory,
        config=controller_config,
        geometry=geometry,
    )
    time_values, _, actual_position, actual_q, _, _, _ = simulation
    model = _create_humanoid_model(
        scene_waypoints,
        geometry,
        scene,
        use_visualizer=True,
    )
    state = model.initSystem()
    visualizer = model.getVisualizer()
    simbody_visualizer = visualizer.updSimbodyVisualizer()
    opensim = _opensim_module()

    camera_center_x = scene.shoulder_x + float(np.mean(scene_waypoints[:, 0])) / 2
    camera_center_y = scene.shoulder_y - 0.1
    simbody_visualizer.setCameraFieldOfView(np.deg2rad(40.0))
    simbody_visualizer.setCameraTransform(
        opensim.Transform(
            opensim.Rotation(),
            opensim.Vec3(
                camera_center_x,
                camera_center_y,
                scene.board_z + 4.5,
            ),
        )
    )

    frame_stride = max(
        1,
        int(round(frame_interval / controller_config.dt)),
    )
    frame_indices = np.arange(0, len(time_values), frame_stride)
    if frame_indices[-1] != len(time_values) - 1:
        frame_indices = np.append(frame_indices, len(time_values) - 1)
    stroke = _ProgressiveStroke(
        simbody_visualizer,
        actual_position[frame_indices],
        time_values[frame_indices],
        scene,
    )

    print(
        f"OpenSim is playing the {profile} drawing clip "
        f"({len(frame_indices)} frames)."
    )
    print("The clip will loop; press Ctrl+C in this terminal to stop.")

    try:
        while True:
            for frame_index in frame_indices:
                frame_start = wall_clock.monotonic()
                frame_time = float(time_values[frame_index])
                apply_motion_frame(
                    model,
                    state,
                    actual_q[frame_index],
                    frame_time,
                )
                stroke.update(frame_time)
                visualizer.show(state)
                remaining = frame_interval - (
                    wall_clock.monotonic() - frame_start
                )
                if remaining > 0:
                    wall_clock.sleep(remaining)
            if not loop:
                break
    except KeyboardInterrupt:
        print("\nOpenSim drawing playback stopped.")


def _resolve_playback_profile(
    shape: str,
    has_custom_waypoints: bool,
    requested_profile: str | None,
) -> str:
    if requested_profile is not None:
        return requested_profile
    if shape == "square" and not has_custom_waypoints:
        return "linear"
    return "quintic"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play a looped humanoid drawing clip in OpenSim."
    )
    parser.add_argument(
        "--shape",
        choices=("circle", "square"),
        default="circle",
        help="Built-in path to draw (default: circle).",
    )
    parser.add_argument(
        "--profile",
        choices=("linear", "quintic"),
        default=None,
        help=(
            "Trajectory timing profile (default: linear for the built-in "
            "square, quintic otherwise)."
        ),
    )
    parser.add_argument("--segment-duration", type=float, default=1.0)
    parser.add_argument(
        "--waypoints",
        type=Path,
        help="Optional CSV path with x,y coordinates in meters, relative to shoulder.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Play once instead of looping until Ctrl+C.",
    )
    parser.add_argument(
        "--export-files",
        action="store_true",
        help="Also write OpenSim model, states, and TRC files to stage6_opensim/.",
    )
    args = parser.parse_args()
    profile = _resolve_playback_profile(
        args.shape,
        has_custom_waypoints=args.waypoints is not None,
        requested_profile=args.profile,
    )

    if args.waypoints is not None:
        waypoints = load_waypoints_csv(args.waypoints)
    elif args.shape == "circle":
        waypoints = generate_circle_waypoints(points=12)
    else:
        waypoints = generate_square_waypoints()

    if args.export_files:
        exports = create_opensim_exports(
            custom_waypoints=waypoints if args.waypoints is not None else None,
            segment_duration=args.segment_duration,
        )
        print(f"Wrote {len(exports)} OpenSim export sets to stage6_opensim/.")

    play_live_visualizer(
        waypoints,
        segment_duration=args.segment_duration,
        profile=profile,
        loop=not args.once,
    )


if __name__ == "__main__":
    main()
