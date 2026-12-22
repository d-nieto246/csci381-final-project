"""Stage 5: animate desired and controller-tracked circle and square motions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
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
class AnimationRun:
    shape: str
    profile: str
    time: np.ndarray
    desired_position: np.ndarray
    actual_position: np.ndarray
    actual_q: np.ndarray


def generate_animation_runs(
    segment_duration: float = 1.0,
    controller_config: ControllerConfig = ControllerConfig(),
    geometry: ArmGeometry = ArmGeometry(),
) -> list[AnimationRun]:
    """Generate controller-tracked runs for both profiles and shapes."""
    controller_config.validate()
    if segment_duration <= 0:
        raise ValueError("segment_duration must be positive")

    shape_waypoints = {
        "circle": generate_circle_waypoints(points=12),
        "square": generate_square_waypoints(),
    }
    runs: list[AnimationRun] = []

    for shape_name, waypoints in shape_waypoints.items():
        for profile in ("linear", "quintic"):
            trajectory = generate_waypoint_trajectory(
                waypoints,
                segment_duration=segment_duration,
                dt=0.01,
                profile=profile,
                geometry=geometry,
            )
            (
                time,
                desired_position,
                actual_position,
                actual_q,
                _,
                _,
                _,
            ) = simulate_trial(
                trajectory,
                config=controller_config,
                geometry=geometry,
            )
            runs.append(
                AnimationRun(
                    shape=shape_name,
                    profile=profile,
                    time=time,
                    desired_position=desired_position,
                    actual_position=actual_position,
                    actual_q=actual_q,
                )
            )
    return runs


def _arm_positions(
    run: AnimationRun,
    frame: int,
    geometry: ArmGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    q1, q2 = run.actual_q[frame]
    joint_x = geometry.link1 * np.cos(q1)
    joint_y = geometry.link1 * np.sin(q1)
    tip_x, tip_y = run.actual_position[frame]
    x = np.array([0.0, joint_x, tip_x])
    y = np.array([0.0, joint_y, tip_y])
    return x, y


def animate_tracking(
    runs: list[AnimationRun],
    output_path: Path,
    snapshot_path: Path,
    geometry: ArmGeometry = ArmGeometry(),
    frame_count: int = 240,
    fps: int = 24,
) -> FuncAnimation:
    """Create and save a combined side-by-side circle/square animation."""
    if not runs:
        raise ValueError("runs must not be empty")
    if frame_count < 2:
        raise ValueError("frame_count must be at least 2")

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10),
        subplot_kw={"aspect": "equal"},
    )
    workspace_radius = geometry.link1 + geometry.link2
    run_by_key = {(run.shape, run.profile): run for run in runs}

    artists: list[tuple[object, object, object, object]] = []
    for row, shape_name in enumerate(("circle", "square")):
        for column, profile in enumerate(("linear", "quintic")):
            axis = axes[row, column]
            run = run_by_key[(shape_name, profile)]
            axis.set_xlim(-workspace_radius - 0.2, workspace_radius + 0.2)
            axis.set_ylim(-workspace_radius - 0.2, workspace_radius + 0.2)
            axis.grid(True, alpha=0.3)
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.set_title(f"{shape_name.title()} - {profile.title()} profile")

            axis.plot(
                run.desired_position[:, 0],
                run.desired_position[:, 1],
                "k--",
                linewidth=1.2,
                label="Desired tip",
            )
            (arm_line,) = axis.plot(
                [],
                [],
                "o-",
                linewidth=4,
                markersize=7,
                color="tab:blue",
                label="Actual arm",
            )
            (actual_trace,) = axis.plot(
                [],
                [],
                "-",
                linewidth=1.5,
                color="tab:red",
                alpha=0.8,
                label="Actual tip",
            )
            (frame_text,) = axis.plot([], [], " ", visible=False)
            axis.legend(loc="upper right", fontsize=8)
            artists.append((arm_line, actual_trace, frame_text, axis))

    frame_indices: dict[tuple[str, str], np.ndarray] = {}
    for shape_name in ("circle", "square"):
        for profile in ("linear", "quintic"):
            run = run_by_key[(shape_name, profile)]
            frame_indices[(shape_name, profile)] = np.linspace(
                0,
                len(run.time) - 1,
                frame_count,
                dtype=int,
            )

    figure.suptitle("Stage 5: Desired vs. Controller-Tracked Motion")
    figure.tight_layout()

    def draw_frame(frame: int) -> tuple[object, ...]:
        all_artists: list[object] = []
        for row, shape_name in enumerate(("circle", "square")):
            for column, profile in enumerate(("linear", "quintic")):
                run = run_by_key[(shape_name, profile)]
                arm_line, actual_trace, frame_text, axis = artists[
                    row * 2 + column
                ]
                run_frame = int(frame_indices[(shape_name, profile)][frame])
                arm_x, arm_y = _arm_positions(run, run_frame, geometry)
                arm_line.set_data(arm_x, arm_y)
                actual_trace.set_data(
                    run.actual_position[: run_frame + 1, 0],
                    run.actual_position[: run_frame + 1, 1],
                )
                error = np.hypot(
                    run.actual_position[run_frame, 0]
                    - run.desired_position[run_frame, 0],
                    run.actual_position[run_frame, 1]
                    - run.desired_position[run_frame, 1],
                )
                axis.set_title(
                    f"{shape_name.title()} - {profile.title()} | "
                    f"error={error:.3f}"
                )
                all_artists.extend((arm_line, actual_trace))

        return tuple(all_artists)

    animation = FuncAnimation(
        figure,
        draw_frame,
        frames=frame_count,
        interval=1000 / fps,
        blit=False,
        repeat=True,
    )

    final_frame = frame_count - 1
    draw_frame(final_frame)
    figure.savefig(snapshot_path, dpi=180)

    if output_path.suffix.lower() == ".gif":
        animation.save(output_path, writer="pillow", fps=fps)
    elif output_path.suffix.lower() == ".mp4":
        animation.save(output_path, writer="ffmpeg", fps=fps)
    else:
        raise ValueError("animation suffix must be .gif or .mp4")

    plt.close(figure)
    return animation


def main() -> None:
    geometry = ArmGeometry(link1=1.0, link2=0.7)
    config = ControllerConfig(
        kp=40.0,
        kd=8.0,
        inertia1=1.0,
        inertia2=1.0,
        max_velocity1=2.0,
        max_velocity2=2.0,
        dt=0.001,
    )
    runs = generate_animation_runs(
        segment_duration=1.0,
        controller_config=config,
        geometry=geometry,
    )
    animate_tracking(
        runs,
        output_path=Path("stage5_linear_vs_quintic.gif"),
        snapshot_path=Path("stage5_tracking_snapshot.png"),
        geometry=geometry,
        frame_count=240,
        fps=24,
    )
    print("Saved stage5_linear_vs_quintic.gif")
    print("Saved stage5_tracking_snapshot.png")


if __name__ == "__main__":
    main()
