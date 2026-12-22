"""Stage 2: Cartesian trajectories for the two-link arm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from stage1_kinematics import ArmGeometry, inverse_kinematics


Profile = Literal["linear", "quintic"]


@dataclass(frozen=True)
class Trajectory:
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    velocity_x: np.ndarray
    velocity_y: np.ndarray
    acceleration_x: np.ndarray
    acceleration_y: np.ndarray
    q1: np.ndarray
    q2: np.ndarray

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.velocity_x, self.velocity_y)

    @property
    def acceleration(self) -> np.ndarray:
        return np.hypot(self.acceleration_x, self.acceleration_y)


def interpolate_segment(
    start: np.ndarray,
    end: np.ndarray,
    segment_duration: float,
    dt: float,
    profile: Profile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one segment, including 0 through segment_duration."""
    if segment_duration <= 0:
        raise ValueError("segment_duration must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if profile not in {"linear", "quintic"}:
        raise ValueError("profile must be 'linear' or 'quintic'")

    sample_count = max(2, int(np.ceil(segment_duration / dt)) + 1)
    time = np.linspace(0.0, segment_duration, sample_count)
    tau = time / segment_duration
    displacement = end - start

    if profile == "linear":
        scalar = tau
        scalar_velocity = np.ones_like(tau)
        scalar_acceleration = np.zeros_like(tau)
        scalar_velocity /= segment_duration
        scalar_acceleration /= segment_duration ** 2
    else:
        scalar = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        scalar_velocity = (
            30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
        ) / segment_duration
        scalar_acceleration = (
            60 * tau - 180 * tau ** 2 + 120 * tau ** 3
        ) / segment_duration ** 2

    position = start + scalar[:, None] * displacement
    velocity = scalar_velocity[:, None] * displacement
    acceleration = scalar_acceleration[:, None] * displacement
    return time, position[:, 0], position[:, 1], velocity, acceleration


def generate_waypoint_trajectory(
    waypoints: np.ndarray,
    segment_duration: float,
    dt: float,
    profile: Profile,
    geometry: ArmGeometry = ArmGeometry(),
    elbow: Literal["up", "down"] = "up",
) -> Trajectory:
    """Generate a closed trajectory through Cartesian waypoints."""
    waypoints = np.asarray(waypoints, dtype=float)
    if waypoints.ndim != 2 or waypoints.shape[1] != 2 or len(waypoints) < 2:
        raise ValueError("waypoints must be a two-column array with at least two rows")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("waypoints must contain finite values")

    closed_waypoints = np.vstack((waypoints, waypoints[0]))
    time_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    velocity_parts: list[np.ndarray] = []
    acceleration_parts: list[np.ndarray] = []

    elapsed = 0.0
    for segment_index, (start, end) in enumerate(
        zip(closed_waypoints[:-1], closed_waypoints[1:])
    ):
        local_time, x, y, velocity, acceleration = interpolate_segment(
            start,
            end,
            segment_duration,
            dt,
            profile,
        )
        if segment_index > 0:
            keep = local_time > 0
            local_time = local_time[keep]
            x = x[keep]
            y = y[keep]
            velocity = velocity[keep]
            acceleration = acceleration[keep]
        time_parts.append(elapsed + local_time)
        x_parts.append(x)
        y_parts.append(y)
        velocity_parts.append(velocity)
        acceleration_parts.append(acceleration)
        elapsed += segment_duration

    time = np.concatenate(time_parts)
    x = np.concatenate(x_parts)
    y = np.concatenate(y_parts)
    velocity = np.vstack(velocity_parts)
    acceleration = np.vstack(acceleration_parts)

    q1 = np.empty(len(time), dtype=float)
    q2 = np.empty(len(time), dtype=float)
    for index, (x_value, y_value) in enumerate(zip(x, y)):
        q1[index], q2[index] = inverse_kinematics(
            float(x_value),
            float(y_value),
            geometry,
            elbow=elbow,
        )

    return Trajectory(
        time=time,
        x=x,
        y=y,
        velocity_x=velocity[:, 0],
        velocity_y=velocity[:, 1],
        acceleration_x=acceleration[:, 0],
        acceleration_y=acceleration[:, 1],
        q1=q1,
        q2=q2,
    )


def generate_circle_waypoints(
    center: tuple[float, float] = (0.9, 0.9),
    radius: float = 0.35,
    points: int = 12,
) -> np.ndarray:
    if points < 3:
        raise ValueError("points must be at least 3")
    angles = np.linspace(0.0, 2 * np.pi, points, endpoint=False)
    center_x, center_y = center
    return np.column_stack(
        (
            center_x + radius * np.cos(angles),
            center_y + radius * np.sin(angles),
        )
    )


def generate_square_waypoints(
    center: tuple[float, float] = (0.9, 0.9),
    width: float = 0.55,
    height: float = 0.55,
) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    center_x, center_y = center
    half_width = width / 2
    half_height = height / 2
    return np.array(
        [
            [center_x - half_width, center_y - half_height],
            [center_x + half_width, center_y - half_height],
            [center_x + half_width, center_y + half_height],
            [center_x - half_width, center_y + half_height],
        ],
        dtype=float,
    )


def plot_stage2(
    circle_linear: Trajectory,
    circle_quintic: Trajectory,
    square_linear: Trajectory,
    square_quintic: Trajectory,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].plot(circle_linear.x, circle_linear.y, "-", label="Linear")
    axes[0, 0].plot(circle_quintic.x, circle_quintic.y, "--", label="Quintic")
    axes[0, 0].set_title("Circle paths")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(circle_linear.time, circle_linear.speed, label="Linear")
    axes[0, 1].plot(circle_quintic.time, circle_quintic.speed, label="Quintic")
    axes[0, 1].set_title("Circle Cartesian speed")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[0, 2].plot(circle_linear.time, circle_linear.acceleration, label="Linear")
    axes[0, 2].plot(circle_quintic.time, circle_quintic.acceleration, label="Quintic")
    axes[0, 2].set_title("Circle Cartesian acceleration")
    axes[0, 2].set_xlabel("Time")
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].plot(square_linear.x, square_linear.y, "-", label="Linear")
    axes[1, 0].plot(square_quintic.x, square_quintic.y, "--", label="Quintic")
    axes[1, 0].set_title("Square paths")
    axes[1, 0].set_aspect("equal")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(square_linear.time, square_linear.speed, label="Linear")
    axes[1, 1].plot(square_quintic.time, square_quintic.speed, label="Quintic")
    axes[1, 1].set_title("Square Cartesian speed")
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    axes[1, 2].plot(square_linear.time, square_linear.acceleration, label="Linear")
    axes[1, 2].plot(square_quintic.time, square_quintic.acceleration, label="Quintic")
    axes[1, 2].set_title("Square Cartesian acceleration")
    axes[1, 2].set_xlabel("Time")
    axes[1, 2].grid(True, alpha=0.3)

    for row in axes:
        for axis in row:
            axis.set_ylabel("Y / speed / acceleration")

    figure.suptitle("Stage 2: Linear vs. Quintic Cartesian Trajectories")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.show()


def main() -> None:
    geometry = ArmGeometry(link1=1.0, link2=0.7)
    segment_duration = 1.0
    dt = 0.01

    circle_waypoints = generate_circle_waypoints(points=12)
    square_waypoints = generate_square_waypoints()

    trajectories = {
        profile: {
            "circle": generate_waypoint_trajectory(
                circle_waypoints,
                segment_duration,
                dt,
                profile,
                geometry,
            ),
            "square": generate_waypoint_trajectory(
                square_waypoints,
                segment_duration,
                dt,
                profile,
                geometry,
            ),
        }
        for profile in ("linear", "quintic")
    }

    plot_stage2(
        trajectories["linear"]["circle"],
        trajectories["quintic"]["circle"],
        trajectories["linear"]["square"],
        trajectories["quintic"]["square"],
        Path("stage2_trajectories.png"),
    )


if __name__ == "__main__":
    main()
