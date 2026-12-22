"""Stage 1: planar two-link kinematics and a 12-point circle demo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


@dataclass(frozen=True)
class ArmGeometry:
    link1: float = 1.0
    link2: float = 0.7

    def validate(self) -> None:
        if self.link1 <= 0 or self.link2 <= 0:
            raise ValueError("Both link lengths must be positive")


def forward_kinematics(
    q1: float | np.ndarray,
    q2: float | np.ndarray,
    geometry: ArmGeometry,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Calculate planar tip coordinates from two joint angles in radians."""
    geometry.validate()
    x = geometry.link1 * np.cos(q1) + geometry.link2 * np.cos(q1 + q2)
    y = geometry.link1 * np.sin(q1) + geometry.link2 * np.sin(q1 + q2)
    return x, y


def inverse_kinematics(
    x: float,
    y: float,
    geometry: ArmGeometry,
    elbow: str = "up",
) -> tuple[float, float]:
    """Solve the two-link inverse kinematics problem.

    Args:
        x: Desired horizontal tip coordinate.
        y: Desired vertical tip coordinate.
        geometry: The link lengths.
        elbow: "up" for a positive q2 solution or "down" for a negative q2 solution.

    Returns:
        The (q1, q2) joint angles in radians.

    Raises:
        ValueError: If elbow is invalid or the target is outside the workspace.
    """
    geometry.validate()
    if elbow not in {"up", "down"}:
        raise ValueError("elbow must be 'up' or 'down'")

    radius_squared = x * x + y * y
    minimum = abs(geometry.link1 - geometry.link2)
    maximum = geometry.link1 + geometry.link2
    reach = float(np.sqrt(radius_squared))

    tolerance = 1e-12
    if reach < minimum - tolerance or reach > maximum + tolerance:
        raise ValueError(
            f"Target ({x:.3f}, {y:.3f}) is outside the reachable workspace "
            f"[{minimum:.3f}, {maximum:.3f}]"
        )

    cosine_q2 = (
        radius_squared
        - geometry.link1 ** 2
        - geometry.link2 ** 2
    ) / (2 * geometry.link1 * geometry.link2)
    cosine_q2 = float(np.clip(cosine_q2, -1.0, 1.0))
    q2_magnitude = float(np.arccos(cosine_q2))
    q2 = q2_magnitude if elbow == "up" else -q2_magnitude

    q1 = float(
        np.arctan2(y, x)
        - np.arctan2(
            geometry.link2 * np.sin(q2),
            geometry.link1 + geometry.link2 * np.cos(q2),
        )
    )
    return q1, q2


def generate_circle(
    center_x: float,
    center_y: float,
    radius: float,
    points: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a closed, equally spaced Cartesian circle."""
    if points < 3:
        raise ValueError("points must be at least 3")
    angles = np.linspace(0.0, 2 * np.pi, points, endpoint=False)
    x = center_x + radius * np.cos(angles)
    y = center_y + radius * np.sin(angles)
    return x, y


def run_demo(
    geometry: ArmGeometry = ArmGeometry(),
    points: int = 12,
    output_path: Path = Path("stage1_circle_demo.png"),
    save_animation_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve and animate a circle. Returns tip errors and joint angles."""
    target_x, target_y = generate_circle(
        center_x=0.9,
        center_y=0.9,
        radius=0.35,
        points=points,
    )

    joint_angles = np.empty((points, 2), dtype=float)
    reached_x = np.empty(points, dtype=float)
    reached_y = np.empty(points, dtype=float)

    for index, (x, y) in enumerate(zip(target_x, target_y)):
        q1, q2 = inverse_kinematics(float(x), float(y), geometry, elbow="up")
        reached_x[index], reached_y[index] = forward_kinematics(
            q1,
            q2,
            geometry,
        )
        joint_angles[index] = (q1, q2)

    errors = np.hypot(reached_x - target_x, reached_y - target_y)
    print(f"Link lengths: l1={geometry.link1:.3f}, l2={geometry.link2:.3f}")
    print(f"Sampled points: {points}")
    print(f"Maximum tip error: {errors.max():.3e}")
    print(f"Mean tip error: {errors.mean():.3e}")

    workspace_radius = geometry.link1 + geometry.link2
    figure, axes = plt.subplots(figsize=(9, 7))
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlim(-workspace_radius - 0.2, workspace_radius + 0.2)
    axes.set_ylim(-workspace_radius - 0.2, workspace_radius + 0.2)
    axes.grid(True, alpha=0.3)
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_title("Stage 1: Two-Link Arm Following a Circle")

    axes.plot(
        np.append(target_x, target_x[:1]),
        np.append(target_y, target_y[:1]),
        "k--",
        linewidth=1.5,
        label="Desired circle",
    )
    axes.scatter(target_x, target_y, s=20, color="tab:orange", label="Waypoints")
    axes.scatter(reached_x, reached_y, s=15, color="tab:blue", label="IK tip positions")

    (link_line,) = axes.plot([], [], "o-", linewidth=4, markersize=8, color="tab:blue")
    (tip_trace,) = axes.plot([], [], ".", markersize=3, color="tab:green", alpha=0.6)
    axes.legend(loc="upper right")

    def draw_frame(frame: int) -> tuple[object, object]:
        q1, q2 = joint_angles[frame]
        joint_x = geometry.link1 * np.cos(q1)
        joint_y = geometry.link1 * np.sin(q1)
        tip_x = reached_x[frame]
        tip_y = reached_y[frame]
        link_line.set_data([0, joint_x, tip_x], [0, joint_y, tip_y])
        tip_trace.set_data(reached_x[: frame + 1], reached_y[: frame + 1])
        return link_line, tip_trace

    animation = FuncAnimation(
        figure,
        draw_frame,
        frames=points,
        interval=300,
        blit=True,
        repeat=True,
    )

    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    if save_animation_path is not None:
        suffix = save_animation_path.suffix.lower()
        if suffix == ".gif":
            animation.save(save_animation_path, writer="pillow", fps=4)
        elif suffix == ".mp4":
            animation.save(save_animation_path, writer="ffmpeg", fps=4)
        else:
            raise ValueError("save-animation suffix must be .gif or .mp4")

    plt.show()
    return errors, joint_angles, np.column_stack((reached_x, reached_y))


def main() -> None:
    run_demo(output_path=Path("stage1_circle_demo.png"))


if __name__ == "__main__":
    main()
