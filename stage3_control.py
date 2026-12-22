"""Stage 3: joint controller, simulated trials, and experiment metrics."""

from __future__ import annotations
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from stage1_kinematics import ArmGeometry, forward_kinematics
from stage2_trajectories import (
    Trajectory,
    generate_circle_waypoints,
    generate_square_waypoints,
    generate_waypoint_trajectory,
)


@dataclass(frozen=True)
class ControllerConfig:
    kp: float = 40.0
    kd: float = 8.0
    inertia1: float = 1.0
    inertia2: float = 1.0
    max_velocity1: float = 2.0
    max_velocity2: float = 2.0
    dt: float = 0.001
    success_error_threshold: float = 0.25

    def validate(self) -> None:
        if self.kp < 0 or self.kd < 0:
            raise ValueError("Controller gains must be non-negative")
        if self.inertia1 <= 0 or self.inertia2 <= 0:
            raise ValueError("Joint inertias must be positive")
        if self.max_velocity1 <= 0 or self.max_velocity2 <= 0:
            raise ValueError("Maximum velocities must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.success_error_threshold <= 0:
            raise ValueError("success_error_threshold must be positive")

@dataclass(frozen=True)
class JointState:
    q1: float
    q2: float
    velocity1: float
    velocity2: float


@dataclass(frozen=True)
class TrialResult:
    shape: str
    profile: str
    segment_duration: float
    trial: int
    mean_error: float
    rms_error: float
    max_error: float
    max_joint_velocity1: float
    max_joint_velocity2: float
    max_joint_acceleration1: float
    max_joint_acceleration2: float
    velocity_limit_fraction1: float
    velocity_limit_fraction2: float
    max_effort1: float
    max_effort2: float
    jerk_rms1: float
    jerk_rms2: float
    jerk_rms: float
    max_jerk1: float
    max_jerk2: float
    final_position_error: float
    runtime_seconds: float
    success: bool
    time: np.ndarray
    desired_x: np.ndarray
    desired_y: np.ndarray
    actual_x: np.ndarray
    actual_y: np.ndarray
    actual_q1: np.ndarray
    actual_q2: np.ndarray

    def summary(self) -> dict[str, str | float | int]:
        result = asdict(self)
        result.pop("time")
        result.pop("desired_x")
        result.pop("desired_y")
        result.pop("actual_x")
        result.pop("actual_y")
        result.pop("actual_q1")
        result.pop("actual_q2")
        return result


def joint_pd_control(
    q_desired: np.ndarray,
    velocity_desired: np.ndarray,
    state: JointState,
    config: ControllerConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate joint torques and acceleration for the current state."""
    config.validate()
    q_actual = np.array([state.q1, state.q2], dtype=float)
    velocity_actual = np.array([state.velocity1, state.velocity2], dtype=float)

    torque = (
        config.kp * (q_desired - q_actual)
        + config.kd * (velocity_desired - velocity_actual)
    )
    inertias = np.array([config.inertia1, config.inertia2], dtype=float)
    acceleration = torque / inertias
    return torque, acceleration


def simulate_trial(
    trajectory: Trajectory,
    config: ControllerConfig = ControllerConfig(),
    geometry: ArmGeometry = ArmGeometry(),
    initial_offset: np.ndarray | None = None,
    initial_velocity: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Simulate one trial and return time, desired state, actual state, and effort."""
    config.validate()
    if trajectory.time.size < 2:
        raise ValueError("trajectory must contain at least two samples")
    if not np.all(np.isfinite(trajectory.time)):
        raise ValueError("trajectory time must contain finite values")

    time = np.arange(
        trajectory.time[0],
        trajectory.time[-1] + config.dt * 0.5,
        config.dt,
    )
    if time[-1] < trajectory.time[-1]:
        time = np.append(time, trajectory.time[-1])

    desired_x = np.interp(time, trajectory.time, trajectory.x)
    desired_y = np.interp(time, trajectory.time, trajectory.y)

    desired_q1 = np.unwrap(np.interp(time, trajectory.time, trajectory.q1))
    desired_q2 = np.unwrap(np.interp(time, trajectory.time, trajectory.q2))
    desired_velocity1 = np.gradient(
        desired_q1,
        time,
        edge_order=2 if len(time) > 2 else 1,
    )
    desired_velocity2 = np.gradient(
        desired_q2,
        time,
        edge_order=2 if len(time) > 2 else 1,
    )

    if initial_offset is None:
        initial_offset = np.zeros(2)
    if initial_velocity is None:
        initial_velocity = np.zeros(2)
    if np.asarray(initial_offset).shape != (2,) or np.asarray(initial_velocity).shape != (2,):
        raise ValueError("initial_offset and initial_velocity must be two-element arrays")

    state = JointState(
        q1=float(desired_q1[0] + initial_offset[0]),
        q2=float(desired_q2[0] + initial_offset[1]),
        velocity1=float(initial_velocity[0]),
        velocity2=float(initial_velocity[1]),
    )

    actual_q1 = np.empty(len(time), dtype=float)
    actual_q2 = np.empty(len(time), dtype=float)
    actual_velocity1 = np.empty(len(time), dtype=float)
    actual_velocity2 = np.empty(len(time), dtype=float)
    actual_acceleration1 = np.empty(len(time), dtype=float)
    actual_acceleration2 = np.empty(len(time), dtype=float)
    effort1 = np.empty(len(time), dtype=float)
    effort2 = np.empty(len(time), dtype=float)

    max_velocity = np.array(
        [config.max_velocity1, config.max_velocity2],
        dtype=float,
    )
    for index, (q1_desired, q2_desired, velocity1_desired, velocity2_desired) in enumerate(
        zip(desired_q1, desired_q2, desired_velocity1, desired_velocity2)
    ):
        torque, acceleration = joint_pd_control(
            np.array([q1_desired, q2_desired]),
            np.array([velocity1_desired, velocity2_desired]),
            state,
            config,
        )

        velocity = np.array([state.velocity1, state.velocity2], dtype=float)
        velocity += acceleration * config.dt
        velocity = np.clip(velocity, -max_velocity, max_velocity)

        q_actual = np.array([state.q1, state.q2], dtype=float)
        q_actual += velocity * config.dt

        actual_q1[index] = q_actual[0]
        actual_q2[index] = q_actual[1]
        actual_velocity1[index] = velocity[0]
        actual_velocity2[index] = velocity[1]
        actual_acceleration1[index] = acceleration[0]
        actual_acceleration2[index] = acceleration[1]
        effort1[index] = torque[0]
        effort2[index] = torque[1]

        state = JointState(
            q1=float(q_actual[0]),
            q2=float(q_actual[1]),
            velocity1=float(velocity[0]),
            velocity2=float(velocity[1]),
        )

    actual_x, actual_y = forward_kinematics(actual_q1, actual_q2, geometry)
    actual_acceleration = np.column_stack(
        (actual_acceleration1, actual_acceleration2)
    )
    actual_velocity = np.column_stack(
        (actual_velocity1, actual_velocity2)
    )
    effort = np.column_stack((effort1, effort2))
    actual_q = np.column_stack((actual_q1, actual_q2))
    desired_x = np.asarray(desired_x)
    desired_y = np.asarray(desired_y)
    actual_x = np.asarray(actual_x)
    actual_y = np.asarray(actual_y)

    return (
        time,
        np.column_stack((desired_x, desired_y)),
        np.column_stack((actual_x, actual_y)),
        actual_q,
        actual_velocity,
        actual_acceleration,
        effort,
    )


def calculate_tracking_metrics(
    shape: str,
    profile: str,
    segment_duration: float,
    trial_number: int,
    time: np.ndarray,
    desired_position: np.ndarray,
    actual_position: np.ndarray,
    actual_q: np.ndarray,
    actual_velocity: np.ndarray,
    actual_acceleration: np.ndarray,
    effort: np.ndarray,
    config: ControllerConfig,
    runtime_seconds: float,
) -> TrialResult:
    error = np.hypot(
        actual_position[:, 0] - desired_position[:, 0],
        actual_position[:, 1] - desired_position[:, 1],
    )
    max_velocity = np.array(
        [config.max_velocity1, config.max_velocity2],
        dtype=float,
    )
    at_limit = (
        np.abs(actual_velocity) >= max_velocity * (1.0 - 1e-9)
    ).astype(float)
    if len(time) > 1:
        time_steps = np.diff(time)
        jerk1 = np.diff(actual_acceleration[:, 0]) / time_steps
        jerk2 = np.diff(actual_acceleration[:, 1]) / time_steps
    else:
        jerk1 = np.array([0.0])
        jerk2 = np.array([0.0])

    jerk_rms1 = float(np.sqrt(np.mean(jerk1 ** 2)))
    jerk_rms2 = float(np.sqrt(np.mean(jerk2 ** 2)))
    jerk_rms = float(np.sqrt(0.5 * (np.mean(jerk1 ** 2) + np.mean(jerk2 ** 2))))
    final_position_error = float(
        np.hypot(
            actual_position[-1, 0] - desired_position[-1, 0],
            actual_position[-1, 1] - desired_position[-1, 1],
        )
    )
    finite = bool(
        np.all(np.isfinite(error))
        and np.all(np.isfinite(actual_position))
        and np.all(np.isfinite(actual_acceleration))
    )
    success = finite and float(np.max(error)) < config.success_error_threshold

    return TrialResult(
        shape=shape,
        profile=profile,
        segment_duration=segment_duration,
        trial=trial_number,
        mean_error=float(np.mean(error)),
        rms_error=float(np.sqrt(np.mean(error ** 2))),
        max_error=float(np.max(error)),
        max_joint_velocity1=float(np.max(np.abs(actual_velocity[:, 0]))),
        max_joint_velocity2=float(np.max(np.abs(actual_velocity[:, 1]))),
        max_joint_acceleration1=float(np.max(np.abs(actual_acceleration[:, 0]))),
        max_joint_acceleration2=float(np.max(np.abs(actual_acceleration[:, 1]))),
        velocity_limit_fraction1=float(np.mean(at_limit[:, 0])),
        velocity_limit_fraction2=float(np.mean(at_limit[:, 1])),
        max_effort1=float(np.max(np.abs(effort[:, 0]))),
        max_effort2=float(np.max(np.abs(effort[:, 1]))),
        jerk_rms1=jerk_rms1,
        jerk_rms2=jerk_rms2,
        jerk_rms=jerk_rms,
        max_jerk1=float(np.max(np.abs(jerk1))),
        max_jerk2=float(np.max(np.abs(jerk2))),
        final_position_error=final_position_error,
        runtime_seconds=float(runtime_seconds),
        success=success,
        time=time,
        desired_x=desired_position[:, 0],
        desired_y=desired_position[:, 1],
        actual_x=actual_position[:, 0],
        actual_y=actual_position[:, 1],
        actual_q1=actual_q[:, 0],
        actual_q2=actual_q[:, 1],
    )

def run_experiment_matrix(
    segment_durations: Iterable[float] = (1.0, 0.5, 0.25),
    repeats: int = 5,
    config: ControllerConfig = ControllerConfig(),
    geometry: ArmGeometry = ArmGeometry(),
    dt: float = 0.01,
) -> list[TrialResult]:
    config.validate()
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    rng = np.random.default_rng(381)
    circle_waypoints = generate_circle_waypoints(points=12)
    square_waypoints = generate_square_waypoints()
    shapes = {
        "circle": circle_waypoints,
        "square": square_waypoints,
    }
    results: list[TrialResult] = []

    for segment_duration in segment_durations:
        if segment_duration <= 0:
            raise ValueError("segment_duration must be positive")
        for shape_name, waypoints in shapes.items():
            for profile in ("linear", "quintic"):
                trajectory = generate_waypoint_trajectory(
                    waypoints,
                    segment_duration=segment_duration,
                    dt=dt,
                    profile=profile,
                    geometry=geometry,
                )
                for trial_number in range(repeats):
                    if trial_number == 0:
                        initial_offset = np.zeros(2)
                        initial_velocity = np.zeros(2)
                    else:
                        initial_offset = rng.normal(0.0, 0.01, size=2)
                        initial_velocity = rng.normal(0.0, 0.02, size=2)

                    runtime_start = perf_counter()
                    (
                        time,
                        desired_position,
                        actual_position,
                        actual_q,
                        actual_velocity,
                        actual_acceleration,
                        effort,
                    ) = simulate_trial(
                        trajectory,
                        config=config,
                        geometry=geometry,
                        initial_offset=initial_offset,
                        initial_velocity=initial_velocity,
                    )
                    runtime_seconds = perf_counter() - runtime_start
                    results.append(
                        calculate_tracking_metrics(
                            shape_name,
                            profile,
                            segment_duration,
                            trial_number,
                            time,
                            desired_position,
                            actual_position,
                            actual_q,
                            actual_velocity,
                            actual_acceleration,
                            effort,
                            config,
                            runtime_seconds,
                        )
                    )
    return results

def save_results_csv(results: Iterable[TrialResult], output_path: Path) -> None:
    result_list = list(results)
    if not result_list:
        raise ValueError("No experiment results to save")

    fieldnames = list(result_list[0].summary().keys())
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in result_list:
            writer.writerow(result.summary())


def save_summary_csv(results: Iterable[TrialResult], output_path: Path) -> None:
    result_list = list(results)
    if not result_list:
        raise ValueError("No experiment results to summarize")

    grouped: dict[tuple[str, str, float], list[TrialResult]] = {}
    for result in result_list:
        key = (result.shape, result.profile, result.segment_duration)
        grouped.setdefault(key, []).append(result)

    fieldnames = [
        "shape",
        "profile",
        "segment_duration",
        "repeated_trials",
        "success_rate",
        "mean_error",
        "mean_error_std",
        "rms_error",
        "rms_error_std",
        "max_error",
        "max_error_std",
        "mean_jerk_rms",
        "mean_jerk_rms_std",
        "mean_final_position_error",
        "mean_runtime_seconds",
        "mean_max_joint_velocity",
        "mean_max_joint_acceleration",
        "mean_max_effort",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for (shape, profile, duration), trials in sorted(grouped.items()):
            mean_errors = np.array([trial.mean_error for trial in trials])
            rms_errors = np.array([trial.rms_error for trial in trials])
            max_errors = np.array([trial.max_error for trial in trials])
            jerk_rms = np.array([trial.jerk_rms for trial in trials])
            final_errors = np.array([trial.final_position_error for trial in trials])
            runtimes = np.array([trial.runtime_seconds for trial in trials])
            max_velocities = np.array([
                max(trial.max_joint_velocity1, trial.max_joint_velocity2)
                for trial in trials
            ])
            max_accelerations = np.array([
                max(trial.max_joint_acceleration1, trial.max_joint_acceleration2)
                for trial in trials
            ])
            max_efforts = np.array([
                max(trial.max_effort1, trial.max_effort2)
                for trial in trials
            ])
            writer.writerow(
                {
                    "shape": shape,
                    "profile": profile,
                    "segment_duration": duration,
                    "repeated_trials": len(trials),
                    "success_rate": float(np.mean([trial.success for trial in trials])),
                    "mean_error": float(np.mean(mean_errors)),
                    "mean_error_std": float(np.std(mean_errors)),
                    "rms_error": float(np.mean(rms_errors)),
                    "rms_error_std": float(np.std(rms_errors)),
                    "max_error": float(np.mean(max_errors)),
                    "max_error_std": float(np.std(max_errors)),
                    "mean_jerk_rms": float(np.mean(jerk_rms)),
                    "mean_jerk_rms_std": float(np.std(jerk_rms)),
                    "mean_final_position_error": float(np.mean(final_errors)),
                    "mean_runtime_seconds": float(np.mean(runtimes)),
                    "mean_max_joint_velocity": float(np.mean(max_velocities)),
                    "mean_max_joint_acceleration": float(np.mean(max_accelerations)),
                    "mean_max_effort": float(np.mean(max_efforts)),
                }
            )

def plot_results(
    results: Iterable[TrialResult],
    output_path: Path,
) -> None:
    result_list = list(results)
    if not result_list:
        raise ValueError("No experiment results to plot")
    
    figure, axes = plt.subplots(3, 2, figsize=(13, 13))
    metrics = [
        ("maximum error", lambda r: r.max_error),
        ("RMS error", lambda r: r.rms_error),
        ("joint acceleration", lambda r: max(
            r.max_joint_acceleration1,
            r.max_joint_acceleration2,
        )),
        ("jerk RMS", lambda r: r.jerk_rms),
        ("final position error", lambda r: r.final_position_error),
        ("success rate", lambda r: float(r.success)),
    ]

    for metric_index, (metric_name, metric_value) in enumerate(metrics):
        row = metric_index // 2
        column = metric_index % 2
        axis = axes[row, column]
        axis.set_title(metric_name.title())
        axis.set_xlabel("Segment duration")
        axis.grid(True, alpha=0.3)
        axis.invert_xaxis()
        for shape_name, marker in (("circle", "o"), ("square", "s")):
            for profile, linestyle in (("linear", "-"), ("quintic", "--")):
                grouped: dict[float, list[float]] = {}
                for result in result_list:
                    if result.shape == shape_name and result.profile == profile:
                        grouped.setdefault(
                            result.segment_duration,
                            [],
                        ).append(metric_value(result))

                durations = sorted(grouped)
                means = [np.mean(grouped[duration]) for duration in durations]
                stds = [np.std(grouped[duration]) for duration in durations]
                axis.errorbar(
                    durations,
                    means,
                    yerr=stds,
                    marker=marker,
                    linestyle=linestyle,
                    capsize=3,
                    label=f"{shape_name} {profile}",
                )
        axis.legend(fontsize=8)

    figure.suptitle("Phase D: Repeated Experiment Metrics")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.show()

def main() -> None:
    config = ControllerConfig(
        kp=40.0,
        kd=8.0,
        inertia1=1.0,
        inertia2=1.0,
        max_velocity1=2.0,
        max_velocity2=2.0,
        dt=0.001,
    )
    results = run_experiment_matrix(
        segment_durations=(1.0, 0.5, 0.25),
        repeats=5,
        config=config,
        dt=0.01,
    )
    save_results_csv(results, Path("stage3_results.csv"))
    save_summary_csv(results, Path("stage4_phase_d_summary.csv"))
    plot_results(results, Path("stage3_tracking.png"))

    for result in results:
        if result.trial == 0:
            print(
                f"{result.shape:6} {result.profile:7} "
                f"T={result.segment_duration:.2f}: "
                f"RMS={result.rms_error:.4f}, max={result.max_error:.4f}"
            )

if __name__ == "__main__":
    main()
