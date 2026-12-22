import unittest

import numpy as np

from stage1_kinematics import ArmGeometry, inverse_kinematics
from stage2_trajectories import generate_circle_waypoints, generate_waypoint_trajectory
from stage3_control import (
    ControllerConfig,
    JointState,
    joint_pd_control,
    run_experiment_matrix,
    simulate_trial,
)


class Stage3ControlTests(unittest.TestCase):
    def test_pd_controller_exact_tracking_produces_no_torque(self) -> None:
        config = ControllerConfig()
        state = JointState(q1=0.5, q2=-0.2, velocity1=0.3, velocity2=-0.1)
        torque, acceleration = joint_pd_control(
            np.array([0.5, -0.2]),
            np.array([0.3, -0.1]),
            state,
            config,
        )
        np.testing.assert_allclose(torque, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(acceleration, [0.0, 0.0], atol=1e-12)

    def test_static_target_controller_settles(self) -> None:
        geometry = ArmGeometry()
        q_desired = np.array(inverse_kinematics(1.0, 1.0, geometry))
        config = ControllerConfig(dt=0.001)

        state = JointState(q1=0.1, q2=-0.1, velocity1=0.0, velocity2=0.0)
        for _ in range(5000):
            _, acceleration = joint_pd_control(q_desired, np.zeros(2), state, config)
            velocity = np.array([state.velocity1, state.velocity2])
            velocity += acceleration * config.dt
            velocity = np.clip(
                velocity,
                [-config.max_velocity1, -config.max_velocity2],
                [config.max_velocity1, config.max_velocity2],
            )
            q = np.array([state.q1, state.q2]) + velocity * config.dt
            state = JointState(
                q1=float(q[0]),
                q2=float(q[1]),
                velocity1=float(velocity[0]),
                velocity2=float(velocity[1]),
            )

        error = np.max(np.abs(np.array([state.q1, state.q2]) - q_desired))
        self.assertLess(error, 1e-4)

    def test_trial_returns_finite_tracking_data(self) -> None:
        waypoints = generate_circle_waypoints(points=12)
        trajectory = generate_waypoint_trajectory(
            waypoints,
            segment_duration=1.0,
            dt=0.01,
            profile="quintic",
        )
        (
            time,
            desired,
            actual,
            actual_q,
            actual_velocity,
            actual_acceleration,
            effort,
        ) = simulate_trial(trajectory)
        for array in (
            time,
            desired,
            actual,
            actual_q,
            actual_velocity,
            actual_acceleration,
            effort,
        ):
            self.assertTrue(np.all(np.isfinite(array)))

    def test_experiment_matrix_has_expected_trials(self) -> None:
        results = run_experiment_matrix(
            segment_durations=(1.0,),
            repeats=2,
        )
        self.assertEqual(len(results), 8)
        for result in results:
            self.assertGreaterEqual(result.jerk_rms, 0.0)
            self.assertGreaterEqual(result.final_position_error, 0.0)
            self.assertGreaterEqual(result.runtime_seconds, 0.0)
            self.assertIsInstance(result.success, bool)


if __name__ == "__main__":
    unittest.main()
