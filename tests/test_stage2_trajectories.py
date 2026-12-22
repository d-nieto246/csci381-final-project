import unittest

import numpy as np

from stage2_trajectories import (
    generate_circle_waypoints,
    generate_square_waypoints,
    generate_waypoint_trajectory,
    interpolate_segment,
)


class Stage2TrajectoryTests(unittest.TestCase):
    def test_linear_segment_is_straight(self) -> None:
        _, x, y, _, _ = interpolate_segment(
            np.array([0.0, 0.0]),
            np.array([2.0, 4.0]),
            2.0,
            0.1,
            "linear",
        )
        np.testing.assert_allclose(y, 2 * x, atol=1e-12)
        self.assertAlmostEqual(x[0], 0.0)
        self.assertAlmostEqual(x[-1], 2.0)

    def test_quintic_segment_endpoint_states(self) -> None:
        _, x, y, velocity, acceleration = interpolate_segment(
            np.array([1.0, 2.0]),
            np.array([3.0, 6.0]),
            1.0,
            0.01,
            "quintic",
        )
        np.testing.assert_allclose([x[0], y[0]], [1.0, 2.0], atol=1e-12)
        np.testing.assert_allclose([x[-1], y[-1]], [3.0, 6.0], atol=1e-12)
        np.testing.assert_allclose(velocity[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(velocity[-1], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(acceleration[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(acceleration[-1], [0.0, 0.0], atol=1e-12)

    def test_closed_trajectory_returns_to_start(self) -> None:
        square = generate_square_waypoints()
        trajectory = generate_waypoint_trajectory(
            square,
            segment_duration=0.5,
            dt=0.01,
            profile="quintic",
        )
        np.testing.assert_allclose(
            [trajectory.x[0], trajectory.y[0]],
            square[0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            [trajectory.x[-1], trajectory.y[-1]],
            square[0],
            atol=1e-12,
        )

    def test_circle_and_square_joint_angles_reach_targets(self) -> None:
        for waypoints in (
            generate_circle_waypoints(points=12),
            generate_square_waypoints(),
        ):
            for profile in ("linear", "quintic"):
                trajectory = generate_waypoint_trajectory(
                    waypoints,
                    segment_duration=0.5,
                    dt=0.02,
                    profile=profile,
                )
                from stage1_kinematics import ArmGeometry, forward_kinematics

                reached_x, reached_y = forward_kinematics(
                    trajectory.q1,
                    trajectory.q2,
                    ArmGeometry(),
                )
                error = np.max(np.hypot(reached_x - trajectory.x, reached_y - trajectory.y))
                self.assertLess(error, 1e-12)

    def test_invalid_profile_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            interpolate_segment(
                np.array([0.0, 0.0]),
                np.array([1.0, 1.0]),
                1.0,
                0.01,
                "cubic",
            )


if __name__ == "__main__":
    unittest.main()
