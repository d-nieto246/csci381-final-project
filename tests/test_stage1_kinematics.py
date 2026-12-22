import unittest

import numpy as np

from stage1_kinematics import ArmGeometry, forward_kinematics, inverse_kinematics


class Stage1KinematicsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = ArmGeometry(link1=1.0, link2=0.7)

    def test_known_two_link_position(self) -> None:
        x, y = forward_kinematics(np.pi / 2, 0.0, self.geometry)
        self.assertAlmostEqual(float(x), 0.0, places=12)
        self.assertAlmostEqual(float(y), 1.7, places=12)

    def test_inverse_forward_round_trip(self) -> None:
        targets = [
            (0.9, 0.9),
            (-0.8, 1.0),
            (1.5, 0.2),
        ]
        for target_x, target_y in targets:
            with self.subTest(target=(target_x, target_y)):
                q1, q2 = inverse_kinematics(
                    target_x,
                    target_y,
                    self.geometry,
                    elbow="up",
                )
                reached_x, reached_y = forward_kinematics(
                    q1,
                    q2,
                    self.geometry,
                )
                error = np.hypot(reached_x - target_x, reached_y - target_y)
                self.assertLess(float(error), 1e-12)

    def test_elbow_solutions_are_distinct(self) -> None:
        q1_up, q2_up = inverse_kinematics(
            0.9,
            0.9,
            self.geometry,
            elbow="up",
        )
        q1_down, q2_down = inverse_kinematics(
            0.9,
            0.9,
            self.geometry,
            elbow="down",
        )
        self.assertNotAlmostEqual(q2_up, q2_down)
        reached_up = forward_kinematics(q1_up, q2_up, self.geometry)
        reached_down = forward_kinematics(q1_down, q2_down, self.geometry)
        for reached in (reached_up, reached_down):
            error = np.hypot(reached[0] - 0.9, reached[1] - 0.9)
            self.assertLess(float(error), 1e-12)

    def test_unreachable_target_raises(self) -> None:
        with self.assertRaises(ValueError):
            inverse_kinematics(5.0, 5.0, self.geometry)


if __name__ == "__main__":
    unittest.main()
