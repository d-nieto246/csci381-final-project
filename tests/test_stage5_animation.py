import unittest

import numpy as np

from stage3_control import ControllerConfig
from stage5_animation import generate_animation_runs


class Stage5AnimationTests(unittest.TestCase):
    def test_animation_runs_cover_shapes_and_profiles(self) -> None:
        runs = generate_animation_runs(
            segment_duration=1.0,
            controller_config=ControllerConfig(),
        )
        self.assertEqual(len(runs), 4)
        for run in runs:
            self.assertTrue(np.all(np.isfinite(run.time)))
            self.assertTrue(np.all(np.isfinite(run.desired_position)))
            self.assertTrue(np.all(np.isfinite(run.actual_position)))
            self.assertTrue(np.all(np.isfinite(run.actual_q)))
            self.assertGreater(len(run.time), 100)

    def test_all_animation_shapes_are_known(self) -> None:
        runs = generate_animation_runs(segment_duration=1.0)
        keys = {(run.shape, run.profile) for run in runs}
        self.assertEqual(
            keys,
            {
                ("circle", "linear"),
                ("circle", "quintic"),
                ("square", "linear"),
                ("square", "quintic"),
            },
        )


if __name__ == "__main__":
    unittest.main()
