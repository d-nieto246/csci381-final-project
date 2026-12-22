import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from stage2_trajectories import generate_circle_waypoints
from stage1_kinematics import ArmGeometry, forward_kinematics, inverse_kinematics
from stage6_opensim import (
    Scene,
    _ProgressiveStroke,
    apply_motion_frame,
    build_humanoid_model,
    create_opensim_exports,
    load_waypoints_csv,
    main,
    prepare_scene_waypoints,
    _resolve_playback_profile,
)


class Stage6OpenSimTests(unittest.TestCase):
    def test_playback_profile_defaults_to_linear_for_builtin_square(self) -> None:
        self.assertEqual(
            _resolve_playback_profile("square", False, None),
            "linear",
        )
        self.assertEqual(
            _resolve_playback_profile("square", False, "quintic"),
            "quintic",
        )
        self.assertEqual(
            _resolve_playback_profile("circle", False, None),
            "quintic",
        )
        self.assertEqual(
            _resolve_playback_profile("square", True, None),
            "quintic",
        )

    def test_square_cli_uses_linear_by_default_and_honors_override(self) -> None:
        for extra_args, expected_profile in (
            ([], "linear"),
            (["--profile", "quintic"], "quintic"),
        ):
            with (
                patch(
                    "sys.argv",
                    ["stage6_opensim.py", "--shape", "square", *extra_args],
                ),
                patch("stage6_opensim.play_live_visualizer") as play_visualizer,
            ):
                main()
            self.assertEqual(
                play_visualizer.call_args.kwargs["profile"],
                expected_profile,
            )

    def test_exports_loadable_humanoid_models_and_motion_files(self) -> None:
        import opensim

        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            exports = create_opensim_exports(output_dir, segment_duration=0.2)
            self.assertEqual(len(exports), 4)

            for export in exports:
                model = opensim.Model(str(export.model_path))
                model.initSystem()
                coordinate_names = {
                    model.getCoordinateSet().get(index).getName()
                    for index in range(model.getCoordinateSet().getSize())
                }
                self.assertEqual(
                    coordinate_names,
                    {"shoulder_flexion", "elbow_flexion"},
                )
                self.assertLess(model.getBodySet().getSize(), 30)
                self.assertTrue(export.states_path.exists())
                self.assertTrue(export.desired_markers_path.exists())
                self.assertTrue(export.actual_markers_path.exists())

                states = opensim.Storage(str(export.states_path))
                state_labels = states.getColumnLabels()
                labels = {
                    state_labels.get(index)
                    for index in range(state_labels.getSize())
                }
                self.assertIn("shoulder_flexion", labels)
                self.assertIn("elbow_flexion", labels)
                self.assertEqual(labels, coordinate_names | {"time"})
                states_text = export.states_path.read_text(encoding="utf-8")
                data_start = states_text.index("endheader\n") + len("endheader\n")
                state_lines = states_text[data_start:].splitlines()
                self.assertEqual(
                    state_lines[0].split(),
                    ["time", "shoulder_flexion", "elbow_flexion"],
                )
                self.assertIn("nColumns=3", states_text)

                marker_table = opensim.TimeSeriesTableVec3(
                    str(export.actual_markers_path)
                )
                self.assertEqual(marker_table.getNumColumns(), 1)
                self.assertGreater(marker_table.getNumRows(), 100)

    def test_custom_waypoint_csv_supports_header(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "star.csv"
            path.write_text(
                "x,y\n0.7,0.2\n1.1,0.2\n0.8,-0.1\n"
                "1.0,0.4\n0.6,0.4\n",
                encoding="utf-8",
            )
            points = load_waypoints_csv(path)
            self.assertEqual(points.shape, (5, 2))
            np.testing.assert_allclose(points[0], [0.7, 0.2])

    def test_scene_preparation_preserves_shape_and_centers_vertical_axis(self) -> None:
        points = generate_circle_waypoints(points=12)
        transformed = prepare_scene_waypoints(points)
        np.testing.assert_allclose(
            np.mean(transformed, axis=0),
            [np.mean(points[:, 0]), 0.0],
            atol=1e-12,
        )
        original_distances = np.linalg.norm(
            points[1:] - points[:-1],
            axis=1,
        )
        transformed_distances = np.linalg.norm(
            transformed[1:] - transformed[:-1],
            axis=1,
        )
        np.testing.assert_allclose(transformed_distances, original_distances)

    def test_open_sim_pen_tip_matches_two_link_forward_kinematics(self) -> None:
        import opensim

        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            geometry = ArmGeometry()
            waypoints = prepare_scene_waypoints(
                generate_circle_waypoints(points=12)
            )
            model_path = build_humanoid_model(
                output_dir / "humanoid.osim",
                waypoints,
                geometry,
            )
            model = opensim.Model(str(model_path))
            state = model.initSystem()
            q1, q2 = inverse_kinematics(
                float(waypoints[0, 0]),
                float(waypoints[0, 1]),
                geometry,
            )
            apply_motion_frame(
                model,
                state,
                np.array([q1, q2]),
                0.1,
            )
            marker = model.getMarkerSet().get("pen_tip")
            tip = marker.getLocationInGround(state)
            tip_x, tip_y = forward_kinematics(q1, q2, geometry)
            scene = Scene()
            self.assertAlmostEqual(
                tip.get(0),
                scene.shoulder_x + float(tip_x),
                places=8,
            )
            self.assertAlmostEqual(
                tip.get(1),
                scene.shoulder_y + float(tip_y),
                places=8,
            )
            self.assertAlmostEqual(
                tip.get(2),
                scene.board_z + scene.board_depth / 2,
                places=8,
            )

    def test_progressive_stroke_reveals_fixed_lines_and_resets_for_loop(self) -> None:
        class RecordingVisualizer:
            def __init__(self) -> None:
                self.decorations = []
                self.body_indices = []
                self.transforms = []

            def addDecoration(self, body_index, transform, geometry):
                self.body_indices.append(body_index)
                self.transforms.append(transform)
                self.decorations.append(geometry)
                return len(self.decorations) - 1

            def updDecoration(self, index):
                return self.decorations[index]

        visualizer = RecordingVisualizer()
        points = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]])
        stroke = _ProgressiveStroke(
            visualizer,
            points,
            np.array([0.0, 1.0, 2.0]),
            Scene(),
        )

        self.assertEqual(visualizer.decorations, [])
        stroke.update(0.0)
        self.assertEqual(visualizer.decorations, [])

        stroke.update(1.0)
        self.assertEqual(len(visualizer.decorations), 1)
        self.assertEqual(visualizer.body_indices, [0])
        self.assertEqual(len(visualizer.transforms), 1)
        first_line = visualizer.decorations[0]
        self.assertAlmostEqual(first_line.getPoint1().get(0), Scene().shoulder_x)
        self.assertAlmostEqual(
            first_line.getPoint1().get(2),
            Scene().board_z + Scene().board_depth / 2 + Scene().trace_depth_offset,
        )
        self.assertEqual(first_line.getRepresentation(), first_line.DrawDefault)

        stroke.update(2.0)
        self.assertEqual(len(visualizer.decorations), 2)
        self.assertEqual(visualizer.body_indices, [0, 0])
        self.assertEqual(
            visualizer.decorations[1].getRepresentation(),
            visualizer.decorations[1].DrawDefault,
        )

        stroke.update(0.0)
        self.assertEqual(first_line.getRepresentation(), first_line.Hide)
        self.assertEqual(
            visualizer.decorations[1].getRepresentation(),
            visualizer.decorations[1].Hide,
        )

    def test_unreachable_custom_path_fails_explicitly(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            points = np.array(
                [[4.0, 0.0], [4.1, 0.1], [4.2, 0.0]],
                dtype=float,
            )
            with self.assertRaises(ValueError):
                create_opensim_exports(
                    Path(temporary_directory),
                    segment_duration=0.1,
                    custom_waypoints=points,
                )


if __name__ == "__main__":
    unittest.main()
