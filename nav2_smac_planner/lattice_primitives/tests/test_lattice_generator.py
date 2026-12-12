# Copyright (c) 2021, Matthew Booker
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License. Reserved.

import unittest

from nav2_smac_planner.lattice_primitives.generate_motion_primitives import create_header
from nav2_smac_planner.lattice_primitives.lattice_generator import LatticeGenerator
import numpy as np

MOTION_MODEL = 'ackermann'
TURNING_RADIUS = 0.5
GRID_RESOLUTION = 0.05
STOPPING_THRESHOLD = 5
NUM_OF_HEADINGS = 16
TRAJECTORY_DISTINCTNESS_RATIO = 0.9


class TestLatticeGenerator(unittest.TestCase):
    """Contains the unit tests for the TrajectoryGenerator."""

    def setUp(self):
        config = {
            'motion_model': MOTION_MODEL,
            'turning_radius': TURNING_RADIUS,
            'grid_resolution': GRID_RESOLUTION,
            'stopping_threshold': STOPPING_THRESHOLD,
            'num_of_headings': NUM_OF_HEADINGS,
            'trajectory_distinctness_ratio': TRAJECTORY_DISTINCTNESS_RATIO,
        }

        lattice_gen = LatticeGenerator(config)

        self.minimal_set = lattice_gen.run()

    def test_minimal_set_lengths_are_positive(self):
        # Test that lengths are all positive

        for start_angle in self.minimal_set.keys():
            for trajectory in self.minimal_set[start_angle]:

                self.assertGreaterEqual(trajectory.parameters.arc_length, 0)
                self.assertGreaterEqual(trajectory.parameters.start_straight_length, 0)
                self.assertGreaterEqual(trajectory.parameters.end_straight_length, 0)
                self.assertGreaterEqual(trajectory.parameters.total_length, 0)

    def test_minimal_set_end_points_lie_on_grid(self):
        # Test that end points lie on the grid resolution

        for start_angle in self.minimal_set.keys():
            for trajectory in self.minimal_set[start_angle]:

                end_point_x = trajectory.path.xs[-1]
                end_point_y = trajectory.path.ys[-1]

                div_x = end_point_x / GRID_RESOLUTION
                div_y = end_point_y / GRID_RESOLUTION

                self.assertAlmostEqual(div_x, np.round(div_x), delta=0.00001)
                self.assertAlmostEqual(div_y, np.round(div_y), delta=0.00001)

    def test_minimal_set_end_angle_is_correct(self):
        # Test that end angle agrees with the end angle parameter

        for start_angle in self.minimal_set.keys():
            for trajectory in self.minimal_set[start_angle]:

                end_point_angle = trajectory.path.yaws[-1]

                self.assertEqual(end_point_angle, trajectory.parameters.end_angle)

    def test_output_angles_in_correct_range(self):
        # Test that the outputted angles always lie within 0 to 2*pi

        for start_angle in self.minimal_set.keys():
            for trajectory in self.minimal_set[start_angle]:
                output = trajectory.path.to_output_format()

                for x, y, angle in output:
                    self.assertGreaterEqual(angle, 0)
                    self.assertLessEqual(angle, 2 * np.pi)


class TestOmniLatticeGenerator(unittest.TestCase):
    """Contains the unit tests for the omnidirectional motion model."""

    def setUp(self):
        config = {
            'motion_model': 'omni',
            'turning_radius': 0.2,
            'grid_resolution': GRID_RESOLUTION,
            'stopping_threshold': STOPPING_THRESHOLD,
            'num_of_headings': NUM_OF_HEADINGS,
            'trajectory_distinctness_ratio': TRAJECTORY_DISTINCTNESS_RATIO,
        }

        lattice_gen = LatticeGenerator(config)

        self.spanning_set = lattice_gen.run()

    def test_straight_lengths_match_displacement(self):
        # Test that the length of every straight motion, including the
        # sideways slides, equals the distance from the origin to its end pose

        for start_angle in self.spanning_set.keys():
            for trajectory in self.spanning_set[start_angle]:
                if trajectory.parameters.arc_length > 0:
                    continue

                displacement = np.hypot(trajectory.path.xs[-1], trajectory.path.ys[-1])

                self.assertAlmostEqual(
                    trajectory.parameters.total_length, displacement, delta=0.00001
                )


class TestLatticeHeadings(unittest.TestCase):

    def config(self, count, resolution, threshold, model):
        return dict(
            motion_model=model, turning_radius=0.5, grid_resolution=resolution,
            stopping_threshold=threshold, num_of_headings=count,
            trajectory_distinctness_ratio=0.9,
        )

    def test_small_starting_wave(self):
        paths = LatticeGenerator(self.config(64, 0.1, 5, 'ackermann')).run()
        self.assertTrue(paths)
        for group in paths.values():
            for trajectory in group:
                self.assertGreater(trajectory.parameters.total_length, 0)

    def test_short_rotations(self):
        generator = LatticeGenerator(self.config(64, 0.05, 5, 'diff'))
        paths = generator._add_in_place_turns({a: [] for a in generator.headings})
        for group in paths.values():
            self.assertEqual(len(group), 2)
            for turn in group:
                self.assertGreaterEqual(len(turn.path.yaws), 2)
                error = turn.path.yaws[-1] - turn.parameters.end_angle
                self.assertAlmostEqual(np.arctan2(np.sin(error), np.cos(error)), 0)

    def test_incomplete_heading_set(self):
        for count in (16, 24):
            config = self.config(count, 0.05, 1, 'diff')
            with self.assertRaisesRegex(ValueError, 'stopping_threshold'):
                create_header(config, LatticeGenerator(config).run())
            config['stopping_threshold'] = 5
            header = create_header(config, LatticeGenerator(config).run())
            self.assertEqual(len(header['lattice_metadata']['heading_angles']), count)


if __name__ == '__main__':
    unittest.main()
