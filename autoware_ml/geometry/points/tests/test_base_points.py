# Copyright 2026 TIER IV, Inc.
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
# limitations under the License.

"""Unit tests for the BasePoints container."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.types.geometry import PointFeatureName

XYZI = [PointFeatureName.X, PointFeatureName.Y, PointFeatureName.Z, PointFeatureName.INTENSITY]
XYZIT = XYZI + [PointFeatureName.TIMESTAMP_DIFFERENCE]


class TestTimestampDifferenceDim(unittest.TestCase):
    """The timestamp difference dimension through construction, mutation and concatenation."""

    def test_defaults_to_absent(self) -> None:
        points = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=1.0)

        self.assertEqual(points.timestamp_difference_dim, -1)

    def test_accepts_matching_dimension(self) -> None:
        points = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=4)

        self.assertEqual(points.timestamp_difference_dim, 4)

    def test_rejects_out_of_range_or_mismatched_dimension(self) -> None:
        with self.assertRaisesRegex(ValueError, "within"):
            LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=5)
        with self.assertRaisesRegex(ValueError, "points at feature"):
            LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=3)

    def test_add_timestamp_difference_sets_dimension(self) -> None:
        points = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=1.0)

        points.add_timestamp_difference(0.5)

        self.assertEqual(points.timestamp_difference_dim, 4)
        torch.testing.assert_close(points.points[:, 4], torch.full((2,), 0.5))

    def test_concat_keeps_dimension(self) -> None:
        first = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=1.0)
        second = LiDARPoints(torch.ones((3, 4)), XYZI, timestamp=0.9)
        first.add_timestamp_difference(0.0)
        second.add_timestamp_difference(0.1)

        merged = LiDARPoints.concat([first, second])

        self.assertEqual(merged.shape, (5, 5))
        self.assertEqual(merged.timestamp_difference_dim, 4)
        self.assertEqual(merged.timestamp, 1.0)
        torch.testing.assert_close(merged.points[:, 4], torch.tensor([0.0, 0.0, 0.1, 0.1, 0.1]))

    def test_concat_without_dimension_stays_absent(self) -> None:
        merged = LiDARPoints.concat(
            [
                LiDARPoints(torch.zeros((2, 4)), XYZI, 1.0),
                LiDARPoints(torch.ones((1, 4)), XYZI, 1.0),
            ]
        )

        self.assertEqual(merged.timestamp_difference_dim, -1)

    def test_concat_rejects_mismatched_dimension(self) -> None:
        first = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=4)
        second = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0)

        with self.assertRaisesRegex(ValueError, "timestamp_difference_dim"):
            LiDARPoints.concat([first, second])

    def test_copies_keep_dimension(self) -> None:
        points = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=4)

        self.assertEqual(points.deep_copy().timestamp_difference_dim, 4)
        self.assertEqual(points.shallow_copy().timestamp_difference_dim, 4)
        self.assertEqual(points.detach().timestamp_difference_dim, 4)


def tagged_points(source_names: list[str], names: tuple[str, ...]) -> LiDARPoints:
    """Build one point per entry of ``source_names``, its x coordinate its position.

    Args:
        source_names: Lidar source of each point.
        names: Source names the indices refer to.

    Returns:
        LiDARPoints carrying the sources.
    """
    points = torch.zeros((len(source_names), 4))
    points[:, 0] = torch.arange(len(source_names), dtype=torch.float32)
    return LiDARPoints(
        points,
        XYZI,
        timestamp=0.0,
        source_indices=torch.tensor([names.index(name) for name in source_names]),
        source_names=names,
    )


def sources_of(points: LiDARPoints) -> list[str]:
    """Name the lidar source of every point.

    Args:
        points: Points carrying sources.

    Returns:
        The source name of each point in order.
    """
    return [points.source_names[index] for index in points.source_indices.tolist()]


class TestLidarSources(unittest.TestCase):
    """The lidar source of each point through construction, removal, shuffle and concatenation."""

    def test_points_carry_no_source_by_default(self) -> None:
        """Test that points built without sources report none.

        Input: two points built without source arguments.
        Expected: no source indices and no source names.
        Check: the two properties.
        """
        points = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=0.0)

        self.assertIsNone(points.source_indices)
        self.assertEqual(points.source_names, ())

    def test_rejects_sources_that_do_not_fit(self) -> None:
        """Test that source indices that do not match the points or the names are refused.

        Input: one index for two points, an index past the names, int32 indices, repeated
        names, and names without indices.
        Expected: a ValueError for each.
        Check: the exceptions.
        """
        cases = {
            "one index for two points": (torch.tensor([0]), ("A",)),
            "index past the names": (torch.tensor([0, 1]), ("A",)),
            "int32 indices": (torch.tensor([0, 0], dtype=torch.int32), ("A",)),
            "repeated names": (torch.tensor([0, 1]), ("A", "A")),
            "names without indices": (None, ("A",)),
        }
        for case, (indices, names) in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                LiDARPoints(
                    torch.zeros((2, 4)),
                    XYZI,
                    timestamp=0.0,
                    source_indices=indices,
                    source_names=names,
                )

    def test_sources_follow_the_points_through_removal_and_shuffle(self) -> None:
        """Test that each point keeps its source when points are removed or shuffled.

        Input: eight points, each from its own source, the second removed, then the rest
        shuffled with a fixed seed.
        Expected: the shuffle moves the points, and each remaining point, told apart by its x
        coordinate, keeps its own source.
        Check: that the order changed, and the source of every point against the source its x
        coordinate had at the start.
        """
        original = [f"LIDAR_{index}" for index in range(8)]
        points = tagged_points(original, tuple(original))
        torch.manual_seed(0)

        points.remove_points(torch.tensor([index != 1 for index in range(8)]))
        points.shuffle()

        positions = points.points[:, 0].long().tolist()
        self.assertEqual(sorted(positions), [0, 2, 3, 4, 5, 6, 7])
        self.assertNotEqual(positions, [0, 2, 3, 4, 5, 6, 7])
        self.assertEqual(sources_of(points), [original[position] for position in positions])

    def test_concat_maps_every_part_onto_one_list_of_names(self) -> None:
        """Test that concatenated points keep their sources when the parts list other names.

        Input: points from A and B with the names (A, B), and points from C and A with the
        names (C, A).
        Expected: the names A, B, C in the order they first appear, and the sources A, B, C, A.
        Check: the names and the source of every point.
        """
        first = tagged_points(["A", "B"], ("A", "B"))
        second = tagged_points(["C", "A"], ("C", "A"))

        merged = LiDARPoints.concat([first, second])

        self.assertEqual(merged.source_names, ("A", "B", "C"))
        self.assertEqual(sources_of(merged), ["A", "B", "C", "A"])

    def test_concat_rejects_points_with_and_without_sources(self) -> None:
        """Test that points without sources cannot join points with sources.

        Input: points carrying sources and points carrying none.
        Expected: a ValueError, since the points without one would lose their lidar.
        Check: the exception.
        """
        with self.assertRaisesRegex(ValueError, "with and without lidar sources"):
            LiDARPoints.concat(
                [tagged_points(["A"], ("A",)), LiDARPoints(torch.zeros((1, 4)), XYZI, 0.0)]
            )

    def test_concat_without_sources_stays_without(self) -> None:
        """Test that concatenating points without sources gives points without sources.

        Input: two clouds of one point each, neither carrying sources.
        Expected: two points and no sources.
        Check: the length and the source indices.
        """
        merged = LiDARPoints.concat(
            [
                LiDARPoints(torch.zeros((1, 4)), XYZI, 0.0),
                LiDARPoints(torch.ones((1, 4)), XYZI, 0.0),
            ]
        )

        self.assertEqual(len(merged), 2)
        self.assertIsNone(merged.source_indices)

    def test_source_mask_selects_the_points_of_the_named_sources(self) -> None:
        """Test that the source mask selects exactly the points of the named sources.

        Input: points from A, B, C and B; the mask of B and C, of no name, and of the unknown
        name D; and points without sources.
        Expected: False, True, True, True; all False; a ValueError naming D; and a ValueError
        for the points without sources.
        Check: the masks and the exceptions.
        """
        points = tagged_points(["A", "B", "C", "B"], ("A", "B", "C"))

        self.assertEqual(points.source_mask(["B", "C"]).tolist(), [False, True, True, True])
        self.assertEqual(points.source_mask([]).tolist(), [False] * 4)
        with self.assertRaisesRegex(ValueError, r"no lidar source\(s\) \['D'\]"):
            points.source_mask(["D"])
        with self.assertRaisesRegex(ValueError, "carry no lidar source"):
            LiDARPoints(torch.zeros((1, 4)), XYZI, 0.0).source_mask(["A"])

    def test_copies_keep_the_sources(self) -> None:
        """Test that the copies of points keep their sources.

        Input: points from A and B, copied deep, copied shallow and detached.
        Expected: each copy has the same names and sources.
        Check: the names and the source of every point of each copy.
        """
        points = tagged_points(["A", "B"], ("A", "B"))

        for copied in (points.deep_copy(), points.shallow_copy(), points.detach()):
            self.assertEqual(copied.source_names, ("A", "B"))
            self.assertEqual(sources_of(copied), ["A", "B"])


if __name__ == "__main__":
    unittest.main()
