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


"""Tests for the k-means of the anchors."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.anchors.kmeans import cluster_means, kmeans


class TestKMeans(unittest.TestCase):
    def test_kmeans_centroids_are_the_means_of_their_points(self) -> None:
        """
        Input: two groups of three points around (0, 0) and (10, 10), clustered into two.
        Expected: the centroids sit at the group centers, and each is the mean of the points
          assigned to it, the two groups kept apart.
        """
        points = torch.tensor(
            [[0.0, 0.0], [0.3, 0.0], [0.0, 0.3], [10.0, 10.0], [10.3, 10.0], [10.0, 10.3]]
        )

        centroids, assignments = kmeans(points, 2, iterations=10, seed=0)

        means, _ = cluster_means(points, assignments, 2)
        torch.testing.assert_close(centroids, means)
        self.assertEqual(assignments[:3].unique().numel(), 1)
        self.assertEqual(assignments[3:].unique().numel(), 1)
        self.assertNotEqual(int(assignments[0]), int(assignments[3]))

    def test_kmeans_refuses_zero_iterations(self) -> None:
        """
        Input: four points clustered into two with zero iterations.
        Expected: ValueError, since the assignments would be the placeholder zeros and not the
          nearest centroids.
        """
        with self.assertRaisesRegex(ValueError, "at least one iteration"):
            kmeans(torch.zeros(4, 2), 2, iterations=0, seed=0)

    def test_an_empty_cluster_keeps_its_centroid(self) -> None:
        """
        Input: four identical points clustered into two, so the second cluster stays empty.
        Expected: both centroids stay at the point, the empty one is not zeroed, and every point
          is assigned to the first cluster.
        """
        points = torch.ones(4, 2)

        centroids, assignments = kmeans(points, 2, iterations=3, seed=0)

        torch.testing.assert_close(centroids, torch.ones(2, 2))
        self.assertTrue(bool((assignments == 0).all()))

    def test_cluster_means_are_zero_for_an_empty_cluster(self) -> None:
        """
        Input: three values of two dimensions assigned to clusters 0, 0 and 2 of three.
        Expected: the means of clusters 0 and 2, zero for the empty cluster 1, and the sizes
          2, 0 and 1.
        """
        values = torch.tensor([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
        assignments = torch.tensor([0, 0, 2])

        means, counts = cluster_means(values, assignments, 3)

        torch.testing.assert_close(means, torch.tensor([[2.0, 2.0], [0.0, 0.0], [5.0, 5.0]]))
        self.assertEqual(counts.tolist(), [2, 0, 1])
