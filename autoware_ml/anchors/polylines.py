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


"""K-means polyline anchors from the map elements of the datasets, such as those of the online map
head."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch
from jaxtyping import Float

from autoware_ml.anchors.anchor_builder import AnchorBuilder
from autoware_ml.anchors.kmeans import kmeans
from autoware_ml.dataclasses.batch.online_map import vectorize
from autoware_ml.datamodule.base_dataset import BaseDataset
from autoware_ml.datamodule.common.online_map import OnlineMapTask
from autoware_ml.types.tasks import TaskType

logger = logging.getLogger(__name__)


class KMeansPolylineAnchorBuilder(AnchorBuilder):
    """Straight polylines through the k-means centroids of the map elements.

    Every anchor is a segment along the frame x axis through its centroid (Sun et al.,
    SparseDrive, 2024). The map elements come from the online map task.
    """

    name = "online_map_polylines"
    task_types = (TaskType.ONLINE_MAP,)

    def __init__(
        self,
        *,
        num_anchors: int,
        num_points: int,
        record_stride: int,
        segment_length: float,
        iterations: int,
        seed: int,
    ) -> None:
        """Initialize the builder.

        Args:
            num_anchors: Number of anchors.
            num_points: Points of every polyline.
            record_stride: Every how many records of a dataset one is read.
            segment_length: Length of every anchor polyline in meters.
            iterations: Number of k-means iterations.
            seed: Seed of the initial centroids.
        """
        self.num_anchors = num_anchors
        self.num_points = num_points
        self.record_stride = record_stride
        self.segment_length = segment_length
        self.iterations = iterations
        self.seed = seed

    def hash_repr(self) -> str:
        """Canonical text of the anchor settings."""
        return (
            f"{type(self).__name__}(num_anchors={self.num_anchors}, num_points={self.num_points}, "
            f"record_stride={self.record_stride}, segment_length={self.segment_length}, "
            f"iterations={self.iterations}, seed={self.seed})"
        )

    def build(
        self, datasets: Sequence[BaseDataset]
    ) -> Float[np.ndarray, "num_anchors polyline_dims"]:
        """Cluster the map element centroids of the datasets into straight anchors.

        Args:
            datasets: Bound datasets with the online map task.

        Returns:
            The anchors, ``2 * num_points`` coordinates each.

        Raises:
            TypeError: If the online map task of a dataset is not an OnlineMapTask.
            ValueError: If there are fewer map elements than anchors.
        """
        centroids = []
        for dataset in datasets:
            map_task = dataset.dataset_tasks[TaskType.ONLINE_MAP]
            if not isinstance(map_task, OnlineMapTask):
                raise TypeError(
                    f"The online map task of {dataset.database_root_path} is "
                    f"{type(map_task).__name__}, the polyline anchors read an OnlineMapTask."
                )
            source_centroids = self.collect_centroids(map_task)
            logger.info(f"{dataset.database_root_path}: {len(source_centroids):,} map elements")
            centroids.append(source_centroids)
        points = torch.from_numpy(np.concatenate(centroids)).float()
        if len(points) < self.num_anchors:
            raise ValueError(f"{len(points)} map elements cannot seed {self.num_anchors} anchors.")
        clusters, _ = kmeans(points, self.num_anchors, self.iterations, self.seed)
        return self.straight_anchors(clusters.numpy())

    def collect_centroids(self, map_task: OnlineMapTask) -> Float[np.ndarray, "num_elements 2"]:
        """Centroids of the elements in the mapped region of every read record with a map.

        Every ``record_stride``-th record is read.

        Args:
            map_task: Map elements of the records.

        Returns:
            Centroids ``(E, 2)``.
        """
        mapped = [
            record
            for record in range(0, len(map_task.osm_paths), self.record_stride)
            if map_task.osm_paths[record] is not None
        ]
        centroids = [np.zeros((0, 2))]
        for record in mapped:
            sample = map_task.get_gt_sample(record)
            points, _, _ = vectorize(sample.elements, np.eye(4), sample.spec)
            centroids.append(points.mean(axis=1))
        return np.concatenate(centroids)

    def straight_anchors(
        self, centroids: Float[np.ndarray, "num_anchors 2"]
    ) -> Float[np.ndarray, "num_anchors polyline_dims"]:
        """Straight polylines along x through every centroid.

        Every polyline has ``num_points`` points over ``segment_length`` meters.

        Args:
            centroids: Anchor centers ``(A, 2)``.

        Returns:
            Anchors ``(A, 2 * num_points)`` in the flattened polyline layout.
        """
        offsets = np.zeros((self.num_points, 2))
        offsets[:, 0] = np.linspace(
            -self.segment_length / 2, self.segment_length / 2, self.num_points
        )
        return (centroids[:, None] + offsets[None]).reshape(len(centroids), -1)
