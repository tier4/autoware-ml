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

"""
It is a base class for all point cloud data structures, providing common attributes and methods that can be used by derived classes.

Note that the code is modified from:
https://github.com/open-mmlab/mmdetection3d/blob/main/mmdet3d/structures/points/base_points.py
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from collections.abc import Sequence

from jaxtyping import Bool, Float32, Int32, Int64
import numpy.typing as npt
import numpy as np
import torch
from torch import Tensor

from autoware_ml.types.geometry import PointFieldIndex, PointFeatureName
from autoware_ml.types.spatial import BEVDirection


class BasePoints(ABC):
    """
    Abstract base class for point cloud data that defines the common interface
    for every point cloud type.
    Note that it only supports tensor data type for now.
    """

    def __init__(
        self,
        points: Float32[Tensor, "num_points num_point_features"],
        point_feature_names: Sequence[PointFeatureName],
        timestamp: float,
        timestamp_difference_dim: int = -1,
        source_indices: Int64[Tensor, " num_points"] | None = None,
        source_names: Sequence[str] = (),
    ) -> None:
        """
        Initialize the BasePoints instance.

        Args:
            points: A tensor of shape (num_points, num_point_features) representing the point cloud data.
            point_feature_names: A sequence of PointFeatureName representing the names of the features for each point.
            timestamp: A float representing the timestamp of the point cloud data in seconds.
            timestamp_difference_dim: Dimension index of the timestamp difference feature, ``-1``
                when the points carry none. When given, it must point at the feature named
                ``PointFeatureName.TIMESTAMP_DIFFERENCE``.
            source_indices: Index into ``source_names`` of the lidar that measured each point,
                None when the points carry no source. The index follows its point through
                every removal, shuffle and concatenation, and it is no feature of the point.
            source_names: Channel names of the lidar sources the indices refer to.

        Raises:
            ValueError: If ``timestamp_difference_dim`` is out of range or does not point at the
                timestamp difference feature, or the source indices do not fit the points or the
                source names.
        """
        if timestamp_difference_dim != -1:
            if not 0 <= timestamp_difference_dim < len(point_feature_names):
                raise ValueError(
                    f"timestamp_difference_dim must be -1 or within [0, {len(point_feature_names)}), "
                    f"got {timestamp_difference_dim}."
                )
            if (
                point_feature_names[timestamp_difference_dim]
                != PointFeatureName.TIMESTAMP_DIFFERENCE
            ):
                raise ValueError(
                    f"timestamp_difference_dim {timestamp_difference_dim} points at feature "
                    f"'{point_feature_names[timestamp_difference_dim]}', expected "
                    f"'{PointFeatureName.TIMESTAMP_DIFFERENCE}'."
                )

        self._points = points
        self._source_indices: Int64[Tensor, " num_points"] | None = None
        self._source_names: tuple[str, ...] = ()
        self.set_sources(source_indices, source_names)
        self._point_feature_names = point_feature_names
        self._timestamp = timestamp
        # Dimension index for the timestamp difference feature, if it exists. -1 indicates
        # that it does not exist.
        self._timestamp_difference_dim = timestamp_difference_dim

    @property
    def timestamp(self) -> float:
        """Timestamp of the point cloud data in seconds."""
        return self._timestamp

    @property
    def source_indices(self) -> Int64[Tensor, " num_points"] | None:
        """Index into ``source_names`` of the lidar of each point, None without sources."""
        return self._source_indices

    @property
    def source_names(self) -> tuple[str, ...]:
        """Channel names of the lidar sources ``source_indices`` refers to."""
        return self._source_names

    def set_sources(
        self, source_indices: Int64[Tensor, " num_points"] | None, source_names: Sequence[str]
    ) -> None:
        """Set the lidar source of every point.

        Args:
            source_indices: Index into ``source_names`` of the lidar of each point, None to
                drop the sources.
            source_names: Distinct channel names of the lidar sources, empty without sources.

        Raises:
            ValueError: If the indices are not one int64 per point, an index is out of the
                names, the names repeat, or names are given without indices.
        """
        source_names = tuple(source_names)
        if source_indices is None:
            if source_names:
                raise ValueError(f"Source names {list(source_names)} need source indices.")
            self._source_indices = None
            self._source_names = ()
            return
        if len(set(source_names)) != len(source_names):
            raise ValueError(f"Source names must be distinct, got {list(source_names)}.")
        if source_indices.dtype != torch.int64 or source_indices.shape != (len(self._points),):
            raise ValueError(
                f"Expected one int64 source index per point, {len(self._points)} in all, got "
                f"{source_indices.dtype} of shape {tuple(source_indices.shape)}."
            )
        if len(source_indices) and (
            int(source_indices.min()) < 0 or int(source_indices.max()) >= len(source_names)
        ):
            raise ValueError(
                f"Source indices must lie in [0, {len(source_names)}), got "
                f"[{int(source_indices.min())}, {int(source_indices.max())}]."
            )
        self._source_indices = source_indices
        self._source_names = source_names

    def source_mask(self, source_names: Sequence[str]) -> Bool[Tensor, " num_points"]:
        """Select the points measured by the given lidar sources.

        Args:
            source_names: Channel names of the sources to select.

        Returns:
            Bool[Tensor, " num_points"]: True for every point of one of the sources.

        Raises:
            ValueError: If the points carry no sources or a name is not among them.
        """
        if self._source_indices is None:
            raise ValueError("The points carry no lidar source to select from.")
        unknown = [name for name in source_names if name not in self._source_names]
        if unknown:
            raise ValueError(
                f"The points have no lidar source(s) {unknown}, they have "
                f"{list(self._source_names)}."
            )
        selected = torch.tensor(
            [name in source_names for name in self._source_names],
            dtype=torch.bool,
            device=self._source_indices.device,
        )
        return selected[self._source_indices]

    def __len__(self) -> int:
        """
        Get the total number of points.

        Returns:
            int: The number of points.
        """
        return self.shape[0]

    def __repr__(self) -> str:
        """
        Get the string representation of the 3D bounding boxes.

        Returns:
            str: The string representation of the 3D bounding boxes.
        """
        return self.__class__.__name__ + f"(shape={self.shape})"

    def __eq__(self, other: object) -> bool:
        """
        Check if two BasePoints instances are equal.

        Args:
            other: Another BasePoints instance to compare with.
        """
        if not isinstance(other, BasePoints):
            return NotImplemented

        return (
            torch.equal(self.points, other.points)
            and self.point_feature_names == other.point_feature_names
        )

    @property
    def points(self) -> Float32[Tensor, "num_points num_point_features"]:
        """Points in shape (num_points, num_point_features)."""
        return self._points

    @property
    def coords(self) -> Float32[Tensor, "num_points 3"]:
        """Coordinates of each point in shape (num_points, 3)."""
        return self.points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]]

    @coords.setter
    def coords(self, coords: Float32[Tensor, "num_points 3"]) -> None:
        """Set the coordinates of each point in shape (num_points, 3)."""
        self.points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]] = coords

    @property
    def point_feature_names(self) -> Sequence[PointFeatureName]:
        """Names of the features for each point."""
        return self._point_feature_names

    @property
    def shape(self) -> torch.Size:
        """torch.Size(int, int): Shape of points."""
        return self.points.shape

    def feature_dim(self, point_feature_name: PointFeatureName) -> int:
        """Dimension index of the named feature.

        Args:
            point_feature_name (PointFeatureName): Name of the feature to look up.

        Returns:
            int: Dimension index of the feature.

        Raises:
            ValueError: If the points do not carry the feature.
        """
        if point_feature_name not in self._point_feature_names:
            raise ValueError(
                f"The points carry {list(self._point_feature_names)}, not {point_feature_name}."
            )
        return list(self._point_feature_names).index(point_feature_name)

    def feature(self, point_feature_name: PointFeatureName) -> Float32[Tensor, " num_points"]:
        """Values of the named feature for each point.

        Args:
            point_feature_name (PointFeatureName): Name of the feature to read.

        Returns:
            Float32[Tensor, " num_points"]: The feature of each point.
        """
        return self.points[:, self.feature_dim(point_feature_name)]

    def set_feature(
        self,
        point_feature_name: PointFeatureName,
        values: Float32[Tensor, " num_points"],
    ) -> None:
        """Overwrite the values of the named feature.

        Args:
            point_feature_name (PointFeatureName): Name of the feature to write.
            values (Float32[Tensor, " num_points"]): New value of the feature for each point.
        """
        self.points[:, self.feature_dim(point_feature_name)] = values

    @property
    def bev_coords(self) -> Float32[Tensor, "num_points 2"]:
        """Coordinates in BEV (x and y) of the points in shape (num_points, 2)."""
        return self.points[:, [PointFieldIndex.X, PointFieldIndex.Y]]

    @property
    def device(self) -> torch.device:
        """torch.device: Device of the points."""
        return self.points.device

    @property
    def timestamp_difference_dim(self) -> int:
        """int: Dimension index for the timestamp difference feature, if it exists. -1 indicates that it does not exist."""
        return self._timestamp_difference_dim

    def add_timestamp_difference(self, timestamp_difference: float) -> None:
        """Add a timestamp difference feature to the points.

        Args:
            timestamp_difference (float): The timestamp difference to be added to each point.
        """
        num_points = self.points.shape[0]
        timestamp_column = torch.full(
            (num_points, 1),
            timestamp_difference,
            dtype=self.points.dtype,
            device=self.points.device,
        )
        self._points = torch.cat((self._points, timestamp_column), dim=1)
        self._point_feature_names = list(self._point_feature_names) + [
            PointFeatureName.TIMESTAMP_DIFFERENCE
        ]
        self._timestamp_difference_dim = self._points.shape[1] - 1

    def remove_points(self, valid_mask: Bool[Tensor, " num_points"]) -> None:
        """Remove points based on a validity mask.

        Args:
            valid_mask (Bool[Tensor, " num_points"]): A binary mask indicating which points to keep.
        """
        self._points = self._points[valid_mask]
        if self._source_indices is not None:
            self._source_indices = self._source_indices[valid_mask]

    def shuffle(self) -> Int32[Tensor, " num_points"]:
        """Shuffle the points.

        Returns:
            Int32[Tensor, " num_points"]: The shuffled index.
        """
        idx = torch.randperm(self.__len__(), device=self.points.device)
        self._points = self._points[idx]
        if self._source_indices is not None:
            self._source_indices = self._source_indices[idx]
        return idx

    def rotate(self, rotation_matrix: Float32[Tensor, "3 3"]) -> None:
        """Rotate points with the given rotation matrix or angle.

        Args:
            rotation_matrix (Float32[Tensor, "3 3"]): Rotation matrix.

        """
        self.points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]] = (
            self.points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]]
            @ rotation_matrix
        )

    @abstractmethod
    def flip_bev(self, bev_direction: BEVDirection) -> None:
        """Flip the points along given BEV direction.

        Args:
            bev_direction (BEVDirection): Flip direction (horizontal or vertical).
        """
        pass

    def translate(self, trans_vector: Float32[Tensor, "1 3"]) -> None:
        """Translate points with the given translation vector.

        Args:
            trans_vector (Float32[Tensor, "1 3"]): Translation vector of size 1x3.

        """
        self.points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]] += trans_vector

    def in_range_3d(self, point_range: Float32[Tensor, "6"]) -> Bool[Tensor, " num_points"]:
        """Check whether the points are in the given range.

        Args:
            point_range (Float32[Tensor, "6"]): The range of
                point (x_min, y_min, z_min, x_max, y_max, z_max).

        Note:
            In the original implementation of SECOND, checking whether a box in
            the range checks whether the points are in a convex polygon, we try
            to reduce the burden for simpler cases.

        Returns:
            Bool[Tensor, " num_points"]: A binary vector indicating whether each point is inside the
            reference range.
        """
        in_range_flags = (
            (self.points[:, PointFieldIndex.X] >= point_range[0])
            & (self.points[:, PointFieldIndex.Y] >= point_range[1])
            & (self.points[:, PointFieldIndex.Z] >= point_range[2])
            & (self.points[:, PointFieldIndex.X] <= point_range[3])
            & (self.points[:, PointFieldIndex.Y] <= point_range[4])
            & (self.points[:, PointFieldIndex.Z] <= point_range[5])
        )
        return in_range_flags

    def in_grid_range_3d(self, point_range: Float32[Tensor, "6"]) -> Bool[Tensor, " num_points"]:
        """Check whether the points lie in the half-open range [min, max).

        A point on the maximum would fall one cell past a voxel grid over the range, so it
        counts as outside.

        Args:
            point_range (Float32[Tensor, "6"]): The range of
                point (x_min, y_min, z_min, x_max, y_max, z_max).

        Returns:
            Bool[Tensor, " num_points"]: A binary vector indicating whether each point is inside
            the grid range.
        """
        coordinates = self.points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]]
        return ((coordinates >= point_range[:3]) & (coordinates < point_range[3:])).all(dim=1)

    def in_range_bev(self, point_range: Float32[Tensor, "4"]) -> Bool[Tensor, " num_points"]:
        """Check whether the points are in the given BEV range.

        Args:
            point_range (Float32[Tensor, "4"]): The range of
                point (x_min, y_min, x_max, y_max).

        Note:
            In the original implementation of SECOND, checking whether a box in
            the range checks whether the points are in a convex polygon, we try
            to reduce the burden for simpler cases.

        Returns:
            Bool[Tensor, " num_points"]: A binary vector indicating whether each point is inside the
            reference range.
        """
        in_range_flags = (
            (self.points[:, PointFieldIndex.X] >= point_range[0])
            & (self.points[:, PointFieldIndex.Y] >= point_range[1])
            & (self.points[:, PointFieldIndex.X] <= point_range[2])
            & (self.points[:, PointFieldIndex.Y] <= point_range[3])
        )
        return in_range_flags

    def scale(self, scale_factor: float) -> None:
        """Scale the points with horizontal and vertical scaling factors.

        Args:
            scale_factor (float): Scale factor to scale the points.
        """
        self._points[:, [PointFieldIndex.X, PointFieldIndex.Y, PointFieldIndex.Z]] *= scale_factor

    @classmethod
    def concat(cls, points: Sequence[BasePoints]) -> BasePoints:
        """Concatenate a sequence of BasePoints instances into a single BasePoints instance.

        Args:
            points (Sequence[BasePoints]): A sequence of BasePoints instances to be concatenated.

        Returns:
            BasePoints: A new BasePoints instance containing the concatenated points.
        """
        if not points:
            raise ValueError("The points list must not be empty.")

        # Ensure all point_feature_names and timestamp difference dims are the same
        first_point_feature_names = points[0].point_feature_names
        first_timestamp_difference_dim = points[0].timestamp_difference_dim
        for point in points:
            if point.point_feature_names != first_point_feature_names:
                raise ValueError(
                    "All BasePoints instances must have the same point_feature_names for concatenation."
                )
            if point.timestamp_difference_dim != first_timestamp_difference_dim:
                raise ValueError(
                    "All BasePoints instances must have the same timestamp_difference_dim for "
                    f"concatenation, got {first_timestamp_difference_dim} and "
                    f"{point.timestamp_difference_dim}."
                )

        concatenated_points = torch.cat([point.points for point in points], dim=0)
        source_indices, source_names = cls._concat_sources(points)
        # Always use the timestamp_seconds of the first BasePoints instance for the concatenated result
        return cls(
            concatenated_points,
            first_point_feature_names,
            timestamp=points[0].timestamp,
            timestamp_difference_dim=first_timestamp_difference_dim,
            source_indices=source_indices,
            source_names=source_names,
        )

    @staticmethod
    def _concat_sources(
        points: Sequence[BasePoints],
    ) -> tuple[Int64[Tensor, " num_points"] | None, tuple[str, ...]]:
        """Concatenate the lidar sources of point clouds that are concatenated.

        The names of the result are those of every input in the order they first appear, and
        the indices of each input are mapped onto them.

        Args:
            points: Point clouds in the order of the concatenation.

        Returns:
            The source index of every concatenated point and the source names, or None and no
            names when no input carries sources.

        Raises:
            ValueError: If some inputs carry sources and others do not.
        """
        with_sources = [point.source_indices is not None for point in points]
        if not any(with_sources):
            return None, ()
        if not all(with_sources):
            raise ValueError(
                "Point clouds with and without lidar sources cannot be concatenated, the points "
                "without one would lose track of their lidar."
            )
        names: list[str] = []
        for point in points:
            names.extend(name for name in point.source_names if name not in names)
        indices = []
        for point in points:
            to_concatenated = torch.tensor(
                [names.index(name) for name in point.source_names],
                dtype=torch.int64,
                device=point.source_indices.device,  # type: ignore[union-attr]
            )
            indices.append(to_concatenated[point.source_indices])
        return torch.cat(indices, dim=0), tuple(names)

    def to_numpy(self) -> npt.NDArray[np.float32]:
        """Convert the points to a numpy array.

        Returns:
            npt.NDArray[np.float32]: The points as a numpy array.
        """
        return self.points.cpu().numpy()

    def to(self, device: torch.device) -> None:
        """
        Move the 3D bounding boxes to a specified device.

        Args:
            device (torch.device): The device to move the bounding boxes to.
        """
        self._points = self._points.to(device)
        if self._source_indices is not None:
            self._source_indices = self._source_indices.to(device)

    def detach(self) -> BasePoints:
        """
        Detach the 3D bounding boxes from the current computation graph.

        Returns:
            BasePoints: The detached 3D bounding boxes.
        """
        new_points = self.shallow_copy()
        new_points._points = new_points._points.detach()
        return new_points

    def shallow_copy(self) -> BasePoints:
        """
        Create a shallow copy of the 3D bounding boxes.

        Returns:
            BasePoints: A shallow copy of the 3D bounding boxes.
        """
        return copy.copy(self)

    def deep_copy(self) -> BasePoints:
        """
        Create a deep copy of the 3D bounding boxes.

        Returns:
            BasePoints: A deep copy of the 3D bounding boxes.
        """
        return copy.deepcopy(self)

    @classmethod
    def from_numpy(
        cls,
        points_np: npt.NDArray[np.float32],
        point_feature_names: Sequence[PointFeatureName],
        timestamp: float,
    ) -> BasePoints:
        """Load points from a numpy array.

        Args:
            points_np (npt.NDArray[np.float32]): The points as a numpy array.
            point_feature_names (Sequence[PointFeatureName]): The names of the point features.
            timestamp (float): The timestamp of the point cloud data in seconds.
        """
        return cls(
            torch.from_numpy(points_np).float(),
            point_feature_names,
            timestamp=timestamp,
        )
