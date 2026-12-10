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

"""Masking of the image regions the ego vehicle occludes and of the boxes it hides."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re

import cv2
from jaxtyping import Bool, Float32
import numpy as np
import shapely
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.base import BaseTransform

# T4 databases are released in versions, db_j6gen2_v1, db_j6gen2_v2 and so on.
_DATABASE_VERSION_SUFFIX = re.compile(r"_v\d+$")


def database_name(scene_token: str) -> str:
    """Name of the database a scene was recorded in.

    The T4 scene token is ``<database>/<scene_uuid>/<version>``, see
    ``autoware_ml.datamodule.t4dataset.frame_meta.scene_dir_fragment``. A nuScenes token
    (``scene-0061``) has no database part, so the whole token is returned and it never matches
    a configured database.

    Args:
        scene_token: Scene token of the frame.

    Returns:
        The first component of the token, e.g. ``db_j6gen2_v3``.
    """
    return scene_token.split("/", 1)[0]


def database_group(database: str) -> str:
    """Name of a database without its version.

    Args:
        database: Database name, see :func:`database_name`.

    Returns:
        The database name with its ``_v<N>`` suffix removed, e.g. ``db_j6gen2`` for
        ``db_j6gen2_v3``.
    """
    return _DATABASE_VERSION_SUFFIX.sub("", database)


def normalize_polygon(
    polygon: Sequence[Sequence[float]],
) -> Float32[np.ndarray, "num_vertices 2"]:
    """Validate a ``[[x0, y0], [x1, y1], ...]`` polygon in normalized image coordinates.

    Args:
        polygon: Vertices as ``[x, y]`` pairs, x along the image width and y along its height,
            both in ``[0, 1]``.

    Returns:
        The vertices as an array of shape ``(num_vertices, 2)``.

    Raises:
        ValueError: If a vertex is not an ``[x, y]`` pair, or the polygon has fewer than three
            vertices or a value outside ``[0, 1]``.
    """
    try:
        vertices = np.asarray(polygon, dtype=np.float32)
    except ValueError:
        vertices = None
    if vertices is None or vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError(f"A polygon is a list of [x, y] vertices, got {polygon!r}.")
    if vertices.shape[0] < 3:
        raise ValueError(f"A polygon needs at least three vertices, got {vertices.shape[0]}.")
    if not np.all((vertices >= 0.0) & (vertices <= 1.0)):
        raise ValueError("Polygon coordinates are normalized to the image size, within [0, 1].")
    return vertices


def polygon_to_pixels(
    vertices: Float32[np.ndarray, "num_vertices 2"], height: int, width: int
) -> Float32[np.ndarray, "num_vertices 2"]:
    """Scale a normalized polygon to the pixel grid of an image.

    The normalized coordinates span the pixel centers, so 0 is the first pixel and 1 the last
    one of each axis, and every vertex is rounded to the nearest pixel.

    Args:
        vertices: Normalized vertices of shape ``(num_vertices, 2)``.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        Pixel vertices of shape ``(num_vertices, 2)``.
    """
    return np.round(vertices * np.array([width - 1, height - 1], dtype=np.float32))


def rasterize_polygon(
    vertices: Float32[np.ndarray, "num_vertices 2"], height: int, width: int
) -> Bool[torch.Tensor, "height width"]:
    """Rasterize a normalized polygon onto an image grid, see :func:`polygon_to_pixels`.

    Args:
        vertices: Normalized vertices of shape ``(num_vertices, 2)``.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        Mask of the pixels inside the polygon, its boundary included.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon_to_pixels(vertices, height, width).astype(np.int32)], 1)
    return torch.from_numpy(mask.astype(bool))


# Depth of the plane the box edges are cut at before the projection. The part of a box closer
# to the camera than this projects far past the image border, so it does not change the outline.
_NEAR_PLANE_DEPTH = 1e-2
# Longest edge, in pixels, a geometry keeps before it is moved between the raw image and the
# pinhole image of a camera with lens distortion: the distortion bends straight edges, so they
# are followed point by point.
_DISTORTION_SEGMENT_LENGTH = 2.0


def _has_distortion(coefficients: Float32[torch.Tensor, " num_coefficients"]) -> bool:
    """Whether OpenCV distortion coefficients describe any distortion."""
    return coefficients.numel() > 0 and bool(torch.any(coefficients))


def undistort_geometry(
    geometry: shapely.Geometry,
    camera_matrix: Float32[torch.Tensor, "3 3"],
    coefficients: Float32[torch.Tensor, " num_coefficients"],
) -> shapely.Geometry:
    """Map a geometry of the raw image onto the pinhole image of the camera.

    Its edges are sampled every few pixels and every sample is moved to where the pinhole model
    puts it. Without distortion the geometry is returned as it is.

    Args:
        geometry: Geometry on the raw image, in pixels.
        camera_matrix: Intrinsics of the raw image.
        coefficients: OpenCV distortion coefficients of the camera, empty for none.

    Returns:
        The geometry on the pinhole image.
    """
    if not _has_distortion(coefficients):
        return geometry
    camera_matrix_np = camera_matrix.double().numpy()
    distortion = coefficients.double().numpy()

    def undistort(samples: np.ndarray) -> np.ndarray:
        if not len(samples):
            return samples
        undistorted = cv2.undistortPointsIter(
            samples.reshape(-1, 1, 2).astype(np.float64),
            camera_matrix_np,
            distortion,
            None,
            camera_matrix_np,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-6),
        )
        return undistorted.reshape(-1, 2)

    return shapely.transform(shapely.segmentize(geometry, _DISTORTION_SEGMENT_LENGTH), undistort)


def distort_geometries(
    geometries: np.ndarray,
    camera_matrix: Float32[torch.Tensor, "3 3"],
    coefficients: Float32[torch.Tensor, " num_coefficients"],
) -> np.ndarray:
    """Map geometries of the pinhole image of the camera onto its raw image.

    The inverse of :func:`undistort_geometry`. Without distortion the geometries are returned as
    they are.

    Args:
        geometries: Shapely geometries on the pinhole image, in pixels; None entries stay None.
        camera_matrix: Intrinsics of the raw image.
        coefficients: OpenCV distortion coefficients of the camera, empty for none.

    Returns:
        The geometries on the raw image.
    """
    if not _has_distortion(coefficients):
        return geometries
    camera_matrix_np = camera_matrix.double().numpy()
    distortion = coefficients.double().numpy()
    inverse = np.linalg.inv(camera_matrix_np)

    def distort(samples: np.ndarray) -> np.ndarray:
        # OpenCV returns nothing for no points, as when the camera sees no box
        if not len(samples):
            return samples
        rays = np.c_[samples, np.ones(len(samples))] @ inverse.T
        distorted, _ = cv2.projectPoints(
            rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), camera_matrix_np, distortion
        )
        return distorted.reshape(-1, 2)

    return shapely.transform(shapely.segmentize(geometries, _DISTORTION_SEGMENT_LENGTH), distort)


def visible_outlines(
    corners: Float32[torch.Tensor, "num_bboxes 8 3"],
    lidar2image: Float32[torch.Tensor, "4 4"],
    image: shapely.Polygon,
) -> np.ndarray:
    """Outline of every box on the pinhole image of one camera, clipped to the image.

    A box is convex, so its pinhole projection is the convex hull of the projected corners in
    front of the camera and of the points where the segments between its corners cross a plane
    just in front of the camera. These crossings keep the part of a box that reaches behind the
    camera, which extends to the image border. Every pair of corners is cut, not only the
    edges: the cut of a diagonal lies inside the cut box, so it leaves the hull as it is and the
    corner order does not matter.

    Args:
        corners: Corners of the boxes in the lidar frame.
        lidar2image: Lidar-to-image projection of the camera.
        image: The image on the pinhole image plane, see :func:`undistort_geometry`.

    Returns:
        One shapely geometry per box. It is empty, a point or a line when the camera does not
        see the box, and None when the box is entirely behind the camera.
    """
    num_bboxes = corners.shape[0]
    homogeneous = torch.cat([corners, corners.new_ones(num_bboxes, 8, 1)], dim=2).double()
    projected = homogeneous @ lidar2image.double().T
    depth = projected[..., 2]

    first, second = torch.triu_indices(8, 8, offset=1)
    depth_first, depth_second = depth[:, first], depth[:, second]
    crosses = (depth_first > _NEAR_PLANE_DEPTH) != (depth_second > _NEAR_PLANE_DEPTH)
    ratio = (depth_first - _NEAR_PLANE_DEPTH) / torch.where(
        crosses, depth_first - depth_second, torch.ones_like(depth_first)
    )
    crossings = projected[:, first] + ratio.unsqueeze(-1) * (
        projected[:, second] - projected[:, first]
    )

    points = torch.cat([projected, crossings], dim=1)
    valid = torch.cat([depth > _NEAR_PLANE_DEPTH, crosses], dim=1)
    pixels = points[..., :2] / points[..., 2:3].clamp(min=_NEAR_PLANE_DEPTH)
    box_indices = torch.arange(num_bboxes).unsqueeze(1).expand_as(valid)
    if not valid.any():
        return np.full(num_bboxes, None, dtype=object)

    hulls = shapely.convex_hull(
        shapely.multipoints(
            pixels[valid].numpy(),
            indices=box_indices[valid].numpy(),
            out=np.empty(num_bboxes, dtype=object),
        )
    )
    return shapely.intersection(hulls, image)


class EgoVehicleRegions:
    """Regions of the raw camera images where the ego vehicle occludes the view.

    A camera mounted on the vehicle sees parts of the vehicle itself, its body, mirrors or
    sensor housings, always at the same place in the image. Every vehicle platform has its own
    regions, so they are configured per database and per camera, as polygons in normalized
    raw-image coordinates. A database is named either with its version (``db_j6gen2_v11``), for
    that version alone, or without it (``db_j6gen2``), for every version, see
    :func:`database_group`. The versioned name replaces the unversioned one as a whole, its
    cameras without a polygon are not masked, as the vehicle behind a database can change between
    versions.

    The database of a frame is read from its scene token. A frame of a database without polygons
    and a camera without a polygon have no region, so a dataset that mixes vehicle platforms only
    covers the platforms that are configured. A misspelled database or camera name therefore looks
    the same as one left out: nothing is masked and nothing is reported.
    """

    def __init__(self, polygons: Mapping[str, Mapping[str, Sequence[Sequence[float]]]]) -> None:
        """Validate the polygons.

        Args:
            polygons: For every database, with or without its version, the polygon of every
                camera, a ``[[x0, y0], [x1, y1], ...]`` list of vertices in normalized raw-image
                coordinates.

        Raises:
            ValueError: If a polygon is malformed, see :func:`normalize_polygon`.
        """
        self.polygons = {
            str(group): {
                str(camera): normalize_polygon(polygon) for camera, polygon in cameras.items()
            }
            for group, cameras in polygons.items()
        }
        # The polygons and the raw image size are fixed for a camera, so every mask is
        # rasterized once, keyed by database, camera and image size.
        self._masks: dict[tuple[str, str, int, int], Bool[torch.Tensor, "height width"]] = {}

    def masked_cameras(
        self, model_gt_sample: ModelGTSample, user: str
    ) -> tuple[str, list[tuple[int, str]]] | None:
        """Find the cameras of a sample to mask, and check that none is augmented yet.

        Args:
            model_gt_sample: Sample holding the loaded camera images and the frame metadata,
                which the calling transform requires.
            user: Name of the calling transform, for the error message.

        Returns:
            The key of the polygons of the frame, its versioned database name or its database
            group, and the index and name of every camera of the sample with a polygon, or None
            when the frame has no region at all.

        Raises:
            ValueError: If a camera with a polygon already carries an image augmentation. The
                polygon is drawn on the raw image, so it would cover the wrong pixels. A padding
                leaves the augmentation matrix as it is, so a padded image is not detected: the
                transform must run before the padding too.
        """
        # Both are checked in the _validate_required_keys() of the calling transform
        scene_token = (
            model_gt_sample.frame_meta.scene_token  # type: ignore[reportOptionalMemberAccess]
        )
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        database = database_name(scene_token)
        group = database if database in self.polygons else database_group(database)
        camera_polygons = self.polygons.get(group)
        if not camera_polygons:
            return None

        cameras = [
            (index, name)
            for index, name in enumerate(camera_image_data.camera_names)
            if name in camera_polygons
        ]
        if not cameras:
            return None

        is_augmented = camera_image_data.is_camera_augmented()
        for index, name in cameras:
            if is_augmented[index]:
                raise ValueError(
                    f"{user} must run before any image-space transform, but camera {name!r} "
                    "already carries an image augmentation. Its ego vehicle polygon is drawn on "
                    f"the raw image, so move {user} ahead of the undistortion, resize, crop, flip, "
                    "rotation and padding in the pipeline."
                )
        return group, cameras

    def mask(
        self, group: str, camera: str, height: int, width: int
    ) -> Bool[torch.Tensor, "height width"]:
        """Return the rasterized polygon of one camera of one group.

        Args:
            group: Key of the polygons of the frame, see :meth:`masked_cameras`.
            camera: Camera name.
            height: Image height in pixels.
            width: Image width in pixels.

        Returns:
            Mask of the pixels the ego vehicle occludes.
        """
        key = (group, camera, height, width)
        if key not in self._masks:
            self._masks[key] = rasterize_polygon(self.polygons[group][camera], height, width)
        return self._masks[key]


class MaskEgoVehicle(BaseTransform):
    """Paint over the image regions where the ego vehicle occludes the view of a camera.

    Every pixel inside the polygon of a camera, see :class:`EgoVehicleRegions`, is set to
    ``fill_value``. The polygons are drawn on the raw images, so the transform must run before
    any image-space transform, the undistortion and the padding included. It raises when a camera
    it masks already carries an image augmentation, but a padding, which leaves the augmentation
    matrix as it is, goes undetected. The region then follows the pixels through the later resize,
    crop, flip and rotation.

    Required keys:
        - camera_image_data: the loaded images of every camera.
        - frame_meta: the scene token, which names the database of the frame.
    """

    _required_keys = ["camera_image_data", "frame_meta"]

    def __init__(
        self,
        polygons: Mapping[str, Mapping[str, Sequence[Sequence[float]]]],
        fill_value: float | Sequence[float] = 0.0,
    ) -> None:
        """Initialize the MaskEgoVehicle transform.

        Args:
            polygons: For every database, with or without its version, the polygon of every
                camera to mask, a ``[[x0, y0], [x1, y1], ...]`` list of vertices in normalized
                raw-image coordinates, see :class:`EgoVehicleRegions`.
            fill_value: Value of the masked pixels, one for every channel or one per channel,
                in the range the images are loaded in. Zero, the default, paints them black.

        Raises:
            ValueError: If a polygon is malformed, see :func:`normalize_polygon`, or
                ``fill_value`` is neither one value nor a flat, non-empty list of values.
        """
        super().__init__(probability=None)
        self.regions = EgoVehicleRegions(polygons)
        self.fill_value = torch.as_tensor(fill_value, dtype=torch.float32)
        if self.fill_value.ndim > 1:
            raise ValueError(
                "fill_value is one value or one value per channel, got a nested list of shape "
                f"{tuple(self.fill_value.shape)}."
            )
        if self.fill_value.numel() == 0:
            raise ValueError("fill_value is one value or one value per channel, got none.")

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Paint the ego vehicle regions of every configured camera of the sample.

        Args:
            model_gt_sample: Sample holding the loaded camera images.

        Returns:
            The sample with the ego vehicle regions painted with ``fill_value``.

        Raises:
            ValueError: If a camera to mask already carries an image augmentation, or
                ``fill_value`` has neither one value nor one per channel of the images.
        """
        found = self.regions.masked_cameras(model_gt_sample, type(self).__name__)
        if found is None:
            return model_gt_sample
        group, cameras = found

        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        images = camera_image_data.images.clone()
        num_channels = images.shape[1]
        if self.fill_value.numel() not in (1, num_channels):
            raise ValueError(
                f"fill_value has {self.fill_value.numel()} values, but the images have "
                f"{num_channels} channels: give one value, or one per channel."
            )
        height, width = images.shape[-2:]
        fill_value = self.fill_value.to(images.dtype).reshape(-1, 1)
        for index, name in cameras:
            images[index][:, self.regions.mask(group, name, height, width)] = fill_value

        # model_copy does not validate what it is given, so the copy is validated explicitly.
        masked_camera_image_data = BaseImages.model_validate(
            camera_image_data.model_copy(update={"images": images})
        )
        return model_gt_sample._replace(camera_image_data=masked_camera_image_data)


class BBoxesEgoVehicleFilter(BaseTransform):
    """Drop the 3D boxes the ego vehicle hides from every camera that sees them.

    Every box is projected onto every camera as its outline clipped to the image, see
    :func:`visible_outlines`, which includes the part of a box that reaches behind the camera. A
    camera sees the box when the outline has a non-zero area, and hides it when the ego vehicle
    region of the camera, see :class:`EgoVehicleRegions`, covers the whole outline, concave
    regions included. The outlines are pinhole projections: on a camera with lens distortion they
    are clipped to the image border mapped onto the pinhole image, then mapped back onto the raw
    image, where the region is drawn, to be tested against it, see :func:`undistort_geometry`. A box that some camera sees and that every camera which sees it hides is
    dropped: with :class:`MaskEgoVehicle` painting those regions, no pixel of the box is left
    for the model. A box no camera sees is kept, it is not the ego vehicle that hides it.

    This tells whether any pixel of a box is left, so it does not follow the rule of
    ``LoadAnnotations2DFromBoxes3D``, which gives a camera a 2D target only when the gravity
    center of the box is in front of it, as an axis-aligned rectangle. Dropping the boxes before
    that transform keeps them out of the 2D targets too.

    The regions are drawn on the raw images, so the transform must run before any image-space
    transform, like :class:`MaskEgoVehicle`, and it raises when a camera with a region already
    carries an image augmentation.

    Required keys:
        - camera_image_data: the loaded images of every camera and their calibration.
        - detection3d_gt_bboxes_3d: the 3D ground-truth boxes, in the lidar frame.
        - frame_meta: the scene token, which names the database of the frame.
    """

    _required_keys = ["camera_image_data", "detection3d_gt_bboxes_3d", "frame_meta"]

    def __init__(self, polygons: Mapping[str, Mapping[str, Sequence[Sequence[float]]]]) -> None:
        """Initialize the BBoxesEgoVehicleFilter transform.

        Args:
            polygons: For every database group, the polygon of every camera, a
                ``[[x0, y0], [x1, y1], ...]`` list of vertices in normalized raw-image
                coordinates. Pass the polygons :class:`MaskEgoVehicle` paints.

        Raises:
            ValueError: If a polygon is malformed, see :func:`normalize_polygon`.
        """
        super().__init__(probability=None)
        self.regions = EgoVehicleRegions(polygons)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes hidden by the ego vehicle in every camera that sees them.

        Args:
            model_gt_sample: Sample holding the loaded images and the 3D boxes.

        Returns:
            The sample with the hidden boxes removed, in place.

        Raises:
            ValueError: If a camera with a region already carries an image augmentation.
        """
        # Checked first, so a misplaced transform raises on a frame without boxes too
        found = self.regions.masked_cameras(model_gt_sample, type(self).__name__)
        if found is None:
            return model_gt_sample
        group, cameras = found
        camera_names = dict(cameras)

        # These are checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        bboxes: BaseBBoxes3D = (
            model_gt_sample.detection3d_gt_bboxes_3d  # type: ignore[reportOptionalMemberAccess]
        )
        if not len(bboxes):
            return model_gt_sample

        height, width = camera_image_data.images.shape[-2:]
        corners = bboxes.corners.to(torch.float32)
        seen = np.zeros(len(bboxes), dtype=bool)
        seen_unhidden = np.zeros(len(bboxes), dtype=bool)
        # Pixel centers run from 0 to size - 1, the grid the regions are rasterized on.
        raw_image = shapely.box(0.0, 0.0, width - 1, height - 1)
        for index, lidar2image in enumerate(camera_image_data.lidar2images):
            # Before any image-space transform, these are the intrinsics of the raw image
            camera_matrix = camera_image_data.camera_intrinsics[index]
            coefficients = camera_image_data.distortion_coefficients[index]
            image = undistort_geometry(raw_image, camera_matrix, coefficients)
            outlines = visible_outlines(corners, lidar2image, image)
            sees = np.nan_to_num(shapely.area(outlines)) > 0.0
            seen |= sees
            if index not in camera_names:
                seen_unhidden |= sees
                continue
            # A ring drawn along the image border can touch itself; make_valid keeps its area
            region = shapely.make_valid(
                shapely.Polygon(
                    polygon_to_pixels(
                        self.regions.polygons[group][camera_names[index]], height, width
                    )
                )
            )
            raw_outlines = shapely.intersection(
                distort_geometries(outlines, camera_matrix, coefficients), raw_image
            )
            hidden = shapely.covers(region, raw_outlines)
            seen_unhidden |= sees & ~hidden

        bboxes.remove_bboxes(torch.from_numpy(~seen | seen_unhidden))
        return model_gt_sample
