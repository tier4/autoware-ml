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
from jaxtyping import Bool, Float32, Shaped
import numpy as np
import shapely
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.base import BaseTransform

# T4 databases are released in versions, db_j6gen2_v1, db_j6gen2_v2 and so on.
_DATABASE_VERSION_SUFFIX = re.compile(r"_v\d+$")

# The region of one camera: one polygon, a list of [x, y] vertices, or a list of such polygons,
# one per part, see normalize_region.
Region = Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]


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


def scene_name(scene_token: str) -> str:
    """Name of a scene without its version.

    The versions of a T4 scene, the last component of its token
    ``<database>/<scene_uuid>/<version>``, are releases of one recording, so they share the
    vehicle that recorded it. A nuScenes token (``scene-0061``) has no version, so the whole token
    is returned and it never matches a configured scene.

    Args:
        scene_token: Scene token of the frame.

    Returns:
        The token without its last component, e.g. ``db_j6gen2_v3/<scene_uuid>``.
    """
    return scene_token.rsplit("/", 1)[0]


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
    except (TypeError, ValueError):
        vertices = None
    if vertices is None or vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError(f"A polygon is a list of [x, y] vertices, got {polygon!r}.")
    if vertices.shape[0] < 3:
        raise ValueError(f"A polygon needs at least three vertices, got {vertices.shape[0]}.")
    if not np.all((vertices >= 0.0) & (vertices <= 1.0)):
        raise ValueError("Polygon coordinates are normalized to the image size, within [0, 1].")
    return vertices


def normalize_region(region: Region) -> list[Float32[np.ndarray, "num_vertices 2"]]:
    """Validate the region of one camera, one polygon or a list of polygons.

    A camera can see separate parts of the vehicle, such as the roof and two sensor housings, so
    its region is one ``[[x0, y0], [x1, y1], ...]`` polygon or a list of them, one per part. A
    list whose first item is itself a list of vertices is a list of parts.

    Args:
        region: One polygon or a list of polygons, see :func:`normalize_polygon`.

    Returns:
        The vertices of every part, each of shape ``(num_vertices, 2)``.

    Raises:
        ValueError: If the region or one of its parts is malformed, see
            :func:`normalize_polygon`.
    """
    first = region[0] if isinstance(region, Sequence) and len(region) else None
    has_parts = isinstance(first, Sequence) and len(first) > 0 and isinstance(first[0], Sequence)
    return (
        [normalize_polygon(part) for part in region] if has_parts else [normalize_polygon(region)]
    )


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


def visible_outlines(
    corners: Float32[torch.Tensor, "num_bboxes 8 3"],
    lidar2image: Float32[torch.Tensor, "4 4"],
    height: int,
    width: int,
) -> Shaped[np.ndarray, " num_bboxes"]:
    """Outline of every box on the image of one camera, clipped to the image.

    A box is convex, so its pinhole projection is the convex hull of the projected corners in
    front of the camera and of the points where the segments between its corners cross a plane
    just in front of the camera. These crossings keep the part of a box that reaches behind the
    camera, which extends to the image border. Every pair of corners is cut, not only the
    edges: the cut of a diagonal lies inside the cut box, so it leaves the hull as it is and the
    corner order does not matter.

    Args:
        corners: Corners of the boxes in the lidar frame.
        lidar2image: Lidar-to-image projection of the camera.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        One shapely geometry per box, on the pixel-center grid ``[0, width - 1] x
        [0, height - 1]`` the regions are rasterized on. It is empty, a point or a line when the
        camera does not see the box, and None when the box is entirely behind the camera.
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
    return shapely.intersection(hulls, shapely.box(0.0, 0.0, width - 1, height - 1))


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

    The vehicles of one platform differ too, in their camera mounting and in the image geometry
    their calibration gives, and a database version can mix them. So a scene can be mapped, in
    ``scene_polygons``, onto a key of ``polygons`` of its own, e.g. one per vehicle: the scene is
    named by its token without the version, see :func:`scene_name`. A mapped scene takes the
    polygons of its key as a whole. Once ``scene_polygons`` is set, every scene needs an entry:
    a scene without one raises instead of falling back to its database.

    The database of a frame is read from its scene token. A frame of a database without polygons
    and a camera without a polygon have no region, so a dataset that mixes vehicle platforms only
    covers the platforms that are configured. A misspelled database or camera name therefore looks
    the same as one left out: nothing is masked and nothing is reported.
    """

    def __init__(
        self,
        polygons: Mapping[str, Mapping[str, Region]],
        scene_polygons: Mapping[str, str] | None = None,
    ) -> None:
        """Validate the polygons.

        Args:
            polygons: For every database, with or without its version, or any other key that
                ``scene_polygons`` names, the region of every camera, a ``[[x0, y0], [x1, y1],
                ...]`` list of vertices in normalized raw-image coordinates or a list of them,
                see :func:`normalize_region`.
            scene_polygons: For a scene, ``<database>/<scene_uuid>``, the key of ``polygons`` it
                takes. When set, every scene of the data needs an entry. None or empty, the
                default, looks every frame up by its database.

        Raises:
            ValueError: If a region is malformed, see :func:`normalize_region`, a scene is not
                named ``<database>/<scene_uuid>``, or a scene takes a key ``polygons`` does
                not have.
        """
        self.polygons = {
            str(group): {
                str(camera): normalize_region(region) for camera, region in cameras.items()
            }
            for group, cameras in polygons.items()
        }
        self.scene_polygons = {
            str(scene): str(key) for scene, key in (scene_polygons or {}).items()
        }
        # A scene named with its version, or by its uuid alone, would never match a frame.
        for scene in self.scene_polygons:
            if scene.count("/") != 1:
                raise ValueError(
                    "A scene is named <database>/<scene_uuid>, its scene token without the "
                    f"trailing /<version>, got {scene!r}."
                )
        missing = sorted(set(self.scene_polygons.values()) - set(self.polygons))
        if missing:
            raise ValueError(f"scene_polygons maps onto keys polygons does not have: {missing}.")
        # The polygons and the raw image size are fixed for a camera, so every mask and outline
        # is built once, keyed by database, camera and image size.
        self._masks: dict[tuple[str, str, int, int], Bool[torch.Tensor, "height width"]] = {}
        self._outlines: dict[tuple[str, str, int, int], shapely.Geometry] = {}

    def masked_cameras(
        self, model_gt_sample: ModelGTSample, user: str
    ) -> tuple[str, list[tuple[int, str]]] | None:
        """Find the cameras of a sample to mask, and check that none is augmented yet.

        Args:
            model_gt_sample: Sample holding the loaded camera images and the frame metadata,
                which the calling transform requires.
            user: Name of the calling transform, for the error message.

        Returns:
            The key of the polygons of the frame, see :meth:`polygons_key`, and the index and
            name of every camera of the sample with a region, or None when the frame has no
            region at all.

        Raises:
            ValueError: If the scene of the frame has no entry in a set ``scene_polygons``, see
                :meth:`polygons_key`, or a camera with a polygon already carries an image
                augmentation. The polygon is drawn on the raw image, so it would cover the wrong
                pixels. A padding leaves the augmentation matrix as it is, so a padded image is
                not detected: the transform must run before the padding too.
        """
        # Both are checked in the _validate_required_keys() of the calling transform
        scene_token = (
            model_gt_sample.frame_meta.scene_token  # type: ignore[reportOptionalMemberAccess]
        )
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        group = self.polygons_key(scene_token)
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

    def polygons_key(self, scene_token: str) -> str:
        """Key of the polygons of a scene.

        Args:
            scene_token: Scene token of the frame.

        Returns:
            The key ``scene_polygons`` maps the scene onto when it is set, else the versioned
            database name of the scene if it has polygons, else its database group.

        Raises:
            ValueError: If ``scene_polygons`` is set and has no entry for the scene.
        """
        scene = scene_name(scene_token)
        if self.scene_polygons:
            if scene not in self.scene_polygons:
                raise ValueError(
                    f"Scene {scene!r} has no entry in scene_polygons. Once scene_polygons is "
                    "set, every scene takes the polygons of its own vehicle: map the scene onto "
                    "the key of its vehicle."
                )
            return self.scene_polygons[scene]
        database = database_name(scene_token)
        return database if database in self.polygons else database_group(database)

    def mask(
        self, group: str, camera: str, height: int, width: int
    ) -> Bool[torch.Tensor, "height width"]:
        """Return the rasterized region of one camera of one group.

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
            # One part at a time: cv2.fillPoly leaves out where the polygons it is given overlap.
            parts = [
                rasterize_polygon(part, height, width) for part in self.polygons[group][camera]
            ]
            self._masks[key] = torch.stack(parts).any(dim=0)
        return self._masks[key]

    def outline(self, group: str, camera: str, height: int, width: int) -> shapely.Geometry:
        """Return the region of one camera of one group on the pixel grid of its image.

        A hand-drawn polygon can cross itself, as a bow tie does. ``cv2.fillPoly`` paints each of
        its parts, so every polygon is made valid into the same parts, and the polygons of a
        region in several parts are joined, as :meth:`mask` joins their masks.

        Args:
            group: Key of the polygons of the frame, see :meth:`masked_cameras`.
            camera: Camera name.
            height: Image height in pixels.
            width: Image width in pixels.

        Returns:
            The region :meth:`mask` rasterizes, as a valid polygon or multipolygon in pixels.
        """
        key = (group, camera, height, width)
        if key not in self._outlines:
            self._outlines[key] = shapely.union_all(
                [
                    shapely.make_valid(shapely.Polygon(polygon_to_pixels(part, height, width)))
                    for part in self.polygons[group][camera]
                ]
            )
        return self._outlines[key]


class MaskEgoVehicle(BaseTransform):
    """Paint over the image regions where the ego vehicle occludes the view of a camera.

    Every pixel inside the region of a camera, see :class:`EgoVehicleRegions`, is set to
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
        polygons: Mapping[str, Mapping[str, Region]],
        fill_value: float | Sequence[float] = 0.0,
        scene_polygons: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the MaskEgoVehicle transform.

        Args:
            polygons: For every database, with or without its version, or any other key that
                ``scene_polygons`` names, the region of every camera to mask, a ``[[x0, y0],
                [x1, y1], ...]`` list of vertices in normalized raw-image coordinates or a list
                of them, see :class:`EgoVehicleRegions`.
            fill_value: Value of the masked pixels, one for every channel or one per channel,
                in the range the images are loaded in. Zero, the default, paints them black.
            scene_polygons: For a scene, ``<database>/<scene_uuid>``, the key of ``polygons`` it
                takes, see :class:`EgoVehicleRegions`. When set, every scene of the data needs an
                entry. None or empty, the default, looks every frame up by its database.

        Raises:
            ValueError: If the polygons or ``scene_polygons`` are malformed, see
                :class:`EgoVehicleRegions`, or ``fill_value`` is neither one value nor a flat,
                non-empty list of values.
        """
        super().__init__(probability=None)
        self.regions = EgoVehicleRegions(polygons, scene_polygons)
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
            ValueError: If the scene of the frame has no entry in a set ``scene_polygons``, a
                camera to mask already carries an image augmentation, or ``fill_value`` has
                neither one value nor one per channel of the images.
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
    regions included. The projection is a pinhole one through ``lidar2images``, as T4 images are
    stored undistorted; the distortion coefficients some older databases still carry are not used,
    as ``LoadAnnotations2DFromBoxes3D`` does not use them either. A box that some camera sees and
    that every camera which sees it hides is dropped: with :class:`MaskEgoVehicle` painting those
    regions, no pixel of the box is left for the model. A box no camera sees is kept, it is not
    the ego vehicle that hides it.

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

    def __init__(
        self,
        polygons: Mapping[str, Mapping[str, Region]],
        scene_polygons: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the BBoxesEgoVehicleFilter transform.

        Args:
            polygons: For every database, with or without its version, or any other key that
                ``scene_polygons`` names, the region of every camera, see
                :class:`EgoVehicleRegions`. Pass the polygons :class:`MaskEgoVehicle` paints.
            scene_polygons: For a scene, ``<database>/<scene_uuid>``, the key of ``polygons`` it
                takes, see :class:`EgoVehicleRegions`. Pass the map :class:`MaskEgoVehicle` uses.
                None or empty, the default, looks every frame up by its database.

        Raises:
            ValueError: If the polygons or ``scene_polygons`` are malformed, see
                :class:`EgoVehicleRegions`.
        """
        super().__init__(probability=None)
        self.regions = EgoVehicleRegions(polygons, scene_polygons)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes hidden by the ego vehicle in every camera that sees them.

        Args:
            model_gt_sample: Sample holding the loaded images and the 3D boxes.

        Returns:
            The sample with the hidden boxes removed, in place.

        Raises:
            ValueError: If the scene of the frame has no entry in a set ``scene_polygons``, or a
                camera with a region already carries an image augmentation.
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
        for index, lidar2image in enumerate(camera_image_data.lidar2images):
            outlines = visible_outlines(corners, lidar2image, height, width)
            # A box entirely behind the camera has no outline, whose NaN area is not above zero
            sees = shapely.area(outlines) > 0.0
            seen |= sees
            if index not in camera_names:
                seen_unhidden |= sees
                continue
            region = self.regions.outline(group, camera_names[index], height, width)
            hidden = shapely.covers(region, outlines)
            seen_unhidden |= sees & ~hidden

        bboxes.remove_bboxes(torch.from_numpy(~seen | seen_unhidden))
        return model_gt_sample
