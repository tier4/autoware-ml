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
It is a base class for all image data structures, providing common attributes and methods that can be used by derived classes.
"""

from __future__ import annotations

from collections.abc import Sequence

from jaxtyping import Bool, Float32, Float64, Int64
from pydantic import BaseModel, ConfigDict, model_validator
import torch


def compose_lidar2images(
    camera_intrinsics: Float32[torch.Tensor, "num_cameras 3 3"],
    lidar2cams: Float32[torch.Tensor, "num_cameras 4 4"],
) -> Float32[torch.Tensor, "num_cameras 4 4"]:
    """
    Compose the lidar to image matrices of every camera.

    Args:
      camera_intrinsics: 3x3 intrinsics of every camera.
      lidar2cams: 4x4 lidar to camera matrices.

    Returns:
      The 4x4 lidar to image matrices, the intrinsics padded to homogeneous coordinates
      applied after the lidar to camera matrices.
    """
    homogeneous_intrinsics = torch.eye(
        4, dtype=camera_intrinsics.dtype, device=camera_intrinsics.device
    ).repeat(camera_intrinsics.shape[0], 1, 1)
    homogeneous_intrinsics[:, :3, :3] = camera_intrinsics
    return homogeneous_intrinsics @ lidar2cams


class BaseImages(BaseModel):
    """
    Immutable container for the camera images of a sample and their calibration.

    Note that it only supports tensor data type for now. Every field is frozen, so a
    transform never mutates an instance in place: it builds the updated container with
    ``model_copy(update=...)`` and hands it back to the caller.

    Attributes:
        images: Images in Tensor to represent images for a sample.
        depth_maps: Tensor holding the channels the points projected onto each image carry,
        for example their depth and their intensity. None when the points have not been
        projected onto the images.
        timestamps: Tensor represents the timestamps for each images.
        camera_intrinsics: Tensor represents camera intrinsics for each camera.
        camera_names: Sequence for camera names to represent each image.
        lidar2images: Transformation matrix for lidar to each image.
        lidar2cams: Transformation matrix for lidar to each camera.
        distortion_models: Distortion model name per camera, the ROS name where ROS has one
        (e.g. ``"plumb_bob"``, ``"rational_polynomial"``, ``"tilted"``). Empty string for
        pre-undistorted images.
        distortion_coefficients: Distortion coefficients per camera following the OpenCV
        convention ``(k1, k2, p1, p2[, k3[, ...]])``. The length varies by distortion
        model (4, 5, 8, 12 or 14), hence a sequence of 1D tensors rather than a single
        stacked tensor. An empty tensor for pre-undistorted images.
        augmented_camera_intrinsics: Updated intrinsic matrix after image-space transforms.
        The loading transforms initialize it with a copy of ``camera_intrinsics``.
        image_augmentation_matrices: Composition of the 2D affines applied to the pixels
        by the image-space augmentations, mapping a pixel of the raw loaded image onto
        its location in ``images``. It is stored as a 4x4 homogeneous matrix: the 2D
        rotation and scale sit in the top-left 2x2 block, the pixel translation in the
        first two rows of the last column, and the remaining diagonal is one. Slicing
        ``[:3, :3]`` therefore yields the rotation padded with a unit depth axis and
        ``[:3, 3]`` the translation with a zero depth offset, which is the layout the
        view transforms consume. The loading transforms initialize it with the identity.
        Note that a non-affine image transform, such as the undistortion applied by
        ``UndistortImage``, is not composed into it, so it describes the augmentations
        alone rather than the full raw-image-to-augmented-image mapping.
        noises: Per-camera 4x4 homogeneous perturbation applied to ``lidar2cams`` in the
        camera frame, by ``CalibrationMisalignment`` or by a camera error of
        ``SensorCalibrationError``; when both ran it is their composition, so
        ``inv(noises) @ lidar2cams`` is always the extrinsics without any of them. ``None``
        when no perturbation was applied.
        calibration_statuses: Per-camera ``CalibrationStatus`` value written by
        ``CalibrationMisalignment``, ``None`` until it has run. A camera error of
        ``SensorCalibrationError`` marks statuses that are already there miscalibrated.
    """

    # ``revalidate_instances`` makes ``model_validate`` re-run the field validation on an
    # instance instead of handing it back untouched, which is what lets the transforms
    # validate the containers they build with ``model_copy``, as that call skips it.
    model_config = ConfigDict(
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
        revalidate_instances="always",
    )

    images: Float32[torch.Tensor, "num_cameras num_channels height width"]
    depth_maps: Float32[torch.Tensor, "num_cameras num_depth_channels height width"] | None = None
    timestamps: Float64[torch.Tensor, " num_cameras"]
    camera_intrinsics: Float32[torch.Tensor, "num_cameras 3 3"]
    camera_names: Sequence[str]
    lidar2images: Float32[torch.Tensor, "num_cameras 4 4"]
    lidar2cams: Float32[torch.Tensor, "num_cameras 4 4"]
    distortion_models: Sequence[str]
    distortion_coefficients: Sequence[Float32[torch.Tensor, " num_coefficients"]]
    augmented_camera_intrinsics: Float32[torch.Tensor, "num_cameras 3 3"]
    image_augmentation_matrices: Float32[torch.Tensor, "num_cameras 4 4"]
    noises: Float32[torch.Tensor, "num_cameras 4 4"] | None = None
    calibration_statuses: Int64[torch.Tensor, " num_cameras"] | None = None

    @model_validator(mode="after")
    def check_num_cameras(self) -> BaseImages:
        """
        Check that every per-camera attribute describes the same number of cameras.

        The jaxtyping annotations validate each field on its own, so a shared dimension
        name such as ``num_cameras`` is not enforced across fields. This validator takes
        the leading dimension of ``images`` as the reference and compares the leading
        dimension, or the length, of every other per-camera attribute against it.
        Optional attributes left as ``None`` are skipped.

        Returns:
            The validated instance.

        Raises:
            ValueError: If any per-camera attribute disagrees with ``images`` on the
                number of cameras.
        """
        num_cameras = self.images.shape[0]
        per_camera_counts = {
            "depth_maps": None if self.depth_maps is None else self.depth_maps.shape[0],
            "timestamps": self.timestamps.shape[0],
            "camera_intrinsics": self.camera_intrinsics.shape[0],
            "camera_names": len(self.camera_names),
            "lidar2images": self.lidar2images.shape[0],
            "lidar2cams": self.lidar2cams.shape[0],
            "distortion_models": len(self.distortion_models),
            "distortion_coefficients": len(self.distortion_coefficients),
            "augmented_camera_intrinsics": self.augmented_camera_intrinsics.shape[0],
            "image_augmentation_matrices": self.image_augmentation_matrices.shape[0],
            "noises": None if self.noises is None else self.noises.shape[0],
            "calibration_statuses": (
                None if self.calibration_statuses is None else self.calibration_statuses.shape[0]
            ),
        }
        mismatches = {
            name: count
            for name, count in per_camera_counts.items()
            if count is not None and count != num_cameras
        }
        if mismatches:
            details = ", ".join(f"{name}={count}" for name, count in mismatches.items())
            raise ValueError(
                f"Inconsistent number of cameras: images has {num_cameras} but {details}."
            )
        return self

    @model_validator(mode="after")
    def check_depth_maps_size(self) -> BaseImages:
        """
        Check that ``depth_maps`` has the height and width of ``images``.

        The depth maps are the points projected onto the images, so they only make sense
        pixel-aligned with them. An image-space transform run after the projection would
        leave them at the size the images had before it, which this validator rejects.

        Returns:
            The validated instance.

        Raises:
            ValueError: If ``depth_maps`` is set and its height or width differs from the
                ones of ``images``.
        """
        if self.depth_maps is None:
            return self
        image_size = tuple(self.images.shape[-2:])
        depth_map_size = tuple(self.depth_maps.shape[-2:])
        if depth_map_size != image_size:
            raise ValueError(
                f"Inconsistent image size: images are {image_size} (height, width) but "
                f"depth_maps are {depth_map_size}."
            )
        return self

    @staticmethod
    def identity_image_augmentation_matrices(
        camera_intrinsics: Float32[torch.Tensor, "num_cameras 3 3"],
    ) -> Float32[torch.Tensor, "num_cameras 4 4"]:
        """
        Build the per-camera identity the image augmentation matrices start from.

        Args:
            camera_intrinsics: Intrinsics whose leading dimension, dtype, and device the
                identity matrices are built for.

        Returns:
            The 4x4 identity repeated once per camera.
        """
        return torch.eye(4, dtype=camera_intrinsics.dtype, device=camera_intrinsics.device).repeat(
            camera_intrinsics.shape[0], 1, 1
        )

    @staticmethod
    def homogeneous_image_augmentation_matrices(
        pixel_affines: Float32[torch.Tensor, "num_cameras 3 3"],
    ) -> Float32[torch.Tensor, "num_cameras 4 4"]:
        """
        Lift per-camera 2D pixel affines into the 4x4 layout of ``image_augmentation_matrices``.

        Args:
            pixel_affines: 3x3 affines ``[[R, t], [0, 1]]`` acting on homogeneous pixels.

        Returns:
            4x4 matrices holding ``R`` in the top-left 2x2 block, ``t`` in the first two rows
            of the last column, and one on the remaining diagonal.
        """
        homogeneous = torch.eye(4, dtype=pixel_affines.dtype, device=pixel_affines.device).repeat(
            pixel_affines.shape[0], 1, 1
        )
        homogeneous[:, :2, :2] = pixel_affines[:, :2, :2]
        homogeneous[:, :2, 3] = pixel_affines[:, :2, 2]
        return homogeneous

    def is_camera_augmented(self) -> Bool[torch.Tensor, " num_cameras"]:
        """
        Tell which cameras already carry an image augmentation.

        A padding leaves ``image_augmentation_matrices`` as it is, so a padded camera is not
        reported.

        Returns:
            Per camera, whether its image augmentation matrix differs from the identity the
            loading starts from, see :meth:`identity_image_augmentation_matrices`.
        """
        identity = torch.eye(
            4,
            dtype=self.image_augmentation_matrices.dtype,
            device=self.image_augmentation_matrices.device,
        )
        return torch.tensor(
            [not torch.allclose(matrix, identity) for matrix in self.image_augmentation_matrices],
            dtype=torch.bool,
        )

    def image_augmentation_pixel_affines(self) -> Float32[torch.Tensor, "num_cameras 3 3"]:
        """
        Read ``image_augmentation_matrices`` back as 3x3 affines acting on homogeneous pixels.

        Returns:
            Per-camera 3x3 affines ``[[R, t], [0, 1]]`` such that ``affine @ (u, v, 1)`` is the
            location in ``images`` of the raw pixel ``(u, v)``.
        """
        pixel_affines = torch.eye(
            3,
            dtype=self.image_augmentation_matrices.dtype,
            device=self.image_augmentation_matrices.device,
        ).repeat(self.image_augmentation_matrices.shape[0], 1, 1)
        pixel_affines[:, :2, :2] = self.image_augmentation_matrices[:, :2, :2]
        pixel_affines[:, :2, 2] = self.image_augmentation_matrices[:, :2, 3]
        return pixel_affines

    def update_lidar_transformation_matrices(
        self, augmentation_inverse: Float32[torch.Tensor, "4 4"]
    ) -> BaseImages:
        """
        Keep lidar-camera projection consistent after a lidar-space transform.

        Applies ``augmentation_inverse`` (inverse of the 4x4 point-space augmentation) to
        ``lidar2cams`` and recomputes ``lidar2images`` from ``augmented_camera_intrinsics``.

        Args:
            augmentation_inverse: Inverse of the 4x4 point-space augmentation.

        Returns:
            A new BaseImages holding the updated ``lidar2cams`` and ``lidar2images``. The
            instance it is built from is left untouched.

        Raises:
            ValidationError: If the updated matrices do not match the field annotations.
        """
        # (num_cameras, 4, 4) @ (4, 4)
        augmented_lidar2cam = self.lidar2cams @ augmentation_inverse

        # model_copy does not validate what it is given, so the copy is validated explicitly.
        return BaseImages.model_validate(
            self.model_copy(
                update={
                    "lidar2cams": augmented_lidar2cam,
                    "lidar2images": compose_lidar2images(
                        self.augmented_camera_intrinsics, augmented_lidar2cam
                    ),
                }
            )
        )

    def apply_camera_frame_noises(
        self,
        noises: Float32[torch.Tensor, "num_cameras 4 4"],
        calibration_statuses: Int64[torch.Tensor, " num_cameras"] | None,
    ) -> BaseImages:
        """
        Compose a per-camera noise into the extrinsics and refresh the projections.

        The noise acts in the camera frame, ``T_noisy = T_noise @ T_lidar2cam``, so an
        x-translation shifts projected points along the camera's x-axis; it is the counterpart of
        ``update_lidar_transformation_matrices``, which composes on the LiDAR side.
        ``lidar2images`` is rebuilt from ``augmented_camera_intrinsics`` so it stays consistent
        with any image-space augmentation that already ran. When the container already holds
        ``noises``, the stored noise becomes ``noise @ old_noise``, so
        ``inv(noises) @ lidar2cams`` still gives the extrinsics without any noise.

        Args:
            noises: Per-camera 4x4 noise transforms.
            calibration_statuses: Per-camera status stored with the noise, ``None`` for a
                container that carries no statuses.

        Returns:
            A new BaseImages holding the perturbed extrinsics. The instance it is built from is
            left untouched.

        Raises:
            ValidationError: If the updated tensors do not match the field annotations.
        """
        noisy_lidar2cams = noises @ self.lidar2cams
        total_noises = noises if self.noises is None else noises @ self.noises
        # model_copy does not validate what it is given, so the copy is validated explicitly.
        return BaseImages.model_validate(
            self.model_copy(
                update={
                    "lidar2cams": noisy_lidar2cams,
                    "lidar2images": compose_lidar2images(
                        self.augmented_camera_intrinsics, noisy_lidar2cams
                    ),
                    "noises": total_noises,
                    "calibration_statuses": calibration_statuses,
                }
            )
        )
