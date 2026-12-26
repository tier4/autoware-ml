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

"""Camera undistortion transforms to support ModelGTSample."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample


class UndistortImage(BaseTransform):
    """Undistort every camera image using its distortion coefficients.

    The distortion coefficients are expressed in the frame of the raw image, so this
    transform must run before any other image-space transform, the downscale of
    ``LoadImagesFromFile(cover_size=...)`` included, and it raises when a camera it has to
    undistort already carries an image augmentation. Undistorted cameras have
    their entry in `augmented_camera_intrinsics` replaced by the optimal new camera matrix
    and their distortion coefficients zeroed, so applying the transform twice is a no-op.
    """

    _required_keys = ["camera_image_data"]

    def __init__(self, alpha: float = 0.0) -> None:
        """Initialize the UndistortImage transform.

        Args:
            alpha: Free scaling parameter passed to OpenCV undistortion. 0.0 crops invalid
                pixels, while 1.0 retains the full field of view.
        """
        super().__init__(probability=None)
        self.alpha = alpha

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Undistort every camera image and update its intrinsics.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.

        Returns:
            Updated ModelGTSample instance with an undistorted `camera_image_data`.

        Raises:
            ValueError: If a camera that still has to be undistorted already carries an image
                augmentation: the raw intrinsics and coefficients describe the raw image, so
                undistorting a resized, cropped or flipped image would write intrinsics of the
                raw frame over the augmented ones. Also if a camera still has to be
                undistorted while the sample already carries 2D boxes: the undistortion does
                not move them, so they would stay in pixels of the distorted image.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )

        images = camera_image_data.images
        camera_intrinsics = camera_image_data.camera_intrinsics
        augmented_camera_intrinsics = camera_image_data.augmented_camera_intrinsics.clone()
        image_augmentation_matrices = camera_image_data.image_augmentation_matrices.clone()
        is_augmented = camera_image_data.is_camera_augmented()
        identity = torch.eye(
            4, dtype=image_augmentation_matrices.dtype, device=image_augmentation_matrices.device
        )

        undistorted_images = []
        undistorted_coefficients = []
        for index, coefficients in enumerate(camera_image_data.distortion_coefficients):
            # Nothing to correct for pre-undistorted cameras, keep the image as it is. A
            # zero plumb_bob is a pinhole already, so its coefficients are cleared too to
            # keep them consistent with the empty model name written below.
            if coefficients.numel() == 0 or not torch.any(coefficients):
                undistorted_images.append(images[index])
                undistorted_coefficients.append(torch.zeros(0, dtype=coefficients.dtype))
                continue

            if model_gt_sample.detection2d_gt_sample is not None:
                raise ValueError(
                    f"UndistortImage must run before the 2D boxes are loaded, but the sample "
                    f"already carries them while camera "
                    f"{camera_image_data.camera_names[index]!r} still has to be undistorted. "
                    "The transform does not move them, so load them after it, in pixels of the "
                    "undistorted images."
                )
            if is_augmented[index]:
                raise ValueError(
                    f"UndistortImage must run before any image-space transform, but camera "
                    f"{camera_image_data.camera_names[index]!r} already carries an image "
                    "augmentation. Its distortion coefficients describe the raw image, so move "
                    "UndistortImage ahead of the resize, crop, flip or rotation in the pipeline, "
                    "and load the images without the cover_size of LoadImagesFromFile."
                )

            # OpenCV expects (height, width, num_channels) contiguous arrays.
            image = images[index].permute(1, 2, 0).contiguous().numpy()
            height, width = image.shape[:2]
            camera_matrix = camera_intrinsics[index].numpy().astype(np.float64)
            distortion_coefficients = coefficients.numpy().astype(np.float64)

            new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                camera_matrix,
                distortion_coefficients,
                (width, height),
                self.alpha,
                (width, height),
            )
            image = cv2.undistort(
                image,
                camera_matrix,
                distortion_coefficients,
                newCameraMatrix=new_camera_matrix,
            )

            undistorted_images.append(torch.from_numpy(image).permute(2, 0, 1).to(images.dtype))
            augmented_camera_intrinsics[index] = torch.from_numpy(new_camera_matrix).to(
                augmented_camera_intrinsics.dtype
            )
            # Both matrices are pinhole, so the pixels of the raw calibration map onto the
            # pixels of the new one through the affine K_new @ inv(K_raw). Composed into
            # the augmentation matrices, the raw intrinsics undone with them lift a pixel
            # exactly as the new intrinsics do, so a consumer of that pair stays exact.
            pixel_affine = torch.from_numpy(new_camera_matrix @ np.linalg.inv(camera_matrix))
            image_augmentation_matrices[index] = identity.clone()
            image_augmentation_matrices[index, :2, :2] = pixel_affine[:2, :2].to(
                image_augmentation_matrices.dtype
            )
            image_augmentation_matrices[index, :2, 3] = pixel_affine[:2, 2].to(
                image_augmentation_matrices.dtype
            )
            undistorted_coefficients.append(torch.zeros(0, dtype=coefficients.dtype))

        # The resampling of the pixels is not a 2D affine, but the change of pinhole
        # calibration is, and that is what the augmentation matrices record. The projections
        # are rebuilt from the new intrinsics, and the coefficients are cleared so no later
        # projection distorts the points onto the now pinhole images.
        # model_copy does not validate what it is given, so the copy is validated explicitly.
        undistorted_camera_image_data = BaseImages.model_validate(
            camera_image_data.model_copy(
                update={
                    "images": torch.stack(undistorted_images, dim=0),
                    "distortion_coefficients": undistorted_coefficients,
                    "distortion_models": ["" for _ in camera_image_data.camera_names],
                    "augmented_camera_intrinsics": augmented_camera_intrinsics,
                    "image_augmentation_matrices": image_augmentation_matrices,
                    "lidar2images": compose_lidar2images(
                        augmented_camera_intrinsics, camera_image_data.lidar2cams
                    ),
                }
            )
        )
        return model_gt_sample._replace(camera_image_data=undistorted_camera_image_data)
