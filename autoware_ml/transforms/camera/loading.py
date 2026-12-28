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

"""Camera loading transforms to support ModelGTSample."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
from jaxtyping import Float32, Float64
import torch
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.transforms.camera.resize import ImageSpaceTransform
from autoware_ml.types.geometry import ImageChannel


class LoadImagesFromFile(BaseTransform):
    """Load the images of every camera of the sample together with their calibration.

    The cameras are stacked along the leading dimension in the order of the image samples. The
    pixel values are served in unit range by default, which is the range the models and the
    camera-lidar fusion read.

    With ``cover_size`` an image larger than that size is downscaled to just cover it while it
    is still uint8, and its intrinsics and the 2D boxes the sample already carries follow as
    after any image-space transform.

    With ``target_intrinsics`` and ``target_image_size`` every camera is served in that one
    pinhole geometry: an image of that size with those intrinsics. The stored images of a
    database can be pinhole images that do not share their intrinsics: the projection matrix of
    the calibration file decides them when a scene is converted, and the vehicles of a platform
    do not have to agree on it. A camera whose intrinsics or image size differ is resampled
    into the target image, before any downscale, by the affine mapping its intrinsics onto the
    target ones, and its intrinsics and lidar2image become those of the target. The 2D boxes
    the sample already carries follow. The result is the raw image of the pipeline, so the
    transforms that have to run on the raw image still can.

    Required keys:
        - image_samples: one record per camera, with the image path and the calibration.

    Generated keys:
        - camera_image_data: BaseImages holding the stacked images and their calibration.
    """

    _required_keys = ["image_samples"]

    def __init__(
        self,
        color_type: ImageChannel = ImageChannel.RGB,
        normalize_to_unit: bool = True,
        cover_size: Sequence[int] | None = None,
        target_intrinsics: Sequence[Sequence[float]] | None = None,
        target_image_size: Sequence[int] | None = None,
    ) -> None:
        """Initialize the LoadImagesFromFile transform.

        Args:
            color_type: Output color format, only rgb is supported now.
            normalize_to_unit: Whether to divide pixel values by ``255``.
            cover_size: ``[height, width]`` the loaded images are downscaled to just cover,
                keeping their aspect ratio, or None to serve them at their stored resolution.
                An image no larger than it along a side is served as stored, never upscaled.
                It pairs with a resize whose factor is relative to the covering one, the single
                number form of ``resize_range`` in ``ResizeCropFlipRotImage``: an absolute range
                tuned for the stored resolution would shrink the image a second time. It cannot
                be combined with ``UndistortImage``: a distorted camera has to be undistorted
                before any resize, and no transform runs before the loader.
            target_intrinsics: 3x3 pinhole intrinsics, in pixels of an image of
                ``target_image_size``, every camera is served in, or None to serve every camera
                with its stored intrinsics. The pixels the target geometry sees and the stored
                image does not hold are black, and a box that falls there still counts as seen.
                The warp has no anti-aliasing filter, so a target that shrinks the stored image
                aliases. The stored images have to be undistorted already: ``UndistortImage``
                after the loader does not raise, it replaces the target intrinsics of a camera
                with distortion coefficients.
            target_image_size: ``[height, width]`` of the image the target intrinsics are
                written for, which every camera is served at before ``cover_size``. A camera
                stored at another size is resampled into it like one with other intrinsics.
                Set together with ``target_intrinsics``.

        Raises:
            ValueError: If ``cover_size`` or ``target_image_size`` is not a height and a width,
                both positive, ``target_intrinsics`` is not a 3x3 pinhole matrix without skew,
                or only one of ``target_intrinsics`` and ``target_image_size`` is set.
        """
        super().__init__(probability=None)
        self.color_type = color_type
        self.normalize_to_unit = normalize_to_unit
        if cover_size is not None and (len(cover_size) != 2 or min(cover_size) <= 0):
            raise ValueError(
                f"cover_size must be [height, width] of positive ints, got {cover_size}."
            )
        self.cover_size = tuple(cover_size) if cover_size is not None else None
        if (target_intrinsics is None) != (target_image_size is None):
            raise ValueError(
                "target_intrinsics and target_image_size describe one geometry and are set "
                f"together, got target_intrinsics={target_intrinsics} and "
                f"target_image_size={target_image_size}."
            )
        if target_image_size is not None and (
            len(target_image_size) != 2 or min(target_image_size) <= 0
        ):
            raise ValueError(
                "target_image_size must be [height, width] of positive ints, got "
                f"{target_image_size}."
            )
        self.target_image_size = tuple(target_image_size) if target_image_size is not None else None
        self.target_intrinsics: Float64[torch.Tensor, "3 3"] | None = None
        if target_intrinsics is not None:
            target = torch.as_tensor(target_intrinsics, dtype=torch.float64)
            pinhole = torch.zeros(3, 3, dtype=torch.float64)
            if target.shape == (3, 3):
                pinhole[0, 0], pinhole[1, 1], pinhole[2, 2] = target[0, 0], target[1, 1], 1.0
                pinhole[0, 2], pinhole[1, 2] = target[0, 2], target[1, 2]
            if (
                target.shape != (3, 3)
                or not torch.equal(target, pinhole)
                or not bool((torch.diagonal(target) > 0).all())
            ):
                raise ValueError(
                    "target_intrinsics must be a 3x3 pinhole matrix [[fx, 0, cx], [0, fy, cy], "
                    f"[0, 0, 1]], got {target_intrinsics}."
                )
            self.target_intrinsics = target

    def geometry_change(
        self, camera_intrinsic: Float32[torch.Tensor, "3 3"], height: int, width: int
    ) -> Float64[torch.Tensor, "3 3"] | None:
        """Affine that maps a pixel of a stored image onto the target geometry.

        Args:
            camera_intrinsic: 3x3 intrinsics of the stored image.
            height: Height of the stored image.
            width: Width of the stored image.

        Returns:
            The affine, the target intrinsics applied after the inverse of the stored ones, or
            None when no target is set or the camera has it already: the target image size and
            the target intrinsics to a hundredth of a pixel.
        """
        if self.target_intrinsics is None:
            return None
        source = camera_intrinsic.to(torch.float64)
        if (height, width) == self.target_image_size and torch.allclose(
            source, self.target_intrinsics, rtol=0.0, atol=1e-2
        ):
            return None
        return self.target_intrinsics @ torch.linalg.inv(source)

    def load_image(
        self, image_path: str, camera_intrinsic: Float32[torch.Tensor, "3 3"] | None = None
    ) -> tuple[
        Float32[torch.Tensor, "num_channels height width"],
        Float32[torch.Tensor, "3 3"],
        Float64[torch.Tensor, "3 3"] | None,
    ]:
        """Read one image from disk in the served geometry and at the served size.

        The image is resampled into the target geometry when one is set and the camera does not
        have it, then downscaled to cover ``cover_size`` when it is set.

        Args:
            image_path: Path of the image file.
            camera_intrinsic: 3x3 intrinsics of the stored image, which decide whether it is
                resampled into the target geometry, or None to keep it as stored.

        Returns:
            The image in channel first layout, in unit range when ``normalize_to_unit`` is set
            and in ``[0, 255]`` otherwise; the 3x3 affine mapping a pixel of the image in the
            served geometry onto the returned one, the identity unless ``cover_size`` downscaled
            it; and the affine of :meth:`geometry_change` the stored image was resampled by, or
            None when it was not.
        """
        # The channel orders are named after torchvision's read modes.
        read_mode = ImageReadMode[self.color_type.name]
        decoded_image = decode_image(image_path, mode=read_mode)
        height, width = decoded_image.shape[-2:]
        geometry_change = (
            self.geometry_change(camera_intrinsic, height, width)
            if camera_intrinsic is not None
            else None
        )
        if geometry_change is not None:
            # Before the downscale below, so that it averages the resampled pixels like the
            # stored ones. OpenCV reads (height, width, num_channels).
            height, width = self.target_image_size
            resampled = cv2.warpAffine(
                decoded_image.permute(1, 2, 0).contiguous().numpy(),
                geometry_change[:2].numpy(),
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            decoded_image = torch.from_numpy(resampled).permute(2, 0, 1)
        resized_height, resized_width = height, width
        # An image no larger than cover_size along a side would be upscaled, so it is left alone.
        if (
            self.cover_size is not None
            and self.cover_size[0] < height
            and self.cover_size[1] < width
        ):
            resized_height, resized_width = ImageSpaceTransform.covering_size(
                height, width, self.cover_size[0], self.cover_size[1]
            )
            decoded_image = v2.functional.resize(
                decoded_image, [resized_height, resized_width], antialias=True
            )
        image_transform = ImageSpaceTransform.image_scale_and_translation_matrix(
            scale_x=resized_width / width, scale_y=resized_height / height
        )
        image = decoded_image.to(torch.float32)
        if self.normalize_to_unit:
            image /= 255.0
        return image, image_transform, geometry_change

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Load the images of the sample and their calibration.

        Args:
            model_gt_sample: ModelGTSample instance containing `image_samples`.

        Returns:
            Updated ModelGTSample instance with loaded `camera_image_data`, and its 2D boxes,
            when it has some, moved along with a resampling and a downscale.

        Raises:
            ValueError: If the sample holds no image sample.
        """
        # This is checked in the _validate_required_keys()
        image_samples = model_gt_sample.image_samples  # type: ignore[reportOptionalIterable]
        if not image_samples:
            raise ValueError("No image samples found in the ModelGTSample.")

        loaded = [
            self.load_image(sample.image_path, sample.camera_intrinsic) for sample in image_samples
        ]
        images = torch.stack([image for image, _, _ in loaded])
        image_transforms = torch.stack([image_transform for _, image_transform, _ in loaded])
        geometry_changes = [geometry_change for _, _, geometry_change in loaded]

        camera_intrinsics = torch.stack([sample.camera_intrinsic for sample in image_samples])
        lidar2cams = torch.stack([sample.lidar2cam for sample in image_samples])
        lidar2images = torch.stack([sample.lidar2image for sample in image_samples])
        resampled = torch.tensor([change is not None for change in geometry_changes])
        if resampled.any():
            # The resampled image is the raw image from here on: its intrinsics are the target
            # ones. The cameras served as stored keep their stored lidar2image.
            camera_intrinsics[resampled] = self.target_intrinsics.to(camera_intrinsics.dtype)
            lidar2images[resampled] = compose_lidar2images(
                camera_intrinsics[resampled], lidar2cams[resampled]
            )
        camera_image_data = BaseImages(
            images=images,
            depth_maps=None,  # No depth is loaded from an image file
            timestamps=torch.tensor(
                [sample.timestamp for sample in image_samples], dtype=torch.float64
            ),
            camera_intrinsics=camera_intrinsics,
            camera_names=[sample.camera_name for sample in image_samples],
            lidar2images=lidar2images,
            lidar2cams=lidar2cams,
            distortion_models=[sample.distortion_model for sample in image_samples],
            distortion_coefficients=[sample.distortion_coefficients for sample in image_samples],
            # No image-space transform ran yet, so the augmented intrinsics are the raw
            # ones and the composed augmentation affine is the identity.
            augmented_camera_intrinsics=camera_intrinsics.clone(),
            image_augmentation_matrices=BaseImages.identity_image_augmentation_matrices(
                camera_intrinsics
            ),
            noises=None,  # Set once the misalignment augmentation has run
        )
        # Images served as stored keep the stored lidar2images instead of a recomposed one,
        # which differs by float32 round-off: the loader without cover_size and without a
        # camera to resample stays bit-identical.
        downscaled = not torch.equal(image_transforms, torch.eye(3).expand_as(image_transforms))
        if downscaled:
            camera_image_data = ImageSpaceTransform._apply_image_transform_to_camera_data(
                camera_image_data, images, image_transforms
            )
        detection2d_gt_sample = model_gt_sample.detection2d_gt_sample
        if detection2d_gt_sample is not None and (downscaled or bool(resampled.any())):
            # The 2D boxes are in pixels of the stored images: they follow the resampling and
            # then the downscale.
            bbox_transforms = torch.stack(
                [
                    image_transform
                    if geometry_change is None
                    else image_transform @ geometry_change.to(image_transform.dtype)
                    for image_transform, geometry_change in zip(image_transforms, geometry_changes)
                ]
            )
            height, width = images.shape[-2:]
            detection2d_gt_sample = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
                detection2d_gt_sample, bbox_transforms, height, width
            )
        return model_gt_sample._replace(
            camera_image_data=camera_image_data, detection2d_gt_sample=detection2d_gt_sample
        )
