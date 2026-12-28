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

from jaxtyping import UInt8
import torch
from torchvision.io import ImageReadMode, decode_image

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.types.geometry import ImageChannel


class LoadImagesFromFile(BaseTransform):
    """Load the images of every camera of the sample together with their calibration.

    The cameras are stacked along the leading dimension in the order of the image samples. The
    images stay the uint8 they are decoded to, which keeps the transforms on the full-resolution
    images cheap. The models read float32 images, so :class:`ConvertImagesToFloat` has to run
    later in the pipeline.

    Required keys:
        - image_samples: one record per camera, with the image path and the calibration.

    Generated keys:
        - camera_image_data: BaseImages holding the stacked images and their calibration.
    """

    _required_keys = ["image_samples"]

    def __init__(
        self,
        color_type: ImageChannel = ImageChannel.RGB,
    ) -> None:
        """Initialize the LoadImagesFromFile transform.

        Args:
            color_type: Output color format, only rgb is supported now.
        """
        super().__init__(probability=None)
        self.color_type = color_type

    def load_image(self, image_path: str) -> UInt8[torch.Tensor, "num_channels height width"]:
        """Read one image from disk.

        Args:
            image_path: Path of the image file.

        Returns:
            The uint8 image in channel first layout.
        """
        # The channel orders are named after torchvision's read modes.
        read_mode = ImageReadMode[self.color_type.name]
        return decode_image(image_path, mode=read_mode)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Load the images of the sample and their calibration.

        Args:
            model_gt_sample: ModelGTSample instance containing `image_samples`.

        Returns:
            Updated ModelGTSample instance with loaded `camera_image_data`.

        Raises:
            ValueError: If the sample holds no image sample.
        """
        # This is checked in the _validate_required_keys()
        image_samples = model_gt_sample.image_samples  # type: ignore[reportOptionalIterable]
        if not image_samples:
            raise ValueError("No image samples found in the ModelGTSample.")

        camera_intrinsics = torch.stack([sample.camera_intrinsic for sample in image_samples])
        camera_image_data = BaseImages(
            images=torch.stack([self.load_image(sample.image_path) for sample in image_samples]),
            depth_maps=None,  # No depth is loaded from an image file
            timestamps=torch.tensor(
                [sample.timestamp for sample in image_samples], dtype=torch.float64
            ),
            camera_intrinsics=camera_intrinsics,
            camera_names=[sample.camera_name for sample in image_samples],
            lidar2images=torch.stack([sample.lidar2image for sample in image_samples]),
            lidar2cams=torch.stack([sample.lidar2cam for sample in image_samples]),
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
        return model_gt_sample._replace(camera_image_data=camera_image_data)


class ConvertImagesToFloat(BaseTransform):
    """Convert uint8 camera images to float32 images, in unit range by default.

    Required keys:
        - camera_image_data: the uint8 images of every camera.
    """

    _required_keys = ["camera_image_data"]

    def __init__(self, normalize_to_unit: bool = True) -> None:
        """Initialize the ConvertImagesToFloat transform.

        Args:
            normalize_to_unit: Whether to divide pixel values by ``255``.
        """
        super().__init__(probability=None)
        self.normalize_to_unit = normalize_to_unit

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Convert the images of every camera.

        Args:
            model_gt_sample: ModelGTSample instance containing uint8 `camera_image_data`.

        Returns:
            Updated ModelGTSample instance whose images are float32, in unit range when
            ``normalize_to_unit`` is set and in ``[0, 255]`` otherwise.

        Raises:
            ValueError: If the images are not uint8, as they may be in unit range already.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        images = camera_image_data.images
        if images.dtype != torch.uint8:
            raise ValueError(
                f"ConvertImagesToFloat converts uint8 images, got {images.dtype}. Run it "
                "once per pipeline, after LoadImagesFromFile."
            )
        images = images.to(torch.float32)
        if self.normalize_to_unit:
            images.div_(255.0)
        # model_copy does not validate what it is given, so the copy is validated explicitly.
        converted_camera_image_data = BaseImages.model_validate(
            camera_image_data.model_copy(update={"images": images})
        )
        return model_gt_sample._replace(camera_image_data=converted_camera_image_data)
