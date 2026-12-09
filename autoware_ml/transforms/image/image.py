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

"""Photometric image transforms to support ModelGTSample."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import cv2
from jaxtyping import Float32
import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.base import BaseTransform, random_source

# Hue is measured in degrees and the other channels in the unit range by the float HSV conversion
HUE_PERIOD_DEGREES = 360.0
CONTRAST_PIVOT = 0.5
# Slack around the unit range: an antialiased resize of white or black pixels rounds a float
# step past 1 or below 0, while images in [0, 255] leave it by far more.
UNIT_RANGE_TOLERANCE = 1e-3


class PhotometricDistortion(BaseTransform):
    """Apply random brightness, contrast, saturation and hue to every image.

    Operates on the camera images (num_cameras, 3, H, W) in unit range, as served by the
    loading transform. Every camera of the sample draws its own distortion.

    Required keys:
        - camera_image_data: (num_cameras, 3, H, W) float32 RGB images in [0, 1].

    Generated keys:
        - camera_image_data.images: the photometrically distorted images (when applied).
    """

    _required_keys = ["camera_image_data"]

    def __init__(
        self,
        probability: float | None = 0.5,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
        hue: float = 0.0,
    ) -> None:
        """Initialize the PhotometricDistortion transform.

        Args:
            probability: Probability of applying the transform, None to always run.
            brightness: Max brightness deviation in [0, 1].
            contrast: Max contrast deviation in [0, 1].
            saturation: Max saturation deviation in [0, 1].
            hue: Max hue deviation in [0, 0.5], as a fraction of the hue circle.
        """
        super().__init__(probability=probability)
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Distort the colors of every image of the sample.

        Args:
            model_gt_sample: ModelGTSample instance holding loaded images.

        Returns:
            Updated ModelGTSample instance with distorted images.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )

        distorted = torch.stack(
            [
                torch.from_numpy(
                    np.transpose(
                        self.distort(np.transpose(image.numpy(), (1, 2, 0))), (2, 0, 1)
                    ).copy()
                )
                for image in camera_image_data.images
            ]
        )
        return model_gt_sample._replace(
            camera_image_data=BaseImages.model_validate(
                camera_image_data.model_copy(update={"images": distorted})
            )
        )

    def distort(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Distort one RGB image in the unit range.

        Args:
            image: Image in (height, width, 3) layout with values in [0, 1].

        Returns:
            npt.NDArray[np.float32]: The distorted image.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        if self.brightness > 0:
            hsv[..., 2] *= np.random.uniform(1 - self.brightness, 1 + self.brightness)
        if self.saturation > 0:
            hsv[..., 1] *= np.random.uniform(1 - self.saturation, 1 + self.saturation)
        if self.contrast > 0:
            factor = np.random.uniform(1 - self.contrast, 1 + self.contrast)
            hsv[..., 2] = (hsv[..., 2] - CONTRAST_PIVOT) * factor + CONTRAST_PIVOT
        if self.hue > 0:
            hsv[..., 0] += np.random.uniform(-self.hue, self.hue) * HUE_PERIOD_DEGREES
            hsv[..., 0] = np.mod(hsv[..., 0], HUE_PERIOD_DEGREES)

        hsv[..., 1:] = np.clip(hsv[..., 1:], 0.0, 1.0)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class ColorJitterParameters(NamedTuple):
    """Color jitter parameters sampled for a single camera image.

    A factor is None when its adjustment is skipped.
    """

    brightness_factor: float | None
    contrast_factor: float | None
    saturation_factor: float | None
    hue_factor: float | None
    # Whether the contrast is adjusted before the saturation and the hue, or after them.
    contrast_before: bool
    # New order of the channels, None to keep them in place.
    channel_permutation: Sequence[int] | None


class ColorJitterWithChannelShuffle(BaseTransform):
    """Jitter the brightness, contrast, saturation and hue of every image and shuffle its channels.

    This is the ``RandomPhotometricDistort`` of torchvision, with its defaults, the
    photometric augmentation of SSD-style detector training. Its sampling is ported from
    torchvision v0.24.1,
    https://github.com/pytorch/vision/blob/v0.24.1/torchvision/transforms/v2/_color.py,
    Copyright (c) Soumith Chintala 2016, under the BSD 3-Clause License,
    https://github.com/pytorch/vision/blob/v0.24.1/LICENSE. RT-DETR trains with it
    (lyuwenyu/RT-DETR@df2a96c: rtdetrv2_pytorch/configs/rtdetrv2/include/dataloader.yml).

    Every adjustment, and the shuffle of the channels, is applied with
    ``operation_probability`` on its own, with a factor drawn from its range. The contrast is
    adjusted before the saturation and the hue or after them, with one chance in two. The
    adjustments are the functions of torchvision on the RGB image, so they blend with a black
    image, with the mean gray of the image and with its gray image, and shift the hue. The
    channel shuffle stays in this transform, as in torchvision, so one transform reproduces
    the draws of the official one in their order.

    It differs from :class:`PhotometricDistortion`, which scales the channels of the HSV image,
    contrasts about a fixed gray, applies every adjustment together and keeps the channel
    order. The factors are drawn from the global random state of NumPy, through
    ``random_source`` as the other transforms do, and every camera draws its own.

    The official pipeline adjusts uint8 PIL images with the kernels of PIL, which round the
    pixels and compute the hue on 8 bits. On the same parameters, over 20 T4 images and 500
    draws, its pixels differ from these by 0.0025 of the unit range on average, under one
    level of 8 bits, and by at most 0.016 without the hue adjustment and 0.06 with it.

    Required keys:
        - camera_image_data: (num_cameras, 3, H, W) float32 RGB images in [0, 1].

    Generated keys:
        - camera_image_data.images: the jittered images.
    """

    _required_keys = ["camera_image_data"]

    def __init__(
        self,
        brightness_range: Sequence[float] = (0.875, 1.125),
        contrast_range: Sequence[float] = (0.5, 1.5),
        saturation_range: Sequence[float] = (0.5, 1.5),
        hue_range: Sequence[float] = (-0.05, 0.05),
        operation_probability: float = 0.5,
    ) -> None:
        """Initialize the ColorJitterWithChannelShuffle transform.

        Args:
            brightness_range: Minimum and maximum brightness factor, 1 keeping the image.
            contrast_range: Minimum and maximum contrast factor, 1 keeping the image.
            saturation_range: Minimum and maximum saturation factor, 1 keeping the image.
            hue_range: Minimum and maximum hue shift, as a fraction of the hue circle within
                [-0.5, 0.5].
            operation_probability: Probability of every adjustment and of the channel shuffle,
                each drawn on its own, within [0, 1].

        Raises:
            ValueError: If a range is decreasing, a brightness, contrast or saturation factor
                can be negative, a hue shift leaves [-0.5, 0.5], or the probability leaves
                [0, 1]. torchvision checks none of them when built: it draws from a reversed
                range and fails only when it draws a negative factor or a hue shift past 0.5.
        """
        for name, (minimum, maximum), lowest, highest in (
            ("brightness_range", brightness_range, 0.0, float("inf")),
            ("contrast_range", contrast_range, 0.0, float("inf")),
            ("saturation_range", saturation_range, 0.0, float("inf")),
            ("hue_range", hue_range, -0.5, 0.5),
        ):
            if not lowest <= minimum <= maximum <= highest:
                raise ValueError(
                    f"{name} must be an increasing pair within [{lowest}, {highest}], "
                    f"got ({minimum}, {maximum})."
                )
        if not 0.0 <= operation_probability <= 1.0:
            raise ValueError(
                f"operation_probability must be within [0, 1], got {operation_probability}."
            )
        super().__init__(probability=None)
        self.brightness_range = tuple(brightness_range)
        self.contrast_range = tuple(contrast_range)
        self.saturation_range = tuple(saturation_range)
        self.hue_range = tuple(hue_range)
        self.operation_probability = operation_probability

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Jitter the colors of every image of the sample.

        Args:
            model_gt_sample: ModelGTSample instance holding loaded images.

        Returns:
            Updated ModelGTSample instance with the jittered images.

        Raises:
            ValueError: If the images are not finite or leave the unit range by more than
                ``UNIT_RANGE_TOLERANCE``, as images loaded without ``normalize_to_unit`` do.
                The adjustments would clamp them to [0, 1].
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        images = camera_image_data.images
        low, high = float(images.min()), float(images.max())
        finite = bool(torch.isfinite(images).all())
        if not finite or low < -UNIT_RANGE_TOLERANCE or high > 1.0 + UNIT_RANGE_TOLERANCE:
            raise ValueError(
                "ColorJitterWithChannelShuffle takes finite images in [0, 1], got values from "
                f"{low} to {high}, finite: {finite}. Images in [0, 255] come from loading "
                "without normalize_to_unit."
            )
        jittered = torch.stack(
            [
                self.apply_jitter(image, self.sample_parameters(image.shape[0], None))
                for image in camera_image_data.images
            ]
        )
        return model_gt_sample._replace(
            camera_image_data=BaseImages.model_validate(
                camera_image_data.model_copy(update={"images": jittered})
            )
        )

    def sample_parameters(
        self, num_channels: int, random_state: np.random.RandomState | None
    ) -> ColorJitterParameters:
        """Sample the color jitter of a single image.

        The draws follow the order of torchvision: whether to apply and the factor of the
        brightness, contrast, saturation and hue in turn, the contrast position, then the
        channel shuffle.

        Args:
            num_channels: Number of channels of the image.
            random_state: Random state to draw from, None for the global one of NumPy.

        Returns:
            The factors, the contrast position and the channel order of the image.
        """
        random = random_source(random_state)
        factors = [
            float(random.uniform(minimum, maximum))
            if random.rand() < self.operation_probability
            else None
            for minimum, maximum in (
                self.brightness_range,
                self.contrast_range,
                self.saturation_range,
                self.hue_range,
            )
        ]
        contrast_before = bool(random.rand() < 0.5)
        channel_permutation = (
            random.permutation(num_channels).tolist()
            if random.rand() < self.operation_probability
            else None
        )
        return ColorJitterParameters(
            brightness_factor=factors[0],
            contrast_factor=factors[1],
            saturation_factor=factors[2],
            hue_factor=factors[3],
            contrast_before=contrast_before,
            channel_permutation=channel_permutation,
        )

    @staticmethod
    def apply_jitter(
        image: Float32[Tensor, "num_channels height width"], parameters: ColorJitterParameters
    ) -> Float32[Tensor, "num_channels height width"]:
        """Apply the sampled color jitter to a single image.

        Args:
            image: RGB image in [0, 1].
            parameters: Color jitter sampled for this image.

        Returns:
            The jittered image.
        """
        if parameters.brightness_factor is not None:
            image = v2.functional.adjust_brightness(image, parameters.brightness_factor)
        if parameters.contrast_factor is not None and parameters.contrast_before:
            image = v2.functional.adjust_contrast(image, parameters.contrast_factor)
        if parameters.saturation_factor is not None:
            image = v2.functional.adjust_saturation(image, parameters.saturation_factor)
        if parameters.hue_factor is not None:
            image = v2.functional.adjust_hue(image, parameters.hue_factor)
        if parameters.contrast_factor is not None and not parameters.contrast_before:
            image = v2.functional.adjust_contrast(image, parameters.contrast_factor)
        if parameters.channel_permutation is not None:
            image = v2.functional.permute_channels(image, list(parameters.channel_permutation))
        return image
