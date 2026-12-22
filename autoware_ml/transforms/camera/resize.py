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

"""Camera image resizing, cropping, and padding transforms.

Every transform of this module only rewrites pixels: the cameras are not moved and the
scene is left untouched. The pixel remapping each one applies is a 2D affine, so it is
composed into `augmented_camera_intrinsics` while `camera_intrinsics` keeps holding the
raw calibration, and `lidar2images` is recomputed from the augmented intrinsics so a 3D
point keeps projecting onto the pixel it lands on in the transformed image.

The image-space transforms are expressed in the frame of the image they are given, hence
they have to be composed in the same order as the pipeline applies them. Their composition
is kept in `image_augmentation_matrices` as 4x4 homogeneous matrices, so the pixel
remapping the augmentation applied stays available to the models that have to undo it.

The transforms leave `depth_maps` alone, so they have to run before the points are projected
onto the images: a depth map projected onto the input image would not follow the pixels of
the transformed one. They reject camera image data that already carries depth maps.

The 2D boxes a sample already carries in `detection2d_gt_sample`, such as boxes annotated in
2D and loaded before the augmentation, follow the affine of their camera by the rule
`LoadAnnotations2DFromBoxes3D` projects with. For the axis-aligned transforms (resize, crop,
padding, flip) and boxes inside the image, a moved box is the box a projection after the
transform gives; a rotation or a shear makes it the box enclosing the moved corners, larger
than that projection, and a box clipped before the transform stays clipped.

The flip and the rotation take a pixel at its index: the flip maps ``x`` to ``W - 1 - x``
and the rotation turns about ``(W - 1) / 2``. The scaling maps ``x`` to ``x * s``, which keeps
a pixel edge on a pixel edge but moves a pixel center by ``(s - 1) / 2``. Boxes measured on
pixel edges, as COCO and torchvision measure them, therefore land one pixel left after a
flip and up to a pixel off after a rotation, as the projected boxes do, and stay exact under
the scaling. ``ZoomOutCropFlipResizeImage``, for 2D detection, flips on pixel edges instead,
see its docstring.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from functools import partial
from typing import NamedTuple

from jaxtyping import Bool, Float32
import numpy as np
import torch
from torch import Tensor
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_2d.base_bbox2d import BaseBBoxes2D, clip_bboxes_2d_to_image
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.transforms.base import BaseTransform, random_source
from autoware_ml.types.geometry import Box2DFieldIndex


class ImageSpaceTransform(BaseTransform):
    """Base class of the transforms that only remap the pixels of the camera images.

    It holds the image-space affine builders and the composition of an image-space affine into
    the camera image data and the 2D boxes of the sample, so every subclass only has to build
    the affine matching the pixel remapping it applies and pass it, with the remapped images,
    to :meth:`apply_image_transform_to_sample`, which moves both. A subclass that zero-fills
    pixels in one step and moves pixels into the image in a later one, as
    :class:`ResizeCropFlipRotImage` crops then rotates, clips the boxes after each step itself.
    """

    @staticmethod
    def _apply_image_transform_to_camera_data(
        camera_image_data: BaseImages,
        images: Float32[Tensor, "num_cameras num_channels height width"],
        image_transforms: Float32[Tensor, "num_cameras 3 3"],
    ) -> BaseImages:
        """Rebuild camera image data whose pixels were remapped by a 2D affine.

        Transforms call :meth:`apply_image_transform_to_sample`, which also moves the 2D boxes
        of the sample; this method alone leaves them behind.

        Args:
            camera_image_data: Camera image data holding the images before the transform.
            images: Transformed images replacing the ones held by `camera_image_data`.
            image_transforms: Per-camera 3x3 affine mapping a pixel of the input image onto
                its location in `images`.

        Returns:
            Camera image data holding the transformed images, the augmented intrinsics and
            the image augmentation matrices composed with `image_transforms`, and the
            matching `lidar2images`.

        Raises:
            ValueError: If `camera_image_data` already holds `depth_maps`. They are projected
                onto the input images and would not follow the pixel remapping, so the
                transform has to run before the points are projected onto the images.
        """
        if camera_image_data.depth_maps is not None:
            raise ValueError(
                "An image-space transform must run before the points are projected onto the "
                "images, but camera_image_data already holds depth_maps that would no longer "
                "match the transformed images. Move the resize, crop, flip, rotation or affine "
                "ahead of the camera-lidar projection in the pipeline."
            )

        image_transforms = image_transforms.to(camera_image_data.augmented_camera_intrinsics)
        augmented_camera_intrinsics = (
            image_transforms @ camera_image_data.augmented_camera_intrinsics
        )
        # The affines are expressed in the frame of the image they are given, so the new one
        # is composed on the left of the ones the earlier transforms already applied, after
        # being lifted into the 4x4 layout the stored matrices use.
        image_augmentation_matrices = (
            BaseImages.homogeneous_image_augmentation_matrices(image_transforms)
            @ camera_image_data.image_augmentation_matrices
        )

        # model_copy does not validate what it is given, so the copy is validated explicitly.
        return BaseImages.model_validate(
            camera_image_data.model_copy(
                update={
                    "images": images,
                    "lidar2images": compose_lidar2images(
                        augmented_camera_intrinsics, camera_image_data.lidar2cams
                    ),
                    "augmented_camera_intrinsics": augmented_camera_intrinsics,
                    "image_augmentation_matrices": image_augmentation_matrices,
                }
            )
        )

    @staticmethod
    def apply_image_transform_to_sample(
        model_gt_sample: ModelGTSample,
        camera_image_data: BaseImages,
        images: Float32[Tensor, "num_cameras num_channels height width"],
        image_transforms: Float32[Tensor, "num_cameras 3 3"],
    ) -> ModelGTSample:
        """Rebuild a sample whose camera pixels were remapped by a 2D affine.

        The camera image data is rebuilt by :meth:`_apply_image_transform_to_camera_data`, and
        the 2D boxes of the sample, when it has some, follow the same affine.

        Args:
            model_gt_sample: Sample holding the camera image data before the transform.
            camera_image_data: The camera image data of `model_gt_sample`, which the caller
                has already checked is set.
            images: Transformed images replacing the ones of the sample.
            image_transforms: Per-camera 3x3 affine mapping a pixel of the input image onto
                its location in `images`.

        Returns:
            The sample with the transformed camera image data and 2D boxes.
        """
        camera_image_data = ImageSpaceTransform._apply_image_transform_to_camera_data(
            camera_image_data, images, image_transforms
        )
        detection2d_gt_sample = model_gt_sample.detection2d_gt_sample
        if detection2d_gt_sample is not None:
            height, width = images.shape[-2:]
            detection2d_gt_sample = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
                detection2d_gt_sample, image_transforms, height, width
            )
        return model_gt_sample._replace(
            camera_image_data=camera_image_data, detection2d_gt_sample=detection2d_gt_sample
        )

    @staticmethod
    def apply_image_transform_to_bboxes_2d(
        detection2d_gt_sample: Detection2DGTSample,
        image_transforms: Float32[Tensor, "num_cameras 3 3"],
        height: int,
        width: int,
    ) -> Detection2DGTSample:
        """Move the 2D boxes of every camera by the affine of its pixels.

        The four corners of a box are mapped and their extent is clipped to the transformed
        image, so a rotated box becomes the box enclosing its corners. A box is kept when its
        clipped extent has a non-zero area, and its center is mapped and clamped into the
        image, as ``LoadAnnotations2DFromBoxes3D`` projects them.

        Args:
            detection2d_gt_sample: Boxes and labels of every camera, laid out by
                Box2DFieldIndex, in pixels of the input images.
            image_transforms: Per-camera 3x3 affine mapping a pixel of the input image onto
                the transformed image.
            height: Height of the transformed images.
            width: Width of the transformed images.

        Returns:
            The kept boxes of every camera in pixels of the transformed images, and their
            labels.

        Raises:
            ValueError: If the boxes describe another number of cameras than the affines.
        """
        if len(detection2d_gt_sample.gt_bboxes_2d) != len(image_transforms):
            raise ValueError(
                f"The 2D boxes describe {len(detection2d_gt_sample.gt_bboxes_2d)} cameras but "
                f"the image-space transform has {len(image_transforms)} affines."
            )
        size = torch.tensor([width, height], dtype=torch.float32)
        all_bboxes, all_labels = [], []
        for bboxes, labels, image_transform in zip(
            detection2d_gt_sample.gt_bboxes_2d,
            detection2d_gt_sample.gt_labels_2d,
            image_transforms,
            strict=True,
        ):
            affine = image_transform.to(bboxes)
            x_min, y_min = bboxes[:, Box2DFieldIndex.X_MIN], bboxes[:, Box2DFieldIndex.Y_MIN]
            x_max, y_max = bboxes[:, Box2DFieldIndex.X_MAX], bboxes[:, Box2DFieldIndex.Y_MAX]
            corners = torch.stack(
                [
                    torch.stack([x_min, y_min], dim=-1),
                    torch.stack([x_max, y_min], dim=-1),
                    torch.stack([x_min, y_max], dim=-1),
                    torch.stack([x_max, y_max], dim=-1),
                ],
                dim=1,
            )
            centers = bboxes[:, [Box2DFieldIndex.CENTER_X, Box2DFieldIndex.CENTER_Y]]
            mapped_corners = corners @ affine[:2, :2].T + affine[:2, 2]
            mapped_centers = centers @ affine[:2, :2].T + affine[:2, 2]
            mapped, keep = clip_bboxes_2d_to_image(
                mapped_corners.amin(dim=1), mapped_corners.amax(dim=1), mapped_centers, size
            )
            all_bboxes.append(mapped[keep])
            all_labels.append(labels[keep])
        return Detection2DGTSample(gt_bboxes_2d=all_bboxes, gt_labels_2d=all_labels)

    @staticmethod
    def image_scale_and_translation_matrix(
        scale_x: float, scale_y: float, translation_x: float = 0.0, translation_y: float = 0.0
    ) -> Float32[Tensor, "3 3"]:
        """Build the image-space affine scaling about the image origin, then translating.

        Args:
            scale_x: Scale factor along the image width.
            scale_y: Scale factor along the image height.
            translation_x: Pixel shift applied along the image width after scaling.
            translation_y: Pixel shift applied along the image height after scaling.

        Returns:
            3x3 affine mapping a pixel of the input image onto the transformed image.
        """
        return torch.tensor(
            [[scale_x, 0.0, translation_x], [0.0, scale_y, translation_y], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

    @staticmethod
    def image_horizontal_flip_matrix(width: int) -> Float32[Tensor, "3 3"]:
        """Build the image-space affine of a horizontal flip.

        Args:
            width: Width of the flipped image, whose pixel ``x`` maps onto ``width - 1 - x``.

        Returns:
            3x3 affine mapping a pixel of the input image onto the flipped image.
        """
        return torch.tensor(
            [[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32
        )

    @staticmethod
    def image_rotation_matrix(
        angle_degrees: float, height: int, width: int
    ) -> Float32[Tensor, "3 3"]:
        """Build the image-space affine of an in-plane rotation about the image center.

        Args:
            angle_degrees: Counter-clockwise rotation angle in degrees, following the
                convention of `torchvision.transforms.v2.functional.rotate`.
            height: Height of the rotated image.
            width: Width of the rotated image.

        Returns:
            3x3 affine mapping a pixel of the input image onto the rotated image.
        """
        angle_radians = np.deg2rad(angle_degrees)
        cosine, sine = float(np.cos(angle_radians)), float(np.sin(angle_radians))
        # The rotation is applied about the center of the pixel grid, which is where
        # torchvision centers it as well.
        center_x, center_y = (width - 1.0) / 2.0, (height - 1.0) / 2.0
        return torch.tensor(
            [
                [cosine, sine, center_x - cosine * center_x - sine * center_y],
                [-sine, cosine, center_y + sine * center_x - cosine * center_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )


class ImageAugmentationParameters(NamedTuple):
    """Resize, crop, flip, and rotation parameters sampled for a single camera image."""

    # Size in whole pixels the source image is resized to before it is cropped.
    resized_height: int
    resized_width: int
    # Top-left corner, in pixels of the resized image, of the crop box sized as the target.
    # The box may extend past the resized image, the pixels falling outside are zero-filled.
    crop_top: int
    crop_left: int
    # Whether the crop is flipped along the image width.
    horizontal_flip: bool
    # Counter-clockwise rotation angle in degrees applied about the image center.
    rotation: float


class CropAndScale(ImageSpaceTransform):
    """Randomly crop every camera image and scale the crop back to the source size.

    The crop box is sampled independently per camera, so the field of view kept differs
    from camera to camera. Only the pixels and the augmented intrinsics change, the images
    keep the size they had before the transform.
    """

    _required_keys = ["camera_image_data"]

    def __init__(self, probability: float = 0.5, crop_ratio: float = 0.8) -> None:
        """Initialize the CropAndScale transform.

        Args:
            probability: Probability of applying the transform, None to always run.
            crop_ratio: Minimum fraction of the image kept when cropping.
        """
        super().__init__(probability=probability)
        self.crop_ratio = crop_ratio

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Crop and scale every camera image and update its augmented intrinsics.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.

        Returns:
            Updated ModelGTSample instance with a cropped and scaled `camera_image_data` and its
            2D boxes, when it has some, moved along.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )

        images = camera_image_data.images
        height, width = images.shape[-2:]

        cropped_images = []
        image_transforms = []
        for image in images:
            crop_top, crop_left, crop_height, crop_width = self.sample_crop_box(height, width)
            cropped = v2.functional.crop(image, crop_top, crop_left, crop_height, crop_width)
            cropped_images.append(v2.functional.resize(cropped, [height, width], antialias=True))

            scale_x, scale_y = width / crop_width, height / crop_height
            image_transforms.append(
                self.image_scale_and_translation_matrix(
                    scale_x=scale_x,
                    scale_y=scale_y,
                    translation_x=-crop_left * scale_x,
                    translation_y=-crop_top * scale_y,
                )
            )

        return self.apply_image_transform_to_sample(
            model_gt_sample,
            camera_image_data,
            images=torch.stack(cropped_images, dim=0),
            image_transforms=torch.stack(image_transforms, dim=0),
        )

    def sample_crop_box(self, height: int, width: int) -> tuple[int, int, int, int]:
        """Sample a crop box keeping at least `crop_ratio` of the image.

        Args:
            height: Height of the image the crop box is sampled for.
            width: Width of the image the crop box is sampled for.

        Returns:
            Crop box as ``(crop_top, crop_left, crop_height, crop_width)``, in pixels.
        """
        # The crop center is jittered by at most half of the pixels the crop drops, so a
        # crop keeping `crop_ratio` of the image always stays inside the image.
        max_center_noise = (1.0 - self.crop_ratio) / 2.0
        center_noise_y = self._signed_random(0.0, max_center_noise)
        center_noise_x = self._signed_random(0.0, max_center_noise)
        center_y = height * (1.0 + center_noise_y) / 2.0
        center_x = width * (1.0 + center_noise_x) / 2.0

        max_noise = max(abs(center_noise_y), abs(center_noise_x))
        crop_scale = float(np.random.uniform(self.crop_ratio, 1.0 - max_noise))

        crop_top = max(0, int(center_y - height * crop_scale / 2.0))
        crop_bottom = min(height, int(center_y + height * crop_scale / 2.0))
        crop_left = max(0, int(center_x - width * crop_scale / 2.0))
        crop_right = min(width, int(center_x + width * crop_scale / 2.0))
        return crop_top, crop_left, crop_bottom - crop_top, crop_right - crop_left

    def _signed_random(self, min_value: float, max_value: float) -> float:
        """Draw a uniform value in ``[min_value, max_value]`` with a random sign.

        Args:
            min_value: Minimum absolute value of the drawn number.
            max_value: Maximum absolute value of the drawn number.

        Returns:
            The drawn value, negated with a probability of one half.
        """
        sign = 1.0 if np.random.random() < 0.5 else -1.0
        return sign * float(np.random.uniform(min_value, max_value))


class ResizeMultiviewImages(ImageSpaceTransform):
    """Resize every camera image to a fixed size and scale the intrinsics with it."""

    _required_keys = ["camera_image_data"]

    def __init__(self, target_size: Sequence[int]) -> None:
        """Initialize the ResizeMultiviewImages transform.

        Args:
            target_size: Output image size ``[height, width]``.
        """
        super().__init__(probability=None)
        self.target_size = tuple(target_size)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Resize every camera image and scale its augmented intrinsics accordingly.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.

        Returns:
            Updated ModelGTSample instance with a resized `camera_image_data` and its 2D boxes,
            when it has some, moved along.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )

        images = camera_image_data.images
        source_height, source_width = images.shape[-2:]
        target_height, target_width = self.target_size

        # The leading num_cameras dimension is broadcast over automatically, every camera
        # image of a sample shares the same size.
        resized_images = v2.functional.resize(images, [target_height, target_width], antialias=True)
        image_transform = self.image_scale_and_translation_matrix(
            scale_x=target_width / source_width, scale_y=target_height / source_height
        )

        return self.apply_image_transform_to_sample(
            model_gt_sample,
            camera_image_data,
            images=resized_images,
            image_transforms=image_transform.repeat(images.shape[0], 1, 1),
        )


class PadMultiViewImage(ImageSpaceTransform):
    """Pad every camera image to a fixed size or to a multiple of a size divisor.

    The images are padded at their bottom and right edges only, so the image origin, hence
    the intrinsics, is left untouched.
    """

    _required_keys = ["camera_image_data"]

    def __init__(
        self,
        size: Sequence[int] | None = None,
        size_divisor: int | None = None,
        pad_value: float = 0.0,
    ) -> None:
        """Initialize the PadMultiViewImage transform.

        Args:
            size: Fixed output size ``[height, width]``, exclusive with `size_divisor`.
            size_divisor: Divisor the image dimensions are rounded upward to, exclusive
                with `size`.
            pad_value: Constant value filling the padded pixels.

        Raises:
            ValueError: If none or both of `size` and `size_divisor` are given.
        """
        super().__init__(probability=None)
        self._resolve_padded_size: Callable[[int, int], tuple[int, int]]
        if size is not None and size_divisor is None:
            fixed_height, fixed_width = size
            self._resolve_padded_size = partial(self._fixed_size, fixed_height, fixed_width)
        elif size_divisor is not None and size is None:
            self._resolve_padded_size = partial(self._divisible_size, size_divisor)
        else:
            raise ValueError("Exactly one of size or size_divisor must be provided.")
        self.pad_value = pad_value

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Pad every camera image to the configured size.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.

        Returns:
            Updated ModelGTSample instance with a padded `camera_image_data` and its 2D boxes,
            when it has some, moved along.

        Raises:
            ValueError: If the images are larger than the size they are padded to.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )

        images = camera_image_data.images
        height, width = images.shape[-2:]
        target_height, target_width = self.resolve_padded_size(height, width)
        if target_height < height or target_width < width:
            raise ValueError(
                f"{self.__class__.__name__}: cannot pad images of size "
                f"({height}, {width}) to the smaller size ({target_height}, {target_width})."
            )

        padded_images = v2.functional.pad(
            images,
            padding=[0, 0, target_width - width, target_height - height],
            fill=self.pad_value,
        )

        # Padding the bottom and the right edges keeps every pixel where it was, hence the
        # intrinsics stay valid as they are.
        return self.apply_image_transform_to_sample(
            model_gt_sample,
            camera_image_data,
            images=padded_images,
            image_transforms=torch.eye(3, dtype=torch.float32).repeat(images.shape[0], 1, 1),
        )

    def resolve_padded_size(self, height: int, width: int) -> tuple[int, int]:
        """Resolve the size the images are padded to.

        Args:
            height: Height of the images before padding.
            width: Width of the images before padding.

        Returns:
            Padded image size as ``(height, width)``.
        """
        return self._resolve_padded_size(height, width)

    @staticmethod
    def _fixed_size(
        fixed_height: int, fixed_width: int, height: int, width: int
    ) -> tuple[int, int]:
        """Return the fixed size the images are padded to, whatever their size.

        Args:
            fixed_height: Height the images are padded to.
            fixed_width: Width the images are padded to.
            height: Height of the images before padding, unused.
            width: Width of the images before padding, unused.

        Returns:
            Padded image size as ``(height, width)``.
        """
        return fixed_height, fixed_width

    @staticmethod
    def _divisible_size(size_divisor: int, height: int, width: int) -> tuple[int, int]:
        """Round the image size upward to a multiple of the size divisor.

        Args:
            size_divisor: Divisor the image dimensions are rounded upward to.
            height: Height of the images before padding.
            width: Width of the images before padding.

        Returns:
            Padded image size as ``(height, width)``.
        """
        return (
            int(np.ceil(height / size_divisor) * size_divisor),
            int(np.ceil(width / size_divisor) * size_divisor),
        )


# TODO(KSeangTan): Replace the ``training`` flag with a deterministic class and a ``Random...``
# subclass that only overrides ``sample_augmentation``, as torchvision pairs ``CenterCrop`` with
# ``RandomCrop``, so the pipeline of every split names its class instead of passing a mode.
# CoverResizeCropFlipRotImage has a TODO of its own.
class ResizeCropFlipRotImage(ImageSpaceTransform):
    """Resize, crop, flip, and rotate every camera image to the target size.

    The source image is resized once, then a crop box sized as the target is cut out of it,
    so the pixels are never stretched a second time and the image transform describes the
    remapping exactly. During validation the sampling is replaced by the mean of every
    configured range, the crop is centered along the width, and neither flip nor rotation is
    applied, so the transform is deterministic.

    Two settings decide which images share a draw, and they are independent:

    - ``per_camera_augmentation`` decides it between the cameras of a frame. Every camera
      draws its own augmentation when it is set, and one draw is applied to all the cameras
      otherwise, as Sparse4D applies one augmentation to every camera.
    - The stream of a sample decides it between frames. A camera is augmented alike in every
      frame of a stream, see :meth:`transform_in_stream`, and outside a stream every frame
      draws again.

    With both, the camera at one position of the camera order has a draw of its own over the
    stream, so the camera order has to be the same in every frame of a stream.
    """

    _required_keys = ["camera_image_data"]
    stream_consistent = True

    def __init__(
        self,
        target_size: Sequence[int],
        resize_range: Sequence[float] | float,
        bottom_crop_ratio_range: Sequence[float],
        training: bool,
        random_horizontal_flip: bool = False,
        rotation_range: Sequence[float] | None = None,
        per_camera_augmentation: bool = True,
    ) -> None:
        """Initialize the ResizeCropFlipRotImage transform.

        Args:
            target_size: Output image size ``[height, width]``.
            resize_range: Minimum and maximum resize factors. A single number is read as a
                tolerance around the factor covering `target_size` with the source image.
            bottom_crop_ratio_range: Minimum and maximum fraction of the resized image
                height dropped at its bottom, where the ego vehicle appears. The crop box is
                lifted by that amount and zero-filled above the top of the resized image.
            training: Whether to sample stochastic augmentation parameters.
            random_horizontal_flip: Whether the images can be flipped along their width.
            rotation_range: Minimum and maximum in-plane rotation in degrees, None to
                never rotate.
            per_camera_augmentation: Whether every camera of a frame draws its own
                augmentation, False to apply one draw to all the cameras of a frame. It holds
                inside a stream and outside of one.
        """
        super().__init__(probability=None)
        self.per_camera_augmentation: bool = per_camera_augmentation
        self.target_size = tuple(target_size)
        self.resize_range = resize_range
        self.bottom_crop_ratio_range = bottom_crop_ratio_range
        self.training = training
        self.random_horizontal_flip = random_horizontal_flip
        self.rotation_range = tuple(rotation_range) if rotation_range is not None else (0.0, 0.0)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Augment every camera image and update its augmented intrinsics.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.

        Returns:
            Updated ModelGTSample instance with an augmented `camera_image_data` and its 2D
            boxes, when it has some, moved along.
        """
        return self._draw_and_augment(model_gt_sample, None)

    def transform_in_stream(
        self, model_gt_sample: ModelGTSample, random_state: np.random.RandomState
    ) -> ModelGTSample:
        """Augment every camera image by the augmentation of the stream of the sample.

        The cameras draw one after another from the random state of the stream, so the camera
        at one position of the camera order gets the same draw in every frame.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.
            random_state: Random state seeded by the stream, the same for every frame of it.

        Returns:
            Updated ModelGTSample instance with an augmented `camera_image_data` and its 2D
            boxes, when it has some, moved along.
        """
        return self._draw_and_augment(model_gt_sample, random_state)

    def _draw_and_augment(
        self, model_gt_sample: ModelGTSample, random_state: np.random.RandomState | None
    ) -> ModelGTSample:
        """Draw the augmentation of every camera of a sample and apply it.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data`.
            random_state: Random state to draw from, the one of a stream or None for the
                global one of NumPy.

        Returns:
            Updated ModelGTSample instance with an augmented `camera_image_data` and its 2D
            boxes, when it has some, moved along.
        """
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        parameters = self.sample_camera_parameters(camera_image_data, random_state)
        images, image_transforms = self._augment_images(camera_image_data, parameters)
        # TODO: with a rotation, the 3D boxes and points projected after this transform still
        # land in the zero-filled corners, since only the composed affine is kept. Keep a mask
        # of the valid pixels in the camera image data and filter the projections with it.
        detection2d_gt_sample = model_gt_sample.detection2d_gt_sample
        if detection2d_gt_sample is not None:
            # The crop zero-fills what it drops before the rotation turns it back into the
            # image, so the boxes are clipped after the crop and flip, then again after the
            # rotation, while the camera keeps the single composed affine.
            source_height, source_width = camera_image_data.images.shape[-2:]
            target_height, target_width = self.target_size
            crop_and_flip_transforms = torch.stack(
                [
                    self._crop_and_flip_transform(source_height, source_width, camera_parameters)
                    for camera_parameters in parameters
                ]
            )
            rotation_transforms = torch.stack(
                [self._rotation_transform(camera_parameters) for camera_parameters in parameters]
            )
            detection2d_gt_sample = self.apply_image_transform_to_bboxes_2d(
                detection2d_gt_sample, crop_and_flip_transforms, target_height, target_width
            )
            detection2d_gt_sample = self.apply_image_transform_to_bboxes_2d(
                detection2d_gt_sample, rotation_transforms, target_height, target_width
            )
        camera_image_data = self._apply_image_transform_to_camera_data(
            camera_image_data, images, image_transforms
        )
        return model_gt_sample._replace(
            camera_image_data=camera_image_data, detection2d_gt_sample=detection2d_gt_sample
        )

    def sample_camera_parameters(
        self, camera_image_data: BaseImages, random_state: np.random.RandomState | None = None
    ) -> Sequence[ImageAugmentationParameters]:
        """Sample the augmentation of every camera of a sample: one each, or one for them all.

        Args:
            camera_image_data: Camera image data holding the images before the augmentation.
            random_state: Random state to draw from, the one of a stream or None for the
                global one of NumPy.

        Returns:
            The augmentation of every camera of the sample, in camera order.
        """
        images = camera_image_data.images
        source_height, source_width = images.shape[-2:]
        if self.per_camera_augmentation:
            return [
                self.sample_augmentation(source_height, source_width, random_state) for _ in images
            ]
        # The images of a sample share one size, so one augmentation fits every camera
        shared_parameters = self.sample_augmentation(source_height, source_width, random_state)
        return [shared_parameters for _ in images]

    def _augment_images(
        self, camera_image_data: BaseImages, parameters: Sequence[ImageAugmentationParameters]
    ) -> tuple[
        Float32[Tensor, "num_cameras num_channels height width"], Float32[Tensor, "num_cameras 3 3"]
    ]:
        """Augment every camera image by its given augmentation.

        Args:
            camera_image_data: Camera image data holding the images before the augmentation.
            parameters: Augmentation of every camera image, in camera order.

        Returns:
            The augmented images and the affine of every camera.
        """
        augmented_images = []
        image_transforms = []
        for image, camera_parameters in zip(camera_image_data.images, parameters, strict=True):
            augmented_image, image_transform = self.apply_augmentation(image, camera_parameters)
            augmented_images.append(augmented_image)
            image_transforms.append(image_transform)
        return torch.stack(augmented_images, dim=0), torch.stack(image_transforms, dim=0)

    def sample_augmentation(
        self,
        source_height: int,
        source_width: int,
        random_state: np.random.RandomState | None = None,
    ) -> ImageAugmentationParameters:
        """Sample the augmentation applied to a single camera image.

        The resize, the bottom crop, the flip, the rotation and the crop position are drawn
        in this order. Validation draws nothing and takes the middle of every range.

        Args:
            source_height: Height of the image before the augmentation.
            source_width: Width of the image before the augmentation.
            random_state: Random state to draw from, the one of a stream or None for the
                global one of NumPy.

        Returns:
            Resized size, crop box, flip, and rotation applied to the image.
        """
        random = random_source(random_state)
        target_height, target_width = self.target_size

        if isinstance(self.resize_range, (int, float)):
            # A single number is a tolerance around the factor covering the target size.
            # The covering factor (max, not min) is used so the resized image spans the
            # crop box: a smaller factor would leave zero-filled bands in the crop.
            covering_resize = max(target_height / source_height, target_width / source_width)
            resize_range = (
                covering_resize - self.resize_range,
                covering_resize + self.resize_range,
            )
        else:
            resize_range = (self.resize_range[0], self.resize_range[1])

        if self.training:
            resize = float(random.uniform(resize_range[0], resize_range[1]))
            bottom_crop_ratio = float(
                random.uniform(self.bottom_crop_ratio_range[0], self.bottom_crop_ratio_range[1])
            )
            horizontal_flip = self.random_horizontal_flip and bool(random.randint(2))
            rotation = float(random.uniform(self.rotation_range[0], self.rotation_range[1]))
        else:
            resize = float(np.mean(resize_range))
            bottom_crop_ratio = float(np.mean(self.bottom_crop_ratio_range))
            horizontal_flip = False
            rotation = 0.0

        # The resized size is rounded to whole pixels, the image transform is then derived
        # from it rather than from `resize` so it holds the scale actually applied.
        resized_height = int(round(source_height * resize))
        resized_width = int(round(source_width * resize))
        # The bottom edge of the crop box sits `bottom_crop_ratio` of the resized height
        # above the bottom of the resized image, dropping the ego vehicle and keeping the
        # road. Along the width the box is placed at random in training, centered otherwise.
        crop_top = int((1.0 - bottom_crop_ratio) * resized_height) - target_height
        max_crop_left = max(0, resized_width - target_width)
        crop_left = int(random.uniform(0, max_crop_left)) if self.training else max_crop_left // 2
        return ImageAugmentationParameters(
            resized_height=resized_height,
            resized_width=resized_width,
            crop_top=crop_top,
            crop_left=crop_left,
            horizontal_flip=horizontal_flip,
            rotation=rotation,
        )

    def apply_augmentation(
        self,
        image: Float32[Tensor, "num_channels height width"],
        parameters: ImageAugmentationParameters,
    ) -> tuple[Float32[Tensor, "num_channels height width"], Float32[Tensor, "3 3"]]:
        """Apply the sampled augmentation to a single camera image.

        Args:
            image: Single camera image the augmentation is applied to.
            parameters: Augmentation sampled for this image.

        Returns:
            The augmented image, sized as `target_size`, and the 3x3 affine mapping a pixel
            of the input image onto the augmented image.
        """
        source_height, source_width = image.shape[-2:]
        target_height, target_width = self.target_size

        resized = v2.functional.resize(
            image, [parameters.resized_height, parameters.resized_width], antialias=True
        )
        # Pixels of the crop box falling outside of the resized image are filled with zeros,
        # so the crop always has the target size without a second resize.
        augmented = v2.functional.crop(
            resized, parameters.crop_top, parameters.crop_left, target_height, target_width
        )
        if parameters.horizontal_flip:
            augmented = v2.functional.horizontal_flip(augmented)
        if abs(parameters.rotation) > 1e-6:
            augmented = v2.functional.rotate(
                augmented, parameters.rotation, interpolation=v2.InterpolationMode.BILINEAR
            )

        image_transform = self._rotation_transform(parameters) @ self._crop_and_flip_transform(
            source_height, source_width, parameters
        )
        return augmented.to(image.dtype), image_transform

    def _crop_and_flip_transform(
        self, source_height: int, source_width: int, parameters: ImageAugmentationParameters
    ) -> Float32[Tensor, "3 3"]:
        """Build the affine of the resize, the crop and the flip of a camera image.

        Args:
            source_height: Height of the image before the augmentation.
            source_width: Width of the image before the augmentation.
            parameters: Augmentation sampled for this image.

        Returns:
            3x3 affine mapping a pixel of the input image onto the cropped and flipped image.
        """
        # Scale the source image onto the resized one, then shift the crop box onto the
        # image origin. The scale is the one of the whole-pixel resized size.
        image_transform = self.image_scale_and_translation_matrix(
            scale_x=parameters.resized_width / source_width,
            scale_y=parameters.resized_height / source_height,
            translation_x=-parameters.crop_left,
            translation_y=-parameters.crop_top,
        )
        if parameters.horizontal_flip:
            image_transform = (
                self.image_horizontal_flip_matrix(self.target_size[1]) @ image_transform
            )
        return image_transform

    def _rotation_transform(
        self, parameters: ImageAugmentationParameters
    ) -> Float32[Tensor, "3 3"]:
        """Build the affine of the rotation of a cropped and flipped camera image.

        Args:
            parameters: Augmentation sampled for this image.

        Returns:
            3x3 affine of the rotation about the center of the target image, the identity
            when the image is not rotated.
        """
        if abs(parameters.rotation) <= 1e-6:
            return torch.eye(3, dtype=torch.float32)
        target_height, target_width = self.target_size
        return self.image_rotation_matrix(parameters.rotation, target_height, target_width)


class ValidationVerticalCropPosition(StrEnum):
    """Part of the resized image the crop keeps along the height in validation.

    Attributes:
        CENTER: The middle of the resized image, as many rows dropped above as below.
        TOP: The top of the resized image, every dropped row at its bottom.
        BOTTOM: The bottom of the resized image, every dropped row at its top.
    """

    CENTER = "center"
    TOP = "top"
    BOTTOM = "bottom"


class ValidationHorizontalCropPosition(StrEnum):
    """Part of the resized image the crop keeps along the width in validation.

    Attributes:
        CENTER: The middle of the resized image, as many columns dropped left as right.
        LEFT: The left of the resized image, every dropped column at its right.
        RIGHT: The right of the resized image, every dropped column at its left.
    """

    CENTER = "center"
    LEFT = "left"
    RIGHT = "right"


# TODO(KSeangTan): Split this class into pipeline steps instead of subclassing
# ResizeCropFlipRotImage, since the cover resize draws nothing:
#
# - ``CoverResize(target_size)`` in the pipeline of every split.
# - ``RandomCrop(target_size)`` in training and ``Crop(target_size, vertical_position,
#   horizontal_position)`` in validation and test.
# - ``RandomHorizontalFlipImage(probability)`` then ``RandomRotateImage(rotation_range)`` after
#   the crop, in training only. Validation and test list neither.
class CoverResizeCropFlipRotImage(ResizeCropFlipRotImage):
    """Resize every camera image to just cover the target size, then crop, flip, and rotate.

    The resize is not drawn: it is the smallest one, keeping the aspect ratio, whose image
    spans the target size, so one side of the resized image is as long as the target and the
    other is at least as long. The crop box sized as the target therefore always lies inside
    the resized image and no border is zero-filled by the crop. It is placed at random in
    training. In validation, where neither flip nor rotation is applied, it keeps the center,
    the top or the bottom of the resized image along the height and the center, the left or
    the right along the width, as `validation_vertical_crop_position` and
    `validation_horizontal_crop_position` ask.

    The cameras and the frames sharing a draw are decided as in
    :class:`ResizeCropFlipRotImage`.
    """

    def __init__(
        self,
        target_size: Sequence[int],
        training: bool,
        validation_vertical_crop_position: ValidationVerticalCropPosition,
        validation_horizontal_crop_position: ValidationHorizontalCropPosition,
        random_horizontal_flip: bool = False,
        rotation_range: Sequence[float] | None = None,
        per_camera_augmentation: bool = True,
    ) -> None:
        """Initialize the CoverResizeCropFlipRotImage transform.

        Args:
            target_size: Output image size ``[height, width]``.
            training: Whether to sample stochastic augmentation parameters.
            validation_vertical_crop_position: Part of the resized image the crop keeps
                along the height in validation. Training ignores it.
            validation_horizontal_crop_position: Part of the resized image the crop keeps
                along the width in validation. Training ignores it.
            random_horizontal_flip: Whether the images can be flipped along their width.
            rotation_range: Minimum and maximum in-plane rotation in degrees, None to
                never rotate.
            per_camera_augmentation: Whether every camera of a frame draws its own
                augmentation, False to apply one draw to all the cameras of a frame. It holds
                inside a stream and outside of one.

        Raises:
            TypeError: If a crop position is not a member of its enum. A plain string is
                rejected too, so a config has to build the member.
        """
        if not isinstance(validation_vertical_crop_position, ValidationVerticalCropPosition):
            raise TypeError(
                "validation_vertical_crop_position must be a ValidationVerticalCropPosition, "
                f"got {validation_vertical_crop_position!r}."
            )
        if not isinstance(validation_horizontal_crop_position, ValidationHorizontalCropPosition):
            raise TypeError(
                "validation_horizontal_crop_position must be a "
                f"ValidationHorizontalCropPosition, got {validation_horizontal_crop_position!r}."
            )
        # `resize_range` and `bottom_crop_ratio_range` are not read by this class, which
        # overrides `sample_augmentation` in full. The TODO above the class removes them.
        super().__init__(
            target_size=target_size,
            resize_range=0.0,
            bottom_crop_ratio_range=(0.0, 0.0),
            training=training,
            random_horizontal_flip=random_horizontal_flip,
            rotation_range=rotation_range,
            per_camera_augmentation=per_camera_augmentation,
        )
        self.validation_vertical_crop_position = validation_vertical_crop_position
        self.validation_horizontal_crop_position = validation_horizontal_crop_position

    def sample_augmentation(
        self,
        source_height: int,
        source_width: int,
        random_state: np.random.RandomState | None = None,
    ) -> ImageAugmentationParameters:
        """Sample the augmentation applied to a single camera image.

        The flip, the rotation and the crop position along the height then the width are
        drawn in this order. Validation draws nothing: it places the crop along the height
        and the width as `validation_vertical_crop_position` and
        `validation_horizontal_crop_position` ask.

        Args:
            source_height: Height of the image before the augmentation.
            source_width: Width of the image before the augmentation.
            random_state: Random state to draw from, the one of a stream or None for the
                global one of NumPy.

        Returns:
            Resized size, crop box, flip, and rotation applied to the image.
        """
        random = random_source(random_state)
        target_height, target_width = self.target_size

        # The side asking for the larger resize is set to the target and the other one is
        # rounded upward, in whole numbers so no float error adds or drops a pixel.
        if target_width * source_height >= target_height * source_width:
            resized_width = target_width
            resized_height = -(-source_height * target_width // source_width)
        else:
            resized_height = target_height
            resized_width = -(-source_width * target_height // source_height)

        max_crop_top = resized_height - target_height
        max_crop_left = resized_width - target_width
        if self.training:
            horizontal_flip = self.random_horizontal_flip and bool(random.randint(2))
            rotation = float(random.uniform(self.rotation_range[0], self.rotation_range[1]))
            crop_top = int(random.randint(0, max_crop_top + 1))
            crop_left = int(random.randint(0, max_crop_left + 1))
        else:
            horizontal_flip = False
            rotation = 0.0
            if self.validation_vertical_crop_position is ValidationVerticalCropPosition.TOP:
                crop_top = 0
            elif self.validation_vertical_crop_position is ValidationVerticalCropPosition.BOTTOM:
                crop_top = max_crop_top
            else:
                crop_top = max_crop_top // 2
            if self.validation_horizontal_crop_position is ValidationHorizontalCropPosition.LEFT:
                crop_left = 0
            elif self.validation_horizontal_crop_position is ValidationHorizontalCropPosition.RIGHT:
                crop_left = max_crop_left
            else:
                crop_left = max_crop_left // 2

        return ImageAugmentationParameters(
            resized_height=resized_height,
            resized_width=resized_width,
            crop_top=crop_top,
            crop_left=crop_left,
            horizontal_flip=horizontal_flip,
            rotation=rotation,
        )


class ZoomOutCropParameters(NamedTuple):
    """Zoom-out, crop and flip parameters sampled for a single camera image."""

    # Size of the zoomed-out canvas and the top-left corner of the image on it, in pixels.
    # Without a zoom-out the canvas is the image itself.
    canvas_height: int
    canvas_width: int
    image_top: int
    image_left: int
    # Crop box on the canvas, in pixels, the whole canvas without a crop.
    crop_top: int
    crop_left: int
    crop_height: int
    crop_width: int
    # Whether the crop is flipped along the image width.
    horizontal_flip: bool


class ZoomOutCropFlipResizeImage(ImageSpaceTransform):
    """Zoom out, crop around the 2D boxes, flip and stretch every camera image to a fixed size.

    These are the ``RandomZoomOut``, ``RandomIoUCrop``, ``RandomHorizontalFlip`` and
    ``Resize`` of torchvision applied in that order, with their parameters and their
    sampling, the geometric augmentation of SSD-style detector training. The sampling is
    ported from torchvision v0.24.1,
    https://github.com/pytorch/vision/blob/v0.24.1/torchvision/transforms/v2/_geometry.py,
    Copyright (c) Soumith Chintala 2016, under the BSD 3-Clause License,
    https://github.com/pytorch/vision/blob/v0.24.1/LICENSE. RT-DETR trains with this
    pipeline (lyuwenyu/RT-DETR@df2a96c:
    rtdetrv2_pytorch/configs/rtdetrv2/include/dataloader.yml).

    - The zoom-out places the image at a random position on a zero canvas whose sides are a
      random factor of the image sides.
    - The crop first picks a minimum IoU among ``crop_min_iou_options``, and leaves the canvas
      whole when it picks 1 or more. Otherwise it draws up to ``crop_trials`` crop boxes, each
      a random fraction of the canvas sides with an aspect ratio in range. It keeps the first
      one that holds the middle of a box and overlaps one of the boxes whose middle it holds
      by that IoU. Once the trials run out it picks another minimum IoU. The boxes whose
      middle is outside the crop box are dropped.
    - The crop is stretched to ``target_size``, its aspect ratio is not kept.

    Every camera draws its own augmentation. The four steps are composed into one affine and
    the pixels are interpolated once: only the part of the image inside the crop box is
    resized, as torchvision resizes, and pasted onto a zero image, so the zoomed-out canvas,
    up to 16 times the image area, is never built. The pasted image spans whole output
    pixels, and the affine holds the scale of that whole-pixel extent. When the crop box
    holds part of the zero padding, the extent is rounded from where the edges of the image
    land, so the image and its boxes are shifted and scaled by up to half an output pixel from
    the resize of the crop of the canvas, which also blends the padding into the pixels next
    to the edge of the image. A crop box inside the image gives the same pixels as that
    resize.

    The middle of a box, which decides whether the crop keeps it, is the middle of its
    extent, as torchvision takes it, not its ``CENTER_X`` and ``CENTER_Y`` fields. The boxes
    move by the rule of :meth:`ImageSpaceTransform.apply_image_transform_to_bboxes_2d`.

    The flip maps ``x`` to ``W - x``, on pixel edges as torchvision flips, instead of the
    ``W - 1 - x`` of the other image-space transforms, which take a pixel at its index. The 2D
    boxes this transform serves are measured on pixel edges, and with ``W - 1 - x`` every
    flipped box would land one pixel left, a bias the detector would learn. The augmented
    intrinsics of a flipped camera therefore put the principal point one pixel right of the
    pixel-index convention, so the transform is for 2D detection only, not for the camera 3D
    models that project through them.

    Unlike the official pipeline the boxes below one pixel on the crop are not dropped before
    the resize: ``BBoxes2DMinSizeFilter`` drops them once, after this transform. A photometric
    augmentation goes before this transform, as in the official pipeline, so the zero padding
    stays zero.

    Without boxes the crop is skipped at once, as the official sampling does after drawing
    until it picks the option of no crop. The transform is for training: evaluation stretches
    the images with ``ResizeMultiviewImages`` alone. RT-DETR also stops the zoom-out and the
    crop for its last epochs (``stop_epoch`` of its data loader policy) and keeps the flip and
    the resize. Here that is a pipeline with both of their probabilities at 0.

    It draws from the global random state of NumPy, through ``random_source`` as the other
    transforms do. As the number of draws of the crop depends on the boxes, it cannot augment
    every frame of a stream alike.
    """

    _required_keys = ["camera_image_data", "detection2d_gt_sample"]

    def __init__(
        self,
        target_size: Sequence[int],
        zoom_out_probability: float,
        crop_probability: float,
        horizontal_flip_probability: float,
        zoom_out_side_range: Sequence[float] = (1.0, 4.0),
        crop_scale_range: Sequence[float] = (0.3, 1.0),
        crop_aspect_ratio_range: Sequence[float] = (0.5, 2.0),
        crop_min_iou_options: Sequence[float] = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0),
        crop_trials: int = 40,
    ) -> None:
        """Initialize the ZoomOutCropFlipResizeImage transform.

        The probabilities have no default. RT-DETR trains with 0.5, 0.8 and 0.5. The ranges,
        options and trials default to those of torchvision, which RT-DETR keeps.

        Args:
            target_size: Output image size ``[height, width]``.
            zoom_out_probability: Probability of the zoom-out.
            crop_probability: Probability of the crop, which may still pick no crop.
            horizontal_flip_probability: Probability of the horizontal flip.
            zoom_out_side_range: Minimum and maximum ratio of the canvas sides to the image
                sides, the minimum at least 1 and at most the maximum.
            crop_scale_range: Minimum and maximum fraction of a canvas side a crop box side
                takes, drawn for each side, within (0, 1].
            crop_aspect_ratio_range: Minimum and maximum width over height of a crop box,
                above 0.
            crop_min_iou_options: Minimum IoUs the crop picks from. A value of 1 or more
                means no crop. One such value is required: without it, a sample whose boxes
                no crop box fits keeps the sampling drawing forever, which torchvision allows.
            crop_trials: Number of crop boxes drawn for one minimum IoU.

        Raises:
            ValueError: If the side range of the zoom-out is below 1, the scale range of the
                crop leaves (0, 1], its aspect ratio range is not above 0, any of the three is
                decreasing, or no minimum IoU of the crop is 1 or more. torchvision checks
                only the side range.
        """
        if not 1.0 <= zoom_out_side_range[0] <= zoom_out_side_range[1]:
            raise ValueError(
                "zoom_out_side_range must hold a minimum of at least 1 and a maximum of at "
                f"least the minimum, got {tuple(zoom_out_side_range)}."
            )
        if not 0.0 < crop_scale_range[0] <= crop_scale_range[1] <= 1.0:
            raise ValueError(
                "crop_scale_range must be an increasing pair within (0, 1], got "
                f"{tuple(crop_scale_range)}."
            )
        if not 0.0 < crop_aspect_ratio_range[0] <= crop_aspect_ratio_range[1]:
            raise ValueError(
                "crop_aspect_ratio_range must be an increasing pair above 0, got "
                f"{tuple(crop_aspect_ratio_range)}."
            )
        if max(crop_min_iou_options) < 1.0:
            raise ValueError(
                "crop_min_iou_options must hold a value of 1 or more, the option of no crop, "
                "or a sample no crop box fits is drawn forever. Got "
                f"{tuple(crop_min_iou_options)}."
            )
        super().__init__(probability=None)
        self.target_size = tuple(target_size)
        self.zoom_out_probability = zoom_out_probability
        self.zoom_out_side_range = tuple(zoom_out_side_range)
        self.crop_probability = crop_probability
        self.crop_scale_range = tuple(crop_scale_range)
        self.crop_aspect_ratio_range = tuple(crop_aspect_ratio_range)
        self.crop_min_iou_options = tuple(crop_min_iou_options)
        self.crop_trials = crop_trials
        self.horizontal_flip_probability = horizontal_flip_probability

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Augment every camera image, its augmented intrinsics and its 2D boxes.

        Args:
            model_gt_sample: ModelGTSample instance containing `camera_image_data` and
                `detection2d_gt_sample`.

        Returns:
            Updated ModelGTSample instance with the augmented images and the boxes the crops
            keep, moved onto the augmented images.
        """
        # These are checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        detection2d_gt_sample: Detection2DGTSample = (
            model_gt_sample.detection2d_gt_sample  # type: ignore[reportOptionalMemberAccess]
        )
        height, width = camera_image_data.images.shape[-2:]
        augmented_images, image_transforms, kept_bboxes, kept_labels = [], [], [], []
        for image, bboxes, labels in zip(
            camera_image_data.images,
            detection2d_gt_sample.gt_bboxes_2d,
            detection2d_gt_sample.gt_labels_2d,
            strict=True,
        ):
            parameters, keep = self.sample_augmentation(height, width, bboxes, None)
            augmented_image, image_transform = self.apply_augmentation(image, parameters)
            augmented_images.append(augmented_image)
            image_transforms.append(image_transform)
            kept_bboxes.append(bboxes[keep])
            kept_labels.append(labels[keep])

        return self.apply_image_transform_to_sample(
            model_gt_sample._replace(
                detection2d_gt_sample=Detection2DGTSample(
                    gt_bboxes_2d=kept_bboxes, gt_labels_2d=kept_labels
                )
            ),
            camera_image_data,
            images=torch.stack(augmented_images, dim=0),
            image_transforms=torch.stack(image_transforms, dim=0),
        )

    def sample_augmentation(
        self,
        height: int,
        width: int,
        bboxes: Float32[Tensor, "num_boxes num_Box2DFieldIndex"],
        random_state: np.random.RandomState | None,
    ) -> tuple[ZoomOutCropParameters, Bool[Tensor, " num_boxes"]]:
        """Sample the augmentation of a single camera image.

        The zoom-out, the crop and the flip are drawn in this order, as torchvision draws
        them.

        Args:
            height: Height of the image before the augmentation.
            width: Width of the image before the augmentation.
            bboxes: Boxes of the image laid out by Box2DFieldIndex, in its pixels.
            random_state: Random state to draw from, None for the global one of NumPy.

        Returns:
            The zoom-out, crop and flip of the image, and which boxes the crop keeps.
        """
        random = random_source(random_state)
        canvas_height, canvas_width, image_top, image_left = height, width, 0, 0
        if random.rand() < self.zoom_out_probability:
            minimum, maximum = self.zoom_out_side_range
            side_ratio = minimum + random.rand() * (maximum - minimum)
            canvas_width, canvas_height = int(width * side_ratio), int(height * side_ratio)
            left_ratio, top_ratio = random.rand(2)
            image_left = int((canvas_width - width) * left_ratio)
            image_top = int((canvas_height - height) * top_ratio)

        extents = bboxes[:, Box2DFieldIndex.X_MIN : Box2DFieldIndex.Y_MAX + 1]
        canvas_extents = extents + extents.new_tensor([image_left, image_top] * 2)
        crop_box: tuple[int, int, int, int] | None = None
        if random.rand() < self.crop_probability:
            crop_box = self.sample_crop_box(canvas_height, canvas_width, canvas_extents, random)
        if crop_box is None:
            crop_top, crop_left, crop_height, crop_width = 0, 0, canvas_height, canvas_width
            keep = torch.ones(len(bboxes), dtype=torch.bool)
        else:
            crop_top, crop_left, crop_height, crop_width = crop_box
            keep = self.middles_inside(canvas_extents, crop_box)

        horizontal_flip = bool(random.rand() < self.horizontal_flip_probability)
        parameters = ZoomOutCropParameters(
            canvas_height=canvas_height,
            canvas_width=canvas_width,
            image_top=image_top,
            image_left=image_left,
            crop_top=crop_top,
            crop_left=crop_left,
            crop_height=crop_height,
            crop_width=crop_width,
            horizontal_flip=horizontal_flip,
        )
        return parameters, keep

    def sample_crop_box(
        self,
        canvas_height: int,
        canvas_width: int,
        canvas_extents: Float32[Tensor, "num_boxes 4"],
        random: np.random.RandomState,
    ) -> tuple[int, int, int, int] | None:
        """Sample the crop box of the canvas by the minimum IoU sampling of torchvision.

        Args:
            canvas_height: Height of the canvas the crop box is sampled on.
            canvas_width: Width of the canvas the crop box is sampled on.
            canvas_extents: ``(x_min, y_min, x_max, y_max)`` of every box on the canvas.
            random: Random state to draw from.

        Returns:
            The crop box as ``(crop_top, crop_left, crop_height, crop_width)``, or None for no
            crop, picked as an option or for a canvas without boxes.
        """
        if len(canvas_extents) == 0:
            return None
        min_scale, max_scale = self.crop_scale_range
        min_aspect_ratio, max_aspect_ratio = self.crop_aspect_ratio_range
        while True:
            min_iou = self.crop_min_iou_options[random.randint(len(self.crop_min_iou_options))]
            if min_iou >= 1.0:
                return None
            for _ in range(self.crop_trials):
                width_scale, height_scale = min_scale + (max_scale - min_scale) * random.rand(2)
                crop_width = int(canvas_width * width_scale)
                crop_height = int(canvas_height * height_scale)
                if not min_aspect_ratio <= crop_width / crop_height <= max_aspect_ratio:
                    continue
                left_ratio, top_ratio = random.rand(2)
                crop_left = int((canvas_width - crop_width) * left_ratio)
                crop_top = int((canvas_height - crop_height) * top_ratio)
                crop_box = (crop_top, crop_left, crop_height, crop_width)
                inside = self.middles_inside(canvas_extents, crop_box)
                if not inside.any():
                    continue
                crop_extent = canvas_extents.new_tensor(
                    [[crop_left, crop_top, crop_left + crop_width, crop_top + crop_height]]
                )
                ious = BaseBBoxes2D(canvas_extents[inside]).iou(BaseBBoxes2D(crop_extent))
                if ious.max() < min_iou:
                    continue
                return crop_box

    @staticmethod
    def middles_inside(
        extents: Float32[Tensor, "num_boxes 4"], crop_box: tuple[int, int, int, int]
    ) -> Bool[Tensor, " num_boxes"]:
        """Find the boxes whose middle lies strictly inside a crop box.

        Args:
            extents: ``(x_min, y_min, x_max, y_max)`` of every box.
            crop_box: Crop box as ``(crop_top, crop_left, crop_height, crop_width)``, in the
                pixels of the boxes.

        Returns:
            Whether the middle of every box lies strictly inside the crop box.
        """
        crop_top, crop_left, crop_height, crop_width = crop_box
        middle_x = 0.5 * (extents[:, 0] + extents[:, 2])
        middle_y = 0.5 * (extents[:, 1] + extents[:, 3])
        return (
            (crop_left < middle_x)
            & (middle_x < crop_left + crop_width)
            & (crop_top < middle_y)
            & (middle_y < crop_top + crop_height)
        )

    def apply_augmentation(
        self,
        image: Float32[Tensor, "num_channels height width"],
        parameters: ZoomOutCropParameters,
    ) -> tuple[Float32[Tensor, "num_channels target_height target_width"], Float32[Tensor, "3 3"]]:
        """Apply the sampled augmentation to a single camera image.

        Args:
            image: Single camera image the augmentation is applied to.
            parameters: Augmentation sampled for this image.

        Returns:
            The augmented image, sized as `target_size`, and the 3x3 affine mapping a pixel
            of the input image onto the augmented image.
        """
        height, width = image.shape[-2:]
        target_height, target_width = self.target_size
        crop_bottom = parameters.crop_top + parameters.crop_height
        crop_right = parameters.crop_left + parameters.crop_width
        scale_y = target_height / parameters.crop_height
        scale_x = target_width / parameters.crop_width

        # The part of the image inside the crop box, in pixels of the canvas, and where it
        # lands on the output, rounded to whole pixels.
        visible_top = max(parameters.crop_top, parameters.image_top)
        visible_left = max(parameters.crop_left, parameters.image_left)
        visible_bottom = min(crop_bottom, parameters.image_top + height)
        visible_right = min(crop_right, parameters.image_left + width)
        paste_top = round((visible_top - parameters.crop_top) * scale_y)
        paste_left = round((visible_left - parameters.crop_left) * scale_x)
        paste_bottom = round((visible_bottom - parameters.crop_top) * scale_y)
        paste_right = round((visible_right - parameters.crop_left) * scale_x)

        augmented = image.new_zeros((image.shape[0], target_height, target_width))
        if paste_bottom > paste_top and paste_right > paste_left:
            region = image[
                :,
                visible_top - parameters.image_top : visible_bottom - parameters.image_top,
                visible_left - parameters.image_left : visible_right - parameters.image_left,
            ]
            augmented[:, paste_top:paste_bottom, paste_left:paste_right] = v2.functional.resize(
                region, [paste_bottom - paste_top, paste_right - paste_left], antialias=True
            )
            # The scale of the whole-pixel extent the image was pasted on.
            scale_y = (paste_bottom - paste_top) / (visible_bottom - visible_top)
            scale_x = (paste_right - paste_left) / (visible_right - visible_left)
            translation_y = paste_top - (visible_top - parameters.image_top) * scale_y
            translation_x = paste_left - (visible_left - parameters.image_left) * scale_x
        else:
            # The visible part of the image rounds to no output pixel, or there is none. The
            # nominal scale still moves the boxes. Those on that part end narrower than a
            # pixel, which BBoxes2DMinSizeFilter drops.
            translation_y = (parameters.image_top - parameters.crop_top) * scale_y
            translation_x = (parameters.image_left - parameters.crop_left) * scale_x
        image_transform = self.image_scale_and_translation_matrix(
            scale_x=scale_x,
            scale_y=scale_y,
            translation_x=translation_x,
            translation_y=translation_y,
        )

        if parameters.horizontal_flip:
            augmented = v2.functional.horizontal_flip(augmented)
            # On pixel edges, as the boxes are measured. See the class docstring.
            edge_flip = self.image_scale_and_translation_matrix(
                scale_x=-1.0, scale_y=1.0, translation_x=float(target_width)
            )
            image_transform = edge_flip @ image_transform

        return augmented, image_transform
