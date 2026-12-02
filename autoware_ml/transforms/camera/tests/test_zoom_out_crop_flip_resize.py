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

"""Unit tests for the zoom-out, crop, flip and resize of RT-DETR."""

from __future__ import annotations

from unittest import mock

from jaxtyping import Bool, Float32, Int32
import numpy as np
import torch
from torch import Tensor
from torchvision import tv_tensors
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_2d.base_bbox2d import BaseBBoxes2D
from autoware_ml.transforms.boxes2d.filters import BBoxes2DMinSizeFilter
from autoware_ml.transforms.camera.resize import ZoomOutCropFlipResizeImage, ZoomOutCropParameters
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase
from autoware_ml.transforms.tests.replayed_draws import ReplayedDraws
from autoware_ml.types.geometry import Box2DFieldIndex

HEIGHT, WIDTH = 32, 40
TARGET_SIZE = (64, 80)
EXTENT_COLUMNS = [
    Box2DFieldIndex.X_MIN,
    Box2DFieldIndex.Y_MIN,
    Box2DFieldIndex.X_MAX,
    Box2DFieldIndex.Y_MAX,
]


class TestZoomOutCropFlipResizeImage(PinholeCameraTestCase):
    """Unit tests for the ZoomOutCropFlipResizeImage transform."""

    @staticmethod
    def _boxes(extents: Float32[Tensor, "num_boxes 4"]) -> Float32[Tensor, "num_boxes 6"]:
        """Lay boxes out by Box2DFieldIndex, with their center at the middle of the extent.

        Args:
            extents: ``(x_min, y_min, x_max, y_max)`` of every box.

        Returns:
            The boxes, one row per box laid out by Box2DFieldIndex.
        """
        middles = 0.5 * (extents[:, :2] + extents[:, 2:])
        return torch.cat([extents, middles], dim=1)

    def _sample(
        self,
        images: Float32[Tensor, "num_cameras 3 height width"],
        gt_bboxes_2d: list[Float32[Tensor, "num_boxes 6"]],
    ) -> ModelGTSample:
        """Build a sample of forward pinhole cameras holding the images and 2D boxes.

        Args:
            images: Images of every camera.
            gt_bboxes_2d: Boxes of every camera, labeled 0, 1, 2 and so on in their order.

        Returns:
            The sample.
        """
        camera_image_data = self.build_pinhole_images(
            [self.LIDAR2CAM_FORWARD] * images.shape[0], images.shape[-1], images.shape[-2]
        )
        camera_image_data = camera_image_data.model_copy(update={"images": images})
        detection2d_gt_sample = Detection2DGTSample(
            gt_bboxes_2d=gt_bboxes_2d,
            gt_labels_2d=[torch.arange(len(bboxes), dtype=torch.int32) for bboxes in gt_bboxes_2d],
        )
        return self.build_sample(camera_image_data)._replace(
            detection2d_gt_sample=detection2d_gt_sample
        )

    @staticmethod
    def _torchvision_pipeline(
        image: Float32[Tensor, "3 height width"],
        extents: Float32[Tensor, "num_boxes 4"],
        parameters: ZoomOutCropParameters,
    ) -> tuple[
        Float32[Tensor, "3 target_height target_width"],
        Float32[Tensor, "num_kept 4"],
        Int32[Tensor, " num_kept"],
    ]:
        """Run the official pipeline of RT-DETR with the given augmentation.

        The image and its boxes go through the ``pad``, ``crop``, ``horizontal_flip`` and
        ``resize`` of torchvision, with the boxes outside the crop zeroed as ``RandomIoUCrop``
        does and ``sanitize_bounding_boxes`` after the crop and after the resize.

        Args:
            image: Image before the augmentation.
            extents: ``(x_min, y_min, x_max, y_max)`` of every box of the image.
            parameters: Augmentation to apply.

        Returns:
            The augmented image, the kept boxes and the indices of the kept boxes.
        """
        height, width = image.shape[-2:]
        tv_image = tv_tensors.Image(image)
        boxes = tv_tensors.BoundingBoxes(extents, format="XYXY", canvas_size=(height, width))
        indices = torch.arange(len(extents), dtype=torch.int32)
        padding = [
            parameters.image_left,
            parameters.image_top,
            parameters.canvas_width - parameters.image_left - width,
            parameters.canvas_height - parameters.image_top - height,
        ]
        tv_image, boxes = v2.functional.pad(tv_image, padding), v2.functional.pad(boxes, padding)
        # The rule of RandomIoUCrop: a box stays when its middle is strictly inside the crop.
        middle_x = 0.5 * (boxes[:, 0] + boxes[:, 2]).as_subclass(Tensor)
        middle_y = 0.5 * (boxes[:, 1] + boxes[:, 3]).as_subclass(Tensor)
        inside = (
            (parameters.crop_left < middle_x)
            & (middle_x < parameters.crop_left + parameters.crop_width)
            & (parameters.crop_top < middle_y)
            & (middle_y < parameters.crop_top + parameters.crop_height)
        )
        crop = (
            parameters.crop_top,
            parameters.crop_left,
            parameters.crop_height,
            parameters.crop_width,
        )
        tv_image, boxes = v2.functional.crop(tv_image, *crop), v2.functional.crop(boxes, *crop)
        boxes[~inside] = 0
        boxes, valid = v2.functional.sanitize_bounding_boxes(boxes)
        indices = indices[valid]
        if parameters.horizontal_flip:
            tv_image = v2.functional.horizontal_flip(tv_image)
            boxes = v2.functional.horizontal_flip(boxes)
        tv_image = v2.functional.resize(tv_image, list(TARGET_SIZE), antialias=True)
        boxes = v2.functional.resize(boxes, list(TARGET_SIZE), antialias=True)
        boxes, valid = v2.functional.sanitize_bounding_boxes(boxes)
        return tv_image.as_subclass(Tensor), boxes.as_subclass(Tensor), indices[valid]

    def test_matches_the_torchvision_pipeline(self) -> None:
        """Test that the augmentation matches the official pipeline given the same draws.

        Input: a random 32 x 40 image with five boxes, augmented to 64 x 80 with fixed draws
        whose image edges land on whole output pixels: a crop inside the image without
        zoom-out; the same crop flipped; a zoom-out to 64 x 80 cropped across the edge of the
        image; the whole zoomed-out canvas, flipped; a zoom-out to 128 x 160 kept whole and
        downscaled, which the antialiasing of the resize decides.
        Each crop leaves one box, whose middle is outside, partly visible. Then
        BBoxes2DMinSizeFilter.
        Expected: the official pad, crop, flip and resize of torchvision, with the boxes
        outside the crop zeroed and sanitized: the same image, except within two pixels of
        the edge of the image on the canvas when the crop holds part of the padding; the same
        kept boxes and labels; the same extents, flipped ones one pixel left (the pixel-index
        flip of the repo) unless clipped at an edge.
        Check: the image outside that band to 1e-5, the labels, the extents to 1e-4 pixel.
        """
        torch.manual_seed(0)
        image = torch.rand(3, HEIGHT, WIDTH)
        extents = torch.tensor(
            [
                [8.0, 6.0, 20.0, 16.0],  # inside every crop
                [0.0, 2.0, 10.0, 10.0],  # middle left of the first crop, overlapping it
                [30.0, 20.0, 38.0, 30.0],
                [14.0, 12.0, 24.0, 22.0],
                [0.0, 0.0, 6.0, 5.0],  # middle above and left of the zoomed-out crop
            ]
        )
        crop_inside = ZoomOutCropParameters(HEIGHT, WIDTH, 0, 0, 4, 6, 24, 30, False)
        cases = (
            ("crop inside the image", crop_inside),
            ("crop inside the image, flipped", crop_inside._replace(horizontal_flip=True)),
            (
                "zoom-out cropped across the image edge",
                ZoomOutCropParameters(64, 80, 16, 20, 20, 24, 32, 40, False),
            ),
            (
                "whole zoomed-out canvas, flipped",
                ZoomOutCropParameters(64, 80, 16, 20, 0, 0, 64, 80, True),
            ),
            (
                "whole canvas zoomed out 4 times, downscaled",
                ZoomOutCropParameters(128, 160, 40, 50, 0, 0, 128, 160, False),
            ),
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        min_size_filter = BBoxes2DMinSizeFilter()
        for name, parameters in cases:
            with self.subTest(case=name):
                keep = transform.middles_inside(
                    extents + torch.tensor([parameters.image_left, parameters.image_top] * 2),
                    (
                        parameters.crop_top,
                        parameters.crop_left,
                        parameters.crop_height,
                        parameters.crop_width,
                    ),
                )
                sample = self._sample(image.unsqueeze(0), [self._boxes(extents)])
                with mock.patch.object(
                    transform, "sample_augmentation", return_value=(parameters, keep)
                ):
                    augmented = min_size_filter(transform(sample))
                expected_image, expected_extents, expected_labels = self._torchvision_pipeline(
                    image, extents, parameters
                )

                augmented_image = augmented.camera_image_data.images[0]
                band = self._image_edge_band(parameters)
                torch.testing.assert_close(
                    augmented_image[:, ~band], expected_image[:, ~band], rtol=0, atol=1e-5
                )
                detection2d = augmented.detection2d_gt_sample
                self.assertEqual(detection2d.gt_labels_2d[0].tolist(), expected_labels.tolist())
                expected_x = expected_extents[:, [0, 2]]
                if parameters.horizontal_flip:
                    # The pixel-index flip of the repo lands a flipped box one pixel left of the
                    # torchvision one, which flips pixel edges, except at the right edge of the
                    # image, where both clip.
                    expected_x = torch.where(
                        expected_x == TARGET_SIZE[1], expected_x, (expected_x - 1.0).clamp(min=0.0)
                    )
                extents_out = detection2d.gt_bboxes_2d[0][:, EXTENT_COLUMNS]
                torch.testing.assert_close(extents_out[:, [0, 2]], expected_x, rtol=0, atol=1e-4)
                torch.testing.assert_close(
                    extents_out[:, [1, 3]], expected_extents[:, [1, 3]], rtol=0, atol=1e-4
                )

    @staticmethod
    def _image_edge_band(parameters: ZoomOutCropParameters) -> Bool[Tensor, "64 80"]:
        """Mark the output pixels within two pixels of the edge of the image on the canvas.

        Only a crop holding padding has such an edge; elsewhere the mask is empty.

        Args:
            parameters: Augmentation the output was made with.

        Returns:
            The mask of the output pixels next to that edge, flipped with the output.
        """
        band = torch.zeros(TARGET_SIZE, dtype=torch.bool)
        scale_y = TARGET_SIZE[0] / parameters.crop_height
        scale_x = TARGET_SIZE[1] / parameters.crop_width
        rows = [
            (parameters.image_top - parameters.crop_top) * scale_y,
            (parameters.image_top + HEIGHT - parameters.crop_top) * scale_y,
        ]
        columns = [
            (parameters.image_left - parameters.crop_left) * scale_x,
            (parameters.image_left + WIDTH - parameters.crop_left) * scale_x,
        ]
        for row in rows:
            if 0 < row < TARGET_SIZE[0]:
                band[max(0, int(row) - 2) : int(row) + 2, :] = True
        for column in columns:
            if 0 < column < TARGET_SIZE[1]:
                band[:, max(0, int(column) - 2) : int(column) + 2] = True
        return band.flip(-1) if parameters.horizontal_flip else band

    def test_sampled_crops_meet_the_constraints(self) -> None:
        """Test that a sampled crop box meets the scale, aspect ratio and IoU constraints.

        Input: 300 draws with the options a minimum IoU of 0.5 and no crop, on a 32 x 40 image
        with three boxes, without zoom-out, so a crop box can reach that IoU.
        Expected: every crop box lies on the image, its sides take 0.3 to 1 of the image sides
        with an aspect ratio in [0.5, 2], and one box whose middle it holds overlaps it by an
        IoU of at least 0.5; the kept boxes are those whose middle it holds.
        Check: those bounds for every draw that crops, and that over 100 draws crop.
        """
        extents = torch.tensor(
            [[8.0, 6.0, 20.0, 16.0], [2.0, 2.0, 12.0, 10.0], [24.0, 8.0, 38.0, 30.0]]
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=TARGET_SIZE,
            zoom_out_probability=0.0,
            crop_probability=1.0,
            horizontal_flip_probability=0.5,
            crop_min_iou_options=(0.5, 1.0),
        )
        random_state = np.random.RandomState(0)
        num_cropped = 0
        for _ in range(300):
            parameters, keep = transform.sample_augmentation(
                HEIGHT, WIDTH, self._boxes(extents), random_state
            )
            if parameters.crop_width == parameters.canvas_width:
                continue
            num_cropped += 1
            crop_box = (
                parameters.crop_top,
                parameters.crop_left,
                parameters.crop_height,
                parameters.crop_width,
            )
            self.assertGreaterEqual(parameters.crop_top, 0)
            self.assertGreaterEqual(parameters.crop_left, 0)
            self.assertLessEqual(
                parameters.crop_top + parameters.crop_height, parameters.canvas_height
            )
            self.assertLessEqual(
                parameters.crop_left + parameters.crop_width, parameters.canvas_width
            )
            self.assertGreaterEqual(parameters.crop_width, int(0.3 * parameters.canvas_width))
            self.assertGreaterEqual(parameters.crop_height, int(0.3 * parameters.canvas_height))
            self.assertTrue(0.5 <= parameters.crop_width / parameters.crop_height <= 2.0)
            canvas_extents = extents + torch.tensor(
                [parameters.image_left, parameters.image_top] * 2, dtype=torch.float32
            )
            self.assertEqual(
                keep.tolist(), transform.middles_inside(canvas_extents, crop_box).tolist()
            )
            crop_extent = torch.tensor(
                [
                    [
                        parameters.crop_left,
                        parameters.crop_top,
                        parameters.crop_left + parameters.crop_width,
                        parameters.crop_top + parameters.crop_height,
                    ]
                ],
                dtype=torch.float32,
            )
            ious = BaseBBoxes2D(canvas_extents[keep]).iou(BaseBBoxes2D(crop_extent))
            self.assertGreaterEqual(float(ious.max()), 0.5)
        self.assertGreater(num_cropped, 100)

    def test_rejects_a_zoom_in_and_options_without_the_no_crop(self) -> None:
        """Test that settings the sampling cannot honor are refused when built.

        Input: a zoom-out side range starting below 1, a decreasing one, and minimum IoU
        options without a value of 1 or more.
        Expected: refused, instead of a silent zoom-in, an empty range or a sampling that
        draws forever on a sample no crop box fits.
        Check: the ValueError of each.
        """
        cases = (
            ("side range below 1", (0.5, 4.0), (0.0, 1.0)),
            ("decreasing side range", (3.0, 2.0), (0.0, 1.0)),
            ("no option of no crop", (1.0, 4.0), (0.0, 0.5, 0.9)),
        )
        for name, side_range, options in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                ZoomOutCropFlipResizeImage(
                    target_size=TARGET_SIZE,
                    zoom_out_probability=0.5,
                    crop_probability=0.8,
                    horizontal_flip_probability=0.5,
                    zoom_out_side_range=side_range,
                    crop_min_iou_options=options,
                )

    def test_no_crop_without_boxes_or_when_picked(self) -> None:
        """Test that the crop leaves the canvas whole without boxes or on the no-crop option.

        Input: 50 draws with the crop always tried, on a camera without boxes with the
        default options, and on a camera with one box whose only option is 1.
        Expected: the crop box is the whole canvas every time, and the sampling returns.
        Check: the crop box against the canvas size of every draw.
        """
        cases = (
            ("without boxes", (0.0, 0.5, 1.0), torch.zeros((0, 6))),
            ("no-crop option", (1.0,), self._boxes(torch.tensor([[8.0, 6.0, 20.0, 16.0]]))),
        )
        for name, options, bboxes in cases:
            with self.subTest(case=name):
                transform = ZoomOutCropFlipResizeImage(
                    target_size=TARGET_SIZE,
                    zoom_out_probability=0.5,
                    crop_probability=1.0,
                    horizontal_flip_probability=0.5,
                    crop_min_iou_options=options,
                )
                random_state = np.random.RandomState(0)
                for _ in range(50):
                    parameters, keep = transform.sample_augmentation(
                        HEIGHT, WIDTH, bboxes, random_state
                    )
                    self.assertEqual(
                        (
                            parameters.crop_top,
                            parameters.crop_left,
                            parameters.crop_height,
                            parameters.crop_width,
                        ),
                        (0, 0, parameters.canvas_height, parameters.canvas_width),
                    )
                    self.assertTrue(bool(keep.all()))

    def test_rounded_paste_moves_the_boxes_with_the_pixels(self) -> None:
        """Test that the boxes follow the pasted pixels when the image edges fall between pixels.

        Input: a zoom-out of a 32 x 40 image to 64 x 80, cropped by a 48 x 56 box holding the
        whole image and part of the padding, stretched to 64 x 80, so the edges of the image
        land at rows 6.67 and 49.33 and columns 8.57 and 65.71 of the output; an image of
        ones and a random image, with the box of the whole image and two others.
        Expected: the box of the whole image lands exactly on the pasted ones, rows 7 to 49
        and columns 9 to 66; every kept box and label matches the official pipeline, the
        extents within half an output pixel, the shift of rounding the image edges.
        Check: the box against the ones, the labels, the extents to 0.5 pixel.
        """
        parameters = ZoomOutCropParameters(64, 80, 16, 20, 11, 14, 48, 56, False)
        extents = torch.tensor(
            [[0.0, 0.0, 40.0, 32.0], [8.0, 6.0, 20.0, 16.0], [14.0, 12.0, 24.0, 22.0]]
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        keep = torch.ones(len(extents), dtype=torch.bool)
        torch.manual_seed(0)
        images = (("ones", torch.ones(3, HEIGHT, WIDTH)), ("random", torch.rand(3, HEIGHT, WIDTH)))
        for name, image in images:
            with self.subTest(image=name):
                sample = self._sample(image.unsqueeze(0), [self._boxes(extents)])
                with mock.patch.object(
                    transform, "sample_augmentation", return_value=(parameters, keep)
                ):
                    augmented = BBoxes2DMinSizeFilter()(transform(sample))

                detection2d = augmented.detection2d_gt_sample
                extents_out = detection2d.gt_bboxes_2d[0][:, EXTENT_COLUMNS]
                if name == "ones":
                    pasted = augmented.camera_image_data.images[0, 0] > 0.5
                    rows, columns = pasted.any(dim=1).nonzero(), pasted.any(dim=0).nonzero()
                    self.assertEqual((int(rows.min()), int(rows.max()) + 1), (7, 49))
                    self.assertEqual((int(columns.min()), int(columns.max()) + 1), (9, 66))
                    torch.testing.assert_close(
                        extents_out[0], torch.tensor([9.0, 7.0, 66.0, 49.0]), rtol=0, atol=1e-4
                    )
                _, expected_extents, expected_labels = self._torchvision_pipeline(
                    image, extents, parameters
                )
                self.assertEqual(detection2d.gt_labels_2d[0].tolist(), expected_labels.tolist())
                torch.testing.assert_close(extents_out, expected_extents, rtol=0, atol=0.5)

    @staticmethod
    def _torchvision_draw(
        extents: Float32[Tensor, "num_boxes 4"], crop_scale_range: tuple[float, float]
    ) -> tuple[ZoomOutCropParameters, Bool[Tensor, " num_boxes"]]:
        """Draw the augmentation of a 32 x 40 image as the official pipeline draws it.

        The ``make_params`` of torchvision's RandomZoomOut and RandomIoUCrop draw the zoom-out
        and the crop, behind the probability checks of torchvision (0.5 for the zoom-out and
        the flip) and of the RandomIoUCrop wrapper of RT-DETR (0.8).

        Args:
            extents: ``(x_min, y_min, x_max, y_max)`` of every box of the image.
            crop_scale_range: Minimum and maximum fraction of a canvas side a crop side takes.

        Returns:
            The drawn augmentation, and which boxes the crop keeps.
        """
        canvas_height, canvas_width, image_left, image_top = HEIGHT, WIDTH, 0, 0
        if torch.rand(1) < 0.5:
            left, top, right, bottom = v2.RandomZoomOut(side_range=(1.0, 4.0)).make_params(
                [tv_tensors.Image(torch.zeros(3, HEIGHT, WIDTH))]
            )["padding"]
            canvas_height, canvas_width = top + HEIGHT + bottom, left + WIDTH + right
            image_left, image_top = left, top
        crop = {}
        if torch.rand(1) < 0.8:
            boxes = tv_tensors.BoundingBoxes(
                extents + torch.tensor([image_left, image_top] * 2, dtype=torch.float32),
                format="XYXY",
                canvas_size=(canvas_height, canvas_width),
            )
            crop = v2.RandomIoUCrop(
                min_scale=crop_scale_range[0], max_scale=crop_scale_range[1]
            ).make_params([tv_tensors.Image(torch.zeros(3, canvas_height, canvas_width)), boxes])
        horizontal_flip = bool(torch.rand(1) < 0.5)
        parameters = ZoomOutCropParameters(
            canvas_height,
            canvas_width,
            image_top,
            image_left,
            crop.get("top", 0),
            crop.get("left", 0),
            crop.get("height", canvas_height),
            crop.get("width", canvas_width),
            horizontal_flip,
        )
        keep = crop.get("is_within_crop_area", torch.ones(len(extents), dtype=torch.bool))
        return parameters, keep

    def test_sampling_matches_torchvision_on_the_same_draws(self) -> None:
        """Test that the transform samples the official augmentation from the same draws.

        Input: 300 sequences of uniform draws, multiples of 1/1024, each served to the
        transform as its random state and to torchvision's RandomZoomOut and RandomIoUCrop
        through torch, on a 32 x 40 image with three boxes. The crop sides take 0.25 to 1 of the
        canvas sides, which float32 and float64 compute alike, instead of 0.3 to 1.
        Expected: the same zoom-out, crop box, flip and kept boxes, from the same number of
        draws; some draws zoom out, crop and flip.
        Check: the parameters and kept boxes exactly, and the draw counts.
        """
        extents = torch.tensor(
            [[8.0, 6.0, 20.0, 16.0], [2.0, 2.0, 12.0, 10.0], [24.0, 8.0, 38.0, 30.0]]
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
            crop_scale_range=(0.25, 1.0),
        )
        generator = np.random.default_rng(0)
        num_zoomed_out = num_cropped = num_flipped = 0
        for index in range(300):
            values = (generator.integers(0, 1024, size=5000) / 1024).tolist()
            ours_draws, official_draws = ReplayedDraws(values), ReplayedDraws(values)
            parameters, keep = transform.sample_augmentation(
                HEIGHT, WIDTH, self._boxes(extents), ours_draws
            )
            with official_draws.serve_torch():
                expected_parameters, expected_keep = self._torchvision_draw(extents, (0.25, 1.0))
            with self.subTest(draw=index):
                self.assertEqual(parameters, expected_parameters)
                self.assertEqual(keep.tolist(), expected_keep.tolist())
                self.assertEqual(ours_draws.position, official_draws.position)
            num_zoomed_out += parameters.canvas_width > WIDTH
            num_cropped += parameters.crop_width < parameters.canvas_width
            num_flipped += parameters.horizontal_flip
        self.assertGreater(min(num_zoomed_out, num_cropped, num_flipped), 50)

    def test_crop_without_the_image_moves_the_boxes_out_of_it(self) -> None:
        """Test that a crop box holding none of the image gives a zero image and no box.

        Input: a 32 x 40 image zoomed out to 128 x 160 at row 40 and column 50, and a crop box
        of rows 0 to 32 and columns 0 to 40, which holds only padding, with every box kept.
        Expected: a zero output image, and every box moved past the output and dropped, as
        the affine still maps the image where it lies on the canvas.
        Check: the image and the box count.
        """
        parameters = ZoomOutCropParameters(128, 160, 40, 50, 0, 0, 32, 40, False)
        extents = torch.tensor([[0.0, 0.0, 40.0, 32.0], [8.0, 6.0, 20.0, 16.0]])
        transform = ZoomOutCropFlipResizeImage(
            target_size=TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        sample = self._sample(torch.ones(1, 3, HEIGHT, WIDTH), [self._boxes(extents)])
        keep = torch.ones(len(extents), dtype=torch.bool)
        with mock.patch.object(transform, "sample_augmentation", return_value=(parameters, keep)):
            augmented = transform(sample)

        self.assertTrue(bool((augmented.camera_image_data.images == 0).all()))
        self.assertEqual(len(augmented.detection2d_gt_sample.gt_bboxes_2d[0]), 0)

    def test_cameras_draw_their_own_augmentation(self) -> None:
        """Test that every camera draws its own augmentation and keeps its own boxes.

        Input: two cameras with the same random image and boxes, and a third without boxes,
        augmented with the RT-DETR defaults under a fixed seed.
        Expected: the output images are 64 x 80; the first two cameras differ in their images
        and their augmented intrinsics, as each drew its own augmentation; the camera without
        boxes stays without boxes.
        Check: the image shapes and contents, the intrinsics and the box counts.
        """
        torch.manual_seed(0)
        image = torch.rand(3, HEIGHT, WIDTH)
        boxes = self._boxes(torch.tensor([[8.0, 6.0, 20.0, 16.0], [24.0, 8.0, 38.0, 30.0]]))
        sample = self._sample(
            image.expand(3, -1, -1, -1).clone(), [boxes, boxes.clone(), torch.zeros((0, 6))]
        )
        np.random.seed(1)
        transform = ZoomOutCropFlipResizeImage(
            target_size=TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        augmented = transform(sample)

        images = augmented.camera_image_data.images
        self.assertEqual(tuple(images.shape), (3, 3, *TARGET_SIZE))
        self.assertFalse(torch.equal(images[0], images[1]))
        intrinsics = augmented.camera_image_data.augmented_camera_intrinsics
        self.assertFalse(torch.equal(intrinsics[0], intrinsics[1]))
        self.assertEqual(len(augmented.detection2d_gt_sample.gt_bboxes_2d[2]), 0)
