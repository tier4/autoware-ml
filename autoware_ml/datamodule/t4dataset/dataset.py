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

"""Dataset serving every task from the record table of a T4 database."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import logging
from types import MappingProxyType

from jaxtyping import Float32
from lightning.pytorch.utilities.rank_zero import rank_zero_only
import polars as pl
import numpy as np
import torch

from autoware_ml.databases.schemas.image_frames import (
    ImageFrameDataModel,
    ImageFrameDatasetSchema,
)
from autoware_ml.databases.schemas.lidar_frames import (
    LidarFrameDataModel,
    LidarFrameDatasetSchema,
)
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.lidar_sources import (
    LidarSourceDataModel,
    LidarSourceDatasetSchema,
)
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.dataclasses.geometry.point_clouds import LiDARPointCloudSample, LidarSourceView
from autoware_ml.datamodule.base_dataset import (
    BaseDataset,
)
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.datamodule.t4dataset.frame_meta import scene_dir_fragment
from autoware_ml.metrics.geometry.lanelet import LaneletMapProvider
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.types.tasks import TaskType


logger = logging.getLogger(__name__)


class T4Dataset(BaseDataset):
    """Dataset serving every task from the record table of a T4 database."""

    def __init__(
        self,
        database_root_path: str,
        *,
        max_num_3d_gt_bboxes: int | None = None,
        max_num_2d_gt_bboxes: int | None = None,
        dataset_records_dataframe: pl.DataFrame | None = None,
        transforms: TransformsCompose | None,
        dataset_tasks: Mapping[TaskType | str, Callable[..., BaseDatasetTask]],
        lidar_intensity_scale: float,
        det3d_supervised: bool = True,
        seg3d_supervised: bool = True,
        lidar_sources: Sequence[str] | None = None,
        camera_names: Sequence[str] | None = None,
        camera_sources: Sequence[str] | None = None,
        camera_history_frames: int = 0,
        lidar_history_frames: int = 0,
        map_provider: LaneletMapProvider | None = None,
    ) -> None:
        """
        Initialize the T4Dataset class.

        The records are given here only when the dataset serves one corpus directly, without a
        datamodule. The datamodule binds the declared dataset to the records of its source.

        Args:
          database_root_path: Root directory of the database the dataset reads.
          max_num_3d_gt_bboxes: Number of 3D boxes every sample is padded to in a batch, extra
            boxes are dropped. Required when the samples carry 3D boxes, None otherwise.
          max_num_2d_gt_bboxes: Number of 2D boxes every camera of a sample is padded to in a
            batch, extra boxes are dropped. Required when the samples carry 2D boxes, None
            otherwise.
          dataset_records_dataframe: Records of the corpus. None until bound to records.
          transforms: Global transforms to be applied to the dataset records.
          dataset_tasks: Factory of every task dataset, mapped by task type name. Each one is
            called with the root path and the records of the bound corpus.
          lidar_intensity_scale: Intensity of the strongest return in the point clouds of the
            database, every loaded intensity is divided by it.
          det3d_supervised: Whether the boxes of this corpus are used.
          seg3d_supervised: Whether the semantic masks of this corpus are used.
          lidar_sources: Channel names of the lidars to serve one by one out of the merged
            cloud of every record, each one in its own sensor frame. None serves the merged
            cloud. Every record must then carry its lidar sources and the index file of its
            merged cloud.
          camera_names: Channel names of the cameras to serve, in the order the model takes
            them. The records missing one of them at the sample time are left out. None
            serves every camera of a record in the order the record lists them.
          camera_sources: Channel names of the cameras to serve one by one, each camera of a
            record as its own sample. The records missing one of them at the sample time are
            left out. It replaces camera_names and cannot be combined with lidar_sources.
          camera_history_frames: Number of earlier frames of every served camera each sample
            carries in ``image_history_samples``, for a test that serves a camera late. The
            records must be built with at least as many (``DatasetParams.camera_history_frames``),
            and the records with fewer for a served camera, at the start of a scene, are left
            out, so every delay up to that number is scored on the same records. 0 serves none.
          lidar_history_frames: Number of earlier lidar sweeps every served record must store,
            for a test that serves the lidar late. The records with fewer, at the start of a
            scene, are left out, so every delay up to that number is scored on the same records.
            A delay of k sweeps leaves the past window only the stored sweeps older than the
            served one, so the window stays full only with at least k plus its number of sweeps.
            0 keeps every record.
          map_provider: Resolves a scene token of this database to its lanelet map. The
            dataset resolves every frame's map path with it into the frame metadata the
            map-backed evaluation filters read. None when the database ships no maps.
        """
        task_builders = {TaskType(key): build_task for key, build_task in dataset_tasks.items()}
        if lidar_sources is not None:
            if len(lidar_sources) == 0 or len(set(lidar_sources)) != len(lidar_sources):
                raise ValueError(
                    f"lidar_sources must name distinct lidars, got {list(lidar_sources)}."
                )
            if TaskType.DETECTION3D in task_builders:
                raise ValueError(
                    "Boxes are annotated in the frame of the merged cloud, so 3D detection "
                    "cannot run on single lidar sources."
                )
        if camera_sources is not None and camera_names is not None:
            raise ValueError("Set camera_names or camera_sources, not both.")
        if camera_sources is not None and lidar_sources is not None:
            raise ValueError("lidar_sources and camera_sources cannot be combined.")
        if camera_history_frames < 0:
            raise ValueError(
                f"camera_history_frames must not be negative, got {camera_history_frames}."
            )
        if camera_history_frames and lidar_sources is not None:
            raise ValueError(
                "A single lidar source serves no image, so it carries no camera history."
            )
        if lidar_history_frames < 0:
            raise ValueError(
                f"lidar_history_frames must not be negative, got {lidar_history_frames}."
            )
        if lidar_history_frames and lidar_sources is not None:
            raise ValueError(
                "The stored sweeps merge every lidar source, so a single lidar source has no "
                "earlier sweep of its own."
            )
        served_cameras = camera_names if camera_sources is None else camera_sources
        if served_cameras is not None:
            if len(served_cameras) == 0 or len(set(served_cameras)) != len(served_cameras):
                raise ValueError(
                    f"The served cameras must be distinct, got {list(served_cameras)}."
                )
        super().__init__(
            database_root_path=database_root_path,
            max_num_3d_gt_bboxes=max_num_3d_gt_bboxes,
            max_num_2d_gt_bboxes=max_num_2d_gt_bboxes,
            dataset_records_dataframe=None,
            transforms=transforms,
            det3d_supervised=det3d_supervised,
            seg3d_supervised=seg3d_supervised,
            map_provider=map_provider,
        )
        self.task_builders: MappingProxyType[TaskType, Callable[..., BaseDatasetTask]] = (
            MappingProxyType(task_builders)
        )
        self.lidar_intensity_scale = lidar_intensity_scale
        self.lidar_sources = None if lidar_sources is None else tuple(lidar_sources)
        self.camera_names = None if camera_names is None else tuple(camera_names)
        self.camera_sources = None if camera_sources is None else tuple(camera_sources)
        self.served_cameras = None if served_cameras is None else tuple(served_cameras)
        self._camera_history_frames = camera_history_frames
        self.lidar_history_frames = lidar_history_frames
        if dataset_records_dataframe is not None:
            self._serve_records(dataset_records_dataframe)
        logger.info(
            f"Initialized T4Dataset with {len(self.task_builders)} "
            f"task datasets: {list(self.task_builders.keys())} "
            f"transforms: {self.transforms} and max_num_3d_gt_bboxes: {self.max_num_3d_gt_bboxes}"
        )

    def _serve_records(self, dataset_records_dataframe: pl.DataFrame) -> None:
        """
        Keep the records to serve and build the task datasets reading them.

        Args:
          dataset_records_dataframe: Records of the corpus. Records missing a served camera,
            with fewer earlier frames of one than ``camera_history_frames``, or with fewer
            earlier lidar sweeps than ``lidar_history_frames``, are left out.
        """
        if self.served_cameras is not None:
            dataset_records_dataframe = select_records_with_cameras(
                dataset_records_dataframe, self.served_cameras
            )
        if self._camera_history_frames:
            dataset_records_dataframe = select_records_with_camera_history(
                dataset_records_dataframe, self.served_cameras, self._camera_history_frames
            )
        if self.lidar_history_frames:
            dataset_records_dataframe = select_records_with_lidar_history(
                dataset_records_dataframe, self.lidar_history_frames
            )
        self.dataset_records_dataframe = dataset_records_dataframe
        self.dataset_tasks = MappingProxyType(
            {
                task_type: build_task(
                    database_root_path=str(self.database_root_path),
                    dataset_records_dataframe=dataset_records_dataframe,
                )
                for task_type, build_task in self.task_builders.items()
            }
        )
        # Every rank binds the records of every stage, so only rank zero summarises them.
        if rank_zero_only.rank == 0:
            for dataset_task in self.dataset_tasks.values():
                dataset_task.log_dataset_info()

    @property
    def serves_cameras(self) -> bool:
        """Whether the samples carry named cameras, earlier camera frames or loaded images."""
        return (
            self.served_cameras is not None
            or self._camera_history_frames > 0
            or super().serves_cameras
        )

    @property
    def camera_history_frames(self) -> int:
        """Number of earlier frames of every served camera each sample carries."""
        return self._camera_history_frames

    @property
    def samples_per_record(self) -> int:
        """Number of samples every record serves, one per lidar or camera source."""
        if self.lidar_sources is not None:
            return len(self.lidar_sources)
        if self.camera_sources is not None:
            return len(self.camera_sources)
        return 1

    def get_data_sample(self, index: int) -> ModelGTSample:
        """
        Read the sample behind one index, with the annotations of every task.

        Args:
          index: Index of the sample to be processed. With lidar or camera sources every
            record serves one sample per source, in the order the sources are declared.

        Returns:
          ModelGTSample: The sample before the transform pipeline.
        """
        record_index = self.record_index(index)
        source_index = index % self.samples_per_record
        source_view = (
            None
            if self.lidar_sources is None
            else self.get_lidar_source_view(record_index, self.lidar_sources[source_index])
        )

        frame_meta = self.get_frame_meta_sample(record_index, source_view)
        # A corpus whose masks are not used and a frame between key frames may have none, so the
        # task is not asked for them. Every point gets the ignore index after the transforms, see
        # apply_transforms.
        data_samples = {
            task_type: dataset_task.get_data_sample(record_index)
            for task_type, dataset_task in self.dataset_tasks.items()
            if (self.seg3d_supervised and frame_meta.key_frame)
            or task_type is not TaskType.SEGMENTATION3D
        }

        lidar_pointcloud_samples = self.get_lidar_pointcloud_data_samples(record_index, source_view)
        detection3d_gt_bboxes_3d = (
            data_samples[TaskType.DETECTION3D].detection3d_gt_bboxes_3d
            if TaskType.DETECTION3D in data_samples
            else None
        )
        detection3d_traffic_cone_barrier_bbox_status = (
            data_samples[TaskType.DETECTION3D].detection3d_traffic_cone_barrier_bbox_status
            if TaskType.DETECTION3D in data_samples
            else None
        )
        segmentation3d_gt_sample = (
            data_samples[TaskType.SEGMENTATION3D].segmentation3d_gt_sample
            if TaskType.SEGMENTATION3D in data_samples
            else None
        )
        # The mask of a merged cloud labels the points of every source in file order
        if segmentation3d_gt_sample is not None and source_view is not None:
            end = source_view.point_index_begin + source_view.num_points
            segmentation3d_gt_sample = segmentation3d_gt_sample._replace(
                gt_semantic_mask=segmentation3d_gt_sample.gt_semantic_mask[
                    source_view.point_index_begin : end
                ]
            )

        # A task whose annotations are not used keeps its field, so the sample still collates
        # with the other sources
        if detection3d_gt_bboxes_3d is not None and not self.det3d_supervised:
            detection3d_gt_bboxes_3d.remove_bboxes(
                torch.zeros(len(detection3d_gt_bboxes_3d), dtype=torch.bool)
            )
        # The camera calibrations refer to the merged cloud, so a single lidar source serves
        # no image
        image_samples = (
            self.get_image_data_samples(record_index, source_index) if source_view is None else None
        )
        image_history_samples = (
            self.get_image_history_samples(
                record_index, [image_sample.camera_name for image_sample in image_samples]
            )
            if self._camera_history_frames and image_samples is not None
            else None
        )
        return ModelGTSample(
            lidar_point_cloud_samples=lidar_pointcloud_samples,
            image_samples=image_samples,
            point_cloud_data=None,  # point cloud data will be populated in the transform pipeline
            camera_image_data=None,
            detection3d_gt_bboxes_3d=detection3d_gt_bboxes_3d,
            segmentation3d_gt_sample=segmentation3d_gt_sample,
            frame_meta=frame_meta,
            detection3d_traffic_cone_barrier_bbox_status=(
                detection3d_traffic_cone_barrier_bbox_status
            ),
            image_history_samples=image_history_samples,
        )

    def get_lidar_source_view(self, idx: int, channel_name: str) -> LidarSourceView:
        """
        Locate one lidar source inside the merged cloud of a record.

        The record lists the calibration of every lidar source, and the index file of its
        merged cloud names the points each source contributes.

        Args:
          idx: Index of the record.
          channel_name: Channel name of the lidar source.

        Returns:
          LidarSourceView: Points and mounting of the source.
        """
        lidar_sources = self.dataset_records_dataframe.item(
            idx, DatasetTableSchema.LIDAR_SOURCES.name
        )
        if lidar_sources is None:
            raise ValueError(f"Record {idx} lists no lidar sources to serve {channel_name} from.")
        by_channel = {
            source[LidarSourceDatasetSchema.channel_name.name]: source for source in lidar_sources
        }
        if channel_name not in by_channel:
            raise ValueError(
                f"Record {idx} has no lidar source {channel_name}, it has {sorted(by_channel)}."
            )
        lidar_source = LidarSourceDataModel.load_from_dictionary(by_channel[channel_name])

        lidar_frame = LidarFrameDataModel.load_from_dictionary(
            self.dataset_records_dataframe.item(idx, DatasetTableSchema.LIDAR_FRAMES.name)[0]
        )
        source_index_path = lidar_frame.lidar_pointcloud_source_relative_path
        if source_index_path is None:
            raise ValueError(
                f"The lidar frame {lidar_frame.lidar_frame_id} of record {idx} has no index file "
                "naming the points of each lidar source."
            )
        with open(self.database_root_path / source_index_path) as index_file:
            source_index = {
                entry["sensor_token"]: entry for entry in json.load(index_file)["sources"]
            }
        if lidar_source.sensor_token not in source_index:
            raise ValueError(
                f"The index file of lidar frame {lidar_frame.lidar_frame_id} has no points of "
                f"lidar source {channel_name}."
            )
        entry = source_index[lidar_source.sensor_token]

        sensor_to_frame = np.eye(4, dtype=np.float32)
        sensor_to_frame[:3, :3] = lidar_source.rotation_fp32
        sensor_to_frame[:3, 3] = lidar_source.translation_fp32
        return LidarSourceView(
            point_index_begin=int(entry["idx_begin"]),
            num_points=int(entry["length"]),
            sensor_to_frame_matrix=torch.from_numpy(sensor_to_frame),
        )

    def apply_transforms(
        self, model_gt_sample: ModelGTSample, stream_seed: Sequence[int] | None = None
    ) -> ModelGTSample:
        """Run the transform pipeline and label the points of a frame without its mask.

        Every point of a corpus whose masks are unused and of a frame between key frames gets the
        ignore index. The labels are written after the
        pipeline, when the cloud has its final length.

        Args:
            model_gt_sample: ModelGTSample instance.
            stream_seed: Integers naming the stream of the sample, None for a sample augmented
                on its own.

        Returns:
            Transformed ModelGTSample instance.
        """
        model_gt_sample = super().apply_transforms(model_gt_sample, stream_seed)
        if TaskType.SEGMENTATION3D not in self.dataset_tasks:
            return model_gt_sample
        if self.seg3d_supervised and model_gt_sample.frame_meta.key_frame:
            return model_gt_sample

        if model_gt_sample.point_cloud_data is None:
            raise ValueError(
                "3D segmentation needs the point cloud, but the pipeline did not load it."
            )
        ignore_index = self.dataset_tasks[TaskType.SEGMENTATION3D].taxonomy.ignore_index
        return model_gt_sample._replace(
            segmentation3d_gt_sample=Segmentation3DGTSample(
                gt_semantic_mask=torch.full(
                    (len(model_gt_sample.point_cloud_data),), ignore_index, dtype=torch.int64
                ),
                ignore_index=ignore_index,
            )
        )

    def get_frame_meta_sample(
        self, idx: int, source_view: LidarSourceView | None
    ) -> FrameMetaSample:
        """
        Return the map pose and the scene id of the keyframe lidar frame. The evaluation uses
        them to find the lanelet map of the scene; temporal models read the scene and the
        sample time of the record to place the frame in its stream.

        Args:
          idx: Index of the specific record to be processed.
          source_view: Lidar source the sample serves, None for the merged cloud.

        Returns:
          FrameMetaSample: Metadata of the keyframe lidar frame.
        """
        lidar_frame = LidarFrameDataModel.load_from_dictionary(
            self.dataset_records_dataframe.item(idx, DatasetTableSchema.LIDAR_FRAMES.name)[0]
        )
        sensor_to_ego = lidar_frame.lidar_sensor_to_ego_pose_matrix_fp32
        if source_view is not None:
            sensor_to_ego = sensor_to_ego @ source_view.sensor_to_frame_matrix.numpy()
        scene_token = self.scene_token(idx, lidar_frame)
        return FrameMetaSample(
            # The boxes and the points live in the lidar sensor frame, so the map transform
            # composes the sensor mounting with the ego pose of the frame
            ego2global=torch.tensor(
                lidar_frame.lidar_frame_ego_pose_to_global_matrix_fp32 @ sensor_to_ego,
                dtype=torch.float32,
            ),
            scene_token=scene_token,
            # Resolved here, against this dataset's own root, so a source over another corpus
            # hands the metrics the map of its corpus rather than one looked up elsewhere.
            lanelet_map_path=(
                self.map_provider.osm_path(scene_token) if self.map_provider is not None else None
            ),
            timestamp=float(
                self.dataset_records_dataframe.item(idx, DatasetTableSchema.TIMESTAMP_SECONDS.name)
            ),
            key_frame=lidar_frame.lidar_keyframe,
        )

    def scene_token(self, idx: int, lidar_frame: LidarFrameDataModel) -> str:
        """
        Scene token of a record, the key the map provider resolves a lanelet map by.

        A T4 database keeps every scene in its own directory, so the token is the scene
        directory the stored lidar path starts with. A database with another layout
        overrides this.

        Args:
          idx: Index of the record.
          lidar_frame: Keyframe lidar frame of the record.

        Returns:
          str: Scene token ``{dataset_name}/{scenario_id}/{scenario_version}``.
        """
        return scene_dir_fragment(lidar_frame.lidar_pointcloud_relative_path)

    def get_image_data_samples(self, idx: int, source_index: int) -> Sequence[ImageSample] | None:
        """
        Retrieve the image of every served camera at the sample time of the record.

        Args:
          idx: Index of the specific record to be processed.
          source_index: Camera source to serve when the cameras are served one by one, unused
            otherwise.

        Returns:
          Sequence[ImageSample] | None: One sample per served camera, None when the record
            holds no camera frame at the sample time.
        """
        image_frames = self.dataset_records_dataframe.item(
            idx, DatasetTableSchema.IMAGE_FRAMES.name
        )
        # The frames of every camera at the sample time lead the record, the camera sweeps
        # follow them. On a corpus where every lidar frame is a record, a camera can have no
        # frame at the lidar timestamp and is then missing from the first list.
        sample_frames = image_frames[0] if len(image_frames) > 0 else []
        frames_by_camera = {
            frame[ImageFrameDatasetSchema.image_sensor_channel_name.name]: frame
            for frame in sample_frames
        }
        if self.camera_sources is not None:
            camera_names = (self.camera_sources[source_index],)
        elif self.camera_names is not None:
            camera_names = self.camera_names
        else:
            camera_names = tuple(frames_by_camera)
        if len(camera_names) == 0:
            return None

        return [
            self._image_sample(frames_by_camera[camera_name], idx) for camera_name in camera_names
        ]

    def get_image_history_samples(
        self, idx: int, camera_names: Sequence[str]
    ) -> Mapping[str, Sequence[ImageSample]]:
        """
        Retrieve the earlier frames of the given cameras, stored after the frames at the sample
        time when the records are built with ``camera_history_frames``.

        Args:
          idx: Index of the specific record to be processed.
          camera_names: Channel names of the cameras, those of the served image samples.

        Returns:
          Mapping[str, Sequence[ImageSample]]: The ``camera_history_frames`` earlier frames of
            every camera, nearest first, by camera name.
        """
        image_frames = self.dataset_records_dataframe.item(
            idx, DatasetTableSchema.IMAGE_FRAMES.name
        )
        history_frames_by_camera = [
            {
                frame[ImageFrameDatasetSchema.image_sensor_channel_name.name]: frame
                for frame in step_frames
            }
            for step_frames in image_frames[1 : self._camera_history_frames + 1]
        ]
        # The records short of history were left out when the records were served
        return MappingProxyType(
            {
                camera_name: tuple(
                    self._image_sample(frames_by_camera[camera_name], idx)
                    for frames_by_camera in history_frames_by_camera
                )
                for camera_name in camera_names
            }
        )

    def _image_sample(self, image_frame_dictionary: Mapping[str, object], idx: int) -> ImageSample:
        """
        Build the image sample of one stored camera frame.

        Args:
          image_frame_dictionary: Stored camera frame, as the record table holds it.
          idx: Index of the record, for the error message.

        Returns:
          ImageSample: The image path, timestamp and calibration of the frame.

        Raises:
          ValueError: If the frame carries no lidar to camera calibration.
        """
        image_frame = ImageFrameDataModel.load_from_dictionary(image_frame_dictionary)
        if image_frame.lidar2cam_fp32 is None or image_frame.lidar2img_fp32 is None:
            raise ValueError(
                f"The image frame {image_frame.image_frame_id} of record {idx} carries no "
                "lidar to camera calibration, so it cannot be projected."
            )
        return ImageSample(
            image_path=self._update_frame_path(image_frame.image_relative_path),
            camera_name=image_frame.image_sensor_channel_name,
            timestamp=image_frame.image_timestamp_seconds,
            camera_intrinsic=torch.tensor(image_frame.cam2img_fp32, dtype=torch.float32),
            lidar2cam=torch.tensor(image_frame.lidar2cam_fp32, dtype=torch.float32),
            lidar2image=torch.tensor(image_frame.lidar2img_fp32, dtype=torch.float32),
            distortion_model=image_frame.image_distortion_model,
            distortion_coefficients=torch.tensor(
                image_frame.image_distortion_coefficients, dtype=torch.float32
            ),
        )

    def _update_frame_path(self, frame_path: str) -> str:
        """
        Resolve a stored frame path against the database root.

        The records store every blob path relative to the root of the database that generated
        them, so a cache built under one root serves the same database mounted under another.

        Args:
          frame_path: Frame path relative to the database root, as the record table stores it.

        Returns:
          str: Path of the frame under the database root.
        """
        return str(self.database_root_path / frame_path)

    def get_lidar_pointcloud_data_samples(
        self, idx: int, source_view: LidarSourceView | None
    ) -> Sequence[LiDARPointCloudSample]:
        """
        Retrieve the lidar point cloud data row for the given index.

        Args:
          idx: Index of the specific record to be processed.
          source_view: Lidar source to serve out of the current frame, None for the merged
            cloud. A source is served from the current frame alone, since the stored sweeps
            merge every source.
        """
        lidar_pointcloud_metadata_samples = self.dataset_records_dataframe.item(
            idx, DatasetTableSchema.LIDAR_FRAMES.name
        )
        if source_view is not None:
            lidar_pointcloud_metadata_samples = lidar_pointcloud_metadata_samples[:1]
        lidar_pointcloud_samples = []
        for lidar_pointcloud_metadata in lidar_pointcloud_metadata_samples:
            lidar_sensor_to_ego_pose_matrix: Float32[np.ndarray, "4 4"] = lidar_pointcloud_metadata[
                LidarFrameDatasetSchema.lidar_sensor_to_ego_pose_matrix.name
            ]
            lidar_to_ego_pose_to_global_matrix: Float32[np.ndarray, "4 4"] = (
                lidar_pointcloud_metadata[
                    LidarFrameDatasetSchema.lidar_frame_ego_pose_to_global_matrix.name
                ]
            )
            lidar_sensor_to_lidar_sweep_matrix: Float32[np.ndarray, "4 4"] = (
                lidar_pointcloud_metadata[
                    LidarFrameDatasetSchema.lidar_sensor_to_lidar_sweep_matrix.name
                ]
            )
            lidar_pointcloud_path = self._update_frame_path(
                lidar_pointcloud_metadata[
                    LidarFrameDatasetSchema.lidar_pointcloud_relative_path.name
                ]
            )
            if source_view is not None:
                lidar_sensor_to_ego_pose_matrix = (
                    lidar_sensor_to_ego_pose_matrix @ source_view.sensor_to_frame_matrix.numpy()
                )

            lidar_pointcloud_samples.append(
                LiDARPointCloudSample(
                    point_cloud_path=lidar_pointcloud_path,
                    timestamp=lidar_pointcloud_metadata[
                        LidarFrameDatasetSchema.lidar_timestamp_seconds.name
                    ],
                    num_features=lidar_pointcloud_metadata[
                        LidarFrameDatasetSchema.lidar_pointcloud_num_features.name
                    ],
                    intensity_scale=self.lidar_intensity_scale,
                    sensor_to_ego_pose_matrix=torch.tensor(
                        lidar_sensor_to_ego_pose_matrix,
                        dtype=torch.float32,
                    ),
                    lidar_to_ego_pose_to_global_matrix=torch.tensor(
                        lidar_to_ego_pose_to_global_matrix,
                        dtype=torch.float32,
                    ),
                    lidar_sensor_to_lidar_sweep_matrix=torch.tensor(
                        lidar_sensor_to_lidar_sweep_matrix,
                        dtype=torch.float32,
                    ),
                    t4pack_frame=LidarFrameDataModel.load_t4pack_frame(
                        lidar_pointcloud_metadata[
                            LidarFrameDatasetSchema.lidar_pointcloud_t4pack_frame.name
                        ]
                    ),
                    source_view=source_view,
                )
            )
        return lidar_pointcloud_samples


def _step_camera_names(step: int) -> pl.Expr:
    """
    Channel names of the camera frames one step of the image frames holds.

    Args:
      step: Index of the list in ``image_frames``, 0 for the frames at the sample time.

    Returns:
      pl.Expr: The channel names, null for a record without that many lists.
    """
    return (
        pl.col(DatasetTableSchema.IMAGE_FRAMES.name)
        .list.get(step, null_on_oob=True)
        .list.eval(
            pl.element().struct.field(ImageFrameDatasetSchema.image_sensor_channel_name.name)
        )
    )


def select_records_with_cameras(
    dataset_records_dataframe: pl.DataFrame, camera_names: Sequence[str]
) -> pl.DataFrame:
    """
    Keep the records that hold a frame of every given camera at the sample time.

    Args:
      dataset_records_dataframe: Records of a corpus.
      camera_names: Channel names of the cameras every kept record must hold.

    Returns:
      pl.DataFrame: The records holding every camera.
    """
    selected_records = dataset_records_dataframe.filter(
        _step_camera_names(0).list.set_intersection(list(camera_names)).list.len()
        == len(camera_names)
    )
    if selected_records.height == 0:
        raise ValueError(f"No record holds a frame of every camera of {list(camera_names)}.")
    logger.info(
        f"Kept {selected_records.height} of {dataset_records_dataframe.height} records holding "
        f"every camera of {list(camera_names)}."
    )
    return selected_records


def select_records_with_camera_history(
    dataset_records_dataframe: pl.DataFrame,
    camera_names: Sequence[str] | None,
    num_frames: int,
) -> pl.DataFrame:
    """
    Keep the records that hold ``num_frames`` earlier frames of every given camera.

    A record near the start of a scene holds fewer, since a camera has no frame before the
    scene starts.

    Args:
      dataset_records_dataframe: Records of a corpus built with ``camera_history_frames``.
      camera_names: Channel names of the cameras that must have the earlier frames. None
        asks it of every camera of a record at the sample time.
      num_frames: Number of earlier frames every camera must have.

    Returns:
      pl.DataFrame: The records holding the earlier frames.

    Raises:
      ValueError: If no record holds them.
    """
    required_names = _step_camera_names(0) if camera_names is None else pl.lit(list(camera_names))
    holds_every_camera = [
        # A step past the end of a record's lists gives null, which keeps no record
        _step_camera_names(step)
        .list.set_intersection(required_names)
        .list.len()
        .eq(required_names.list.unique().list.len())
        .fill_null(False)
        for step in range(1, num_frames + 1)
    ]
    selected_records = dataset_records_dataframe.filter(pl.all_horizontal(holds_every_camera))
    if selected_records.height == 0:
        raise ValueError(f"No record holds {num_frames} earlier frames of every camera.")
    logger.info(
        f"Kept {selected_records.height} of {dataset_records_dataframe.height} records holding "
        f"{num_frames} earlier frames of every camera."
    )
    return selected_records


def select_records_with_lidar_history(
    dataset_records_dataframe: pl.DataFrame, num_sweeps: int
) -> pl.DataFrame:
    """
    Keep the records that store ``num_sweeps`` lidar sweeps taken before their current frame.

    A record near the start of a scene stores fewer, since the lidar has no sweep before the
    scene starts.

    Args:
      dataset_records_dataframe: Records of a corpus.
      num_sweeps: Number of earlier sweeps every record must store.

    Returns:
      pl.DataFrame: The records storing the earlier sweeps.

    Raises:
      ValueError: If no record stores them.
    """
    num_earlier_sweeps = (
        pl.col(DatasetTableSchema.LIDAR_FRAMES.name)
        .list.eval(pl.element().struct.field(LidarFrameDatasetSchema.lidar_timestamp_seconds.name))
        # The first frame of a record is its current frame
        .list.eval((pl.element() < pl.element().first()).sum())
        .list.first()
    )
    selected_records = dataset_records_dataframe.filter(num_earlier_sweeps >= num_sweeps)
    if selected_records.height == 0:
        raise ValueError(f"No record stores {num_sweeps} earlier lidar sweeps.")
    logger.info(
        f"Kept {selected_records.height} of {dataset_records_dataframe.height} records storing "
        f"{num_sweeps} earlier lidar sweeps."
    )
    return selected_records
