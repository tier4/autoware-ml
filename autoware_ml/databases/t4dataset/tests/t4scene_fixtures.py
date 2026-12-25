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

"""Writer of a small T4dataset 0.x scene for the tests, which t4-devkit loads and migrates."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

LIDAR_CHANNEL = "LIDAR_TOP"
CAMERA_CHANNEL = "CAM_FRONT"
IMAGE_SIZE = (64, 48)
NUM_POINTS = 20
# Points of every frame inside the box of the instance car0, which is on the labelled frame
NUM_POINTS_IN_CAR = 6
_FRAME_PERIOD_MICROSECONDS = 100_000
_START_MICROSECONDS = 1_704_067_200_000_000
_IDENTITY = [1.0, 0.0, 0.0, 0.0]


def lidar_frame(frame: int) -> np.ndarray:
    """
    Points of a lidar frame of the scene, as the 0.x float32 matrix (x, y, z, intensity, ring).

    Args:
      frame: Index of the frame in the recording.

    Returns:
      np.ndarray: float32 (NUM_POINTS, 5) points. The first NUM_POINTS_IN_CAR lie in the box
        of car0, the others far from every box. Intensity and ring hold whole numbers.
    """

    rng = np.random.default_rng(frame)
    points = np.empty((NUM_POINTS, 5), dtype=np.float32)
    points[:, :3] = rng.uniform(40, 60, (NUM_POINTS, 3))
    points[:NUM_POINTS_IN_CAR, :3] = (10.0, 0.0, -1.0) + rng.uniform(
        -0.4, 0.4, (NUM_POINTS_IN_CAR, 3)
    )
    points[:, 3] = rng.integers(0, 256, NUM_POINTS)
    points[:, 4] = rng.integers(0, 64, NUM_POINTS)
    return points


def _write_table(scene_root: Path, name: str, records: list[dict]) -> None:
    (scene_root / "annotation" / f"{name}.json").write_text(json.dumps(records))


def write_v0_scene(
    scene_root: Path,
    num_frames: int = 5,
    key_frames: tuple[int, ...] = (0, 2, 4),
    labelled_frame: int | None = 2,
) -> None:
    """
    Write a T4dataset 0.x scene: a lidar at 10 Hz whose key frames have a sample and a camera
    image, two boxes on the labelled frame and the point labels of that frame.

    The tokens are readable: ``sample2`` is the sample of frame 2, ``lidar2`` and ``cam2`` its
    frames. A frame between two key frames belongs to the sample of the key frame before, as
    the 0.x converter writes it.

    Args:
      scene_root: Directory of the scene, ``<dataset>/<scenario id>/<scenario version>``.
      num_frames: Number of lidar frames of the recording.
      key_frames: Indices of the lidar frames with a sample.
      labelled_frame: Key frame with the boxes and the point labels, None for neither.
    """

    (scene_root / "annotation").mkdir(parents=True)
    (scene_root / "data" / LIDAR_CHANNEL).mkdir(parents=True)
    (scene_root / "data" / CAMERA_CHANNEL).mkdir(parents=True)
    timestamps = [
        _START_MICROSECONDS + frame * _FRAME_PERIOD_MICROSECONDS for frame in range(num_frames)
    ]

    samples, sample_data, ego_poses = [], [], []
    for position, frame in enumerate(key_frames):
        samples.append(
            {
                "token": f"sample{frame}",
                "timestamp": timestamps[frame],
                "scene_token": "scene",
                "prev": f"sample{key_frames[position - 1]}" if position else "",
                "next": f"sample{key_frames[position + 1]}"
                if position + 1 < len(key_frames)
                else "",
            }
        )
    for frame in range(num_frames):
        lidar_frame(frame).tofile(scene_root / "data" / LIDAR_CHANNEL / f"{frame:05d}.pcd.bin")
        ego_poses.append(
            {
                "token": f"ego{frame}",
                "timestamp": timestamps[frame],
                "translation": [1.0 * frame, 0.0, 0.0],
                "rotation": _IDENTITY,
            }
        )
        # The sample of the last key frame at or before the frame, the first one before that
        sample_frame = max([key for key in key_frames if key <= frame], default=None)
        if sample_frame is None and key_frames:
            sample_frame = key_frames[0]
        sample_data.append(
            {
                "token": f"lidar{frame}",
                "sample_token": "" if sample_frame is None else f"sample{sample_frame}",
                "ego_pose_token": f"ego{frame}",
                "calibrated_sensor_token": "lidar_calibration",
                "filename": f"data/{LIDAR_CHANNEL}/{frame:05d}.pcd.bin",
                "fileformat": "pcd.bin",
                "width": 0,
                "height": 0,
                "timestamp": timestamps[frame],
                "is_key_frame": frame in key_frames,
                "prev": f"lidar{frame - 1}" if frame else "",
                "next": f"lidar{frame + 1}" if frame + 1 < num_frames else "",
            }
        )
    for position, frame in enumerate(key_frames):
        Image.new("RGB", IMAGE_SIZE, (40 * frame, 100, 200)).save(
            scene_root / "data" / CAMERA_CHANNEL / f"{frame:05d}.jpg"
        )
        sample_data.append(
            {
                "token": f"cam{frame}",
                "sample_token": f"sample{frame}",
                "ego_pose_token": f"ego{frame}",
                "calibrated_sensor_token": "camera_calibration",
                "filename": f"data/{CAMERA_CHANNEL}/{frame:05d}.jpg",
                "fileformat": "jpg",
                "width": IMAGE_SIZE[0],
                "height": IMAGE_SIZE[1],
                "timestamp": timestamps[frame],
                "is_key_frame": True,
                "prev": f"cam{key_frames[position - 1]}" if position else "",
                "next": f"cam{key_frames[position + 1]}" if position + 1 < len(key_frames) else "",
            }
        )

    categories = [
        {"token": name, "name": name, "description": "", "index": index}
        for index, name in enumerate(("unpainted", "car", "pedestrian"))
    ]
    instances, annotations, lidarseg = [], [], []
    if labelled_frame is not None:
        # car0 holds the first points of the frame, ped0 holds none. Sizes are width, length,
        # height.
        boxes = (
            ("car0", "car", [10.0, 0.0, 1.0], [2.0, 4.0, 2.0], NUM_POINTS_IN_CAR, 1),
            ("ped0", "pedestrian", [-20.0, 5.0, 1.0], [0.8, 0.8, 1.8], 3, 0),
        )
        for name, category, center, size, num_lidar_points, num_radar_points in boxes:
            # The boxes are stored in the global frame, the ego pose moves along x
            translation = [center[0] + 1.0 * labelled_frame, center[1], center[2]]
            instances.append(
                {
                    "token": name,
                    "category_token": category,
                    "instance_name": name,
                    "nbr_annotations": 1,
                    "first_annotation_token": f"annotation_{name}",
                    "last_annotation_token": f"annotation_{name}",
                }
            )
            annotations.append(
                {
                    "token": f"annotation_{name}",
                    "sample_token": f"sample{labelled_frame}",
                    "instance_token": name,
                    "attribute_tokens": ["moving"],
                    "visibility_token": "full",
                    "translation": translation,
                    "size": size,
                    "rotation": _IDENTITY,
                    "num_lidar_pts": num_lidar_points,
                    "num_radar_pts": num_radar_points,
                    "prev": "",
                    "next": "",
                }
            )
        labels = np.zeros(NUM_POINTS, dtype=np.uint8)
        labels[:NUM_POINTS_IN_CAR] = 1
        (scene_root / "lidarseg" / "annotation").mkdir(parents=True)
        labels.tofile(scene_root / "lidarseg" / "annotation" / f"{labelled_frame:05d}.bin")
        lidarseg.append(
            {
                "token": "lidarseg",
                "filename": f"lidarseg/annotation/{labelled_frame:05d}.bin",
                "sample_data_token": f"lidar{labelled_frame}",
            }
        )

    _write_table(scene_root, "sample", samples)
    _write_table(scene_root, "sample_data", sample_data)
    _write_table(scene_root, "ego_pose", ego_poses)
    _write_table(scene_root, "category", categories)
    _write_table(scene_root, "instance", instances)
    _write_table(scene_root, "sample_annotation", annotations)
    _write_table(scene_root, "lidarseg", lidarseg)
    _write_table(
        scene_root, "attribute", [{"token": "moving", "name": "moving", "description": ""}]
    )
    _write_table(scene_root, "visibility", [{"token": "full", "level": "full", "description": ""}])
    _write_table(
        scene_root,
        "sensor",
        [
            {"token": "lidar_sensor", "channel": LIDAR_CHANNEL, "modality": "lidar"},
            {"token": "camera_sensor", "channel": CAMERA_CHANNEL, "modality": "camera"},
        ],
    )
    _write_table(
        scene_root,
        "calibrated_sensor",
        [
            {
                "token": "lidar_calibration",
                "sensor_token": "lidar_sensor",
                "translation": [0.0, 0.0, 2.0],
                "rotation": _IDENTITY,
                "camera_intrinsic": [],
                "camera_distortion": [],
            },
            {
                "token": "camera_calibration",
                "sensor_token": "camera_sensor",
                "translation": [1.5, 0.0, 1.8],
                "rotation": [0.5, -0.5, 0.5, -0.5],
                "camera_intrinsic": [[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]],
                "camera_distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            },
        ],
    )
    _write_table(
        scene_root,
        "scene",
        [
            {
                "token": "scene",
                "name": "scene",
                "description": "",
                "log_token": "log",
                "nbr_samples": len(samples),
                "first_sample_token": samples[0]["token"] if samples else "",
                "last_sample_token": samples[-1]["token"] if samples else "",
            }
        ],
    )
    _write_table(
        scene_root,
        "log",
        [
            {
                "token": "log",
                "logfile": "",
                "vehicle": "test_vehicle",
                "data_captured": "2024-01-01",
                "location": "test_location",
            }
        ],
    )
    _write_table(scene_root, "map", [])
