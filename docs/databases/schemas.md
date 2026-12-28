---
icon: lucide/table
---

# Dataset Schema

The output schema lives in the `autoware_ml/databases/schemas/` package. It is split into a top-level table definition and reusable nested data models that can be shared across dataset families. Every database implementation emits `Sequence[DatasetRecord]` from `process_scenario_records()` and persists rows as a Polars `DataFrame` (typically Parquet) using `DatasetTableSchema`.

## Base building blocks (`base_schemas.py`)

- **`DatasetTableColumn`** - a `NamedTuple` pairing a column name with a Polars data type.
- **`BaseFieldSchema`** - base class for nested struct schemas. Subclasses declare `DatasetTableColumn` attributes and expose `to_polars_field_schema()` to produce `pl.Field` definitions for struct columns.
- **`DataModelInterface`** - abstract interface requiring `to_dictionary()` and `load_from_dictionary()` so every Pydantic data model can round-trip through a Polars `DataFrame`.

## Top-level table (`dataset_schemas.py`)

- **`DatasetTableSchema`** - a frozen dataclass whose class-level attributes are `DatasetTableColumn` entries. Call `DatasetTableSchema.to_polars_schema()` to get a `pl.Schema` for constructing or validating a Polars `DataFrame`.
- **`DatasetRecord`** - a frozen Pydantic model (implementing `DataModelInterface`) representing a single row. One record is emitted per sample/frame by `process_scenario_records()`.

```python
class DatasetTableSchema:
    # Basic metadata
    SCENARIO_ID = DatasetTableColumn("scenario_id", pl.String)
    SAMPLE_ID = DatasetTableColumn("sample_id", pl.String)
    SAMPLE_INDEX = DatasetTableColumn("sample_index", pl.Int32)
    TIMESTAMP_SECONDS = DatasetTableColumn("timestamp_seconds", pl.Float64)
    LOCATION = DatasetTableColumn("location", pl.String)
    VEHICLE_TYPE = DatasetTableColumn("vehicle_type", pl.String)
    SCENARIO_NAME = DatasetTableColumn("scenario_name", pl.String)

    # Nested sensor data columns
    LIDAR_FRAMES = DatasetTableColumn("lidar_frames", pl.List(pl.Struct(...)))
    LIDAR_SOURCES = DatasetTableColumn("lidar_sources", pl.List(pl.Struct(...)))
    # Annotation fields
    CATEGORY_MAPPING = DatasetTableColumn("category_mapping", pl.Struct(...))
    BOXES_3D = DatasetTableColumn("boxes_3d", pl.List(pl.Struct(...)))
    BOXES_2D = DatasetTableColumn("boxes_2d", pl.List(pl.Struct(...)))
    # Motion forecasting
    MOTION = DatasetTableColumn("motion", pl.Struct(...))

    @classmethod
    def to_polars_schema(cls) -> pl.Schema: ...

class DatasetRecord(BaseModel, DataModelInterface):
    scenario_id: str
    sample_id: str
    sample_index: int
    timestamp_seconds: float
    location: str | None
    vehicle_type: str | None
    scenario_name: str
    lidar_frames: Sequence[LidarFrameDataModel]
    lidar_sources: Sequence[LidarSourceDataModel] | None
    category_mapping: CategoryMappingDataModel | None
    boxes_3d: Sequence[Box3DDataModel] | None
    boxes_2d: Sequence[Box2DDataModel] | None
    motion: MotionDataModel | None = None

    def to_dictionary(self) -> Mapping[str, Any]: ...
    @classmethod
    def load_from_dictionary(cls, data_model: Mapping[str, Any]) -> DatasetRecord: ...
```

## Top-level columns

| Column              | Python type                              | Polars type    | Description                                        |
| ------------------- | ---------------------------------------- | -------------- | -------------------------------------------------- |
| `scenario_id`       | `str`                                    | `String`       | Unique identifier of the driving scenario          |
| `sample_id`         | `str`                                    | `String`       | Unique identifier of the individual sample/frame   |
| `sample_index`      | `int`                                    | `Int32`        | Zero-based index of the sample within the scenario |
| `timestamp_seconds` | `float`                                  | `Float64`      | Sample timestamp in seconds                        |
| `location`          | `str \| None`                            | `String`       | Geographic location where the data was captured    |
| `vehicle_type`      | `str \| None`                            | `String`       | Type of vehicle used for data collection           |
| `scenario_name`     | `str`                                    | `String`       | Human-readable name of the scenario scene          |
| `lidar_frames`      | `Sequence[LidarFrameDataModel]`          | `List(Struct)` | Keyframe and sweep LiDAR frame metadata per sample |
| `lidar_sources`     | `Sequence[LidarSourceDataModel] \| None` | `List(Struct)` | Per-sensor calibration metadata for LiDAR sources  |
| `category_mapping`  | `CategoryMappingDataModel \| None`       | `Struct`       | Mapping between category names and indices         |
| `boxes_3d`          | `Sequence[Box3DDataModel] \| None`       | `List(Struct)` | 3D box annotations for the sample/frame            |
| `boxes_2d`          | `Sequence[Box2DDataModel] \| None`       | `List(Struct)` | 2D boxes on the camera images of the sample        |
| `motion`            | `MotionDataModel \| None`                | `Struct`       | Source and window of a motion forecasting scenario |

### `lidar_frames` struct fields

Each list entry is a `LidarFrameDataModel` covering the main frame of the record or one of its
sweeps:

| Field                                          | Polars type           | Description                                                    |
| ---------------------------------------------- | --------------------- | -------------------------------------------------------------- |
| `lidar_frame_id`                               | `String`              | Sample-data token for this frame                               |
| `lidar_keyframe`                               | `Boolean`             | Whether the dataset annotates this frame                       |
| `lidar_sensor_id`                              | `String`              | Calibrated-sensor token                                        |
| `lidar_sensor_channel_name`                    | `String`              | LiDAR channel name (e.g. `LIDAR_TOP`)                          |
| `lidar_timestamp_seconds`                      | `Float64`             | Frame timestamp in seconds                                     |
| `lidar_pointcloud_relative_path`               | `String`              | Point cloud file path, relative to the database root           |
| `lidar_pointcloud_source_relative_path`        | `String`              | Per-point source index path, relative to the root (or null)    |
| `lidar_pointcloud_num_features`                | `Int32`               | Number of features per point (configured on the database)      |
| `box3d_coordinate_to_ego_pose_matrix`          | `Array(Float32, 4x4)` | Transform from the `box3d_coordinate` frame to the ego pose    |
| `lidar_frame_ego_pose_to_global_matrix`        | `Array(Float32, 4x4)` | Ego-to-global transform for this frame                         |
| `lidar_sensor_to_lidar_sweep_matrix`           | `Array(Float32, 4x4)` | Transform from the current point file to this point file       |
| `box3d_coordinate_to_lidar_sensor_matrix`      | `Array(Float32, 4x4)` | `box3d_coordinate` frame at the time of this frame to its file |
| `lidar_pointcloud_semantic_mask_relative_path` | `String`              | LiDAR segmentation mask path, relative to the root (or null)   |
| `lidar_pointcloud_t4pack_frame`                | `Struct`              | Location in its t4pack file (or null), see below               |

The parquet has one frame: the boxes, the lidar to camera projections,
`box3d_coordinate_to_ego_pose_matrix` and `box3d_coordinate_to_lidar_sensor_matrix` start from it.
For the T4 databases it is the frame of the merged cloud, base_link, which is also the frame of the
point files, so `box3d_coordinate_to_lidar_sensor_matrix` is the identity. The nuScenes database
chooses it with `box3d_coordinate`:

| `box3d_coordinate` | Frame of the parquet                                                       |
| ------------------ | -------------------------------------------------------------------------- |
| `lidar_forward`    | Sensor frame of `LIDAR_TOP` turned to x forward and y left, origin unmoved |
| `ego`              | Ego frame: x forward from the rear axle on the ground, as base_link        |

Both give nuScenes the axes of the T4 databases. Only `ego` also shares their origin, so a model
trained on both with one `point_cloud_range` needs `ego`: `lidar_forward` keeps the origin and the
tilt of LIDAR_TOP, about 1.84 m above the ground. No record is kept in the sensor frame the point
clouds are stored in, x right and y forward. A turn of the
frame moves the center, the yaw and the velocity of a box and leaves its length and width
alone. Every lidar frame of a record declares the way to the sensor frame of its point file in
`box3d_coordinate_to_lidar_sensor_matrix`, and the point loaders move the points into the frame of
the parquet. The matrix of a lidar frame starts from the frame of the parquet at the time of that
lidar frame, so only the one of the current lidar frame starts from the frame of the boxes. The
sweep transforms stay between the sensor frames of the point files: a sweep reaches the frame of
the boxes by the inverse of the product of its `lidar_sensor_to_lidar_sweep_matrix` and the
`box3d_coordinate_to_lidar_sensor_matrix` of the current lidar frame.

Every bound a task gives in the frame of its points follows `box3d_coordinate`. The bundled
nuScenes task configs assume `lidar_forward`: their z range is about the lidar, and the ego box is
`ego/renault_zoe`. A database in the `ego` frame takes `ego/renault_zoe_ego` and a z range from
the ground.

Every blob path of a record (point clouds, source indexes, semantic masks and the
`image_relative_path` of the image frames) is stored relative to the root of the database that
generated the records. Each records generator strips its own root, so a T4 path starts at the
scene directory, `<db>/<scene_uuid>/<version>/data/...`, and a nuScenes path at `samples/` or
`sweeps/`. The dataset joins the stored path onto its own `database_root_path` when it reads
the record, so a cached table stays valid when the database is mounted under another root.

`lidar_pointcloud_t4pack_frame` holds `offset` and `size` (`Int64`, the byte range of the
compressed frame), `num_points` (`Int64`) and `dtypes` (`List(String)`, the t4pack type of every
column). It is filled when the scene keeps the frames of the channel in a t4pack file, see
[Packed LiDAR frames](design.md#packed-lidar-frames).

### `lidar_sources` struct fields

Each list entry is a `LidarSourceDataModel` describing one LiDAR sensor in the scene:

| Field          | Polars type           | Description               |
| -------------- | --------------------- | ------------------------- |
| `channel_name` | `String`              | Sensor channel name       |
| `sensor_token` | `String`              | Sensor token              |
| `translation`  | `Array(Float32, 3)`   | Sensor translation vector |
| `rotation`     | `Array(Float32, 3x3)` | Sensor rotation matrix    |

### `category_mapping` struct fields

| Field              | Polars type     | Description                         |
| ------------------ | --------------- | ----------------------------------- |
| `category_names`   | `List(String)`  | Ordered list of category names      |
| `category_indices` | `List(Int32)`   | Corresponding category index values |

## Nested data models

| Module                    | Schema class                   | Data model                 | Purpose                                                 |
| ------------------------- | ------------------------------ | -------------------------- | ------------------------------------------------------- |
| `lidar_frames.py`         | `LidarFrameDatasetSchema`      | `LidarFrameDataModel`      | Point cloud paths, poses, and sweep transforms          |
| `lidar_sources.py`        | `LidarSourceDatasetSchema`     | `LidarSourceDataModel`     | LiDAR sensor channel name, token, and extrinsics        |
| `category_mapping.py`     | `CategoryMappingDatasetSchema` | `CategoryMappingDataModel` | Parallel lists of category names and indices            |
| `motion.py`               | `MotionDatasetSchema`          | `MotionDataModel`          | Source and time window of a forecasting scenario        |
| `box3d_schemas.py`        | `Box3DDatasetSchema`           | `Box3DDataModel`           | Per-object 3D box parameters and metadata               |
| `box2d_schemas.py`        | `Box2DDatasetSchema`           | `Box2DDataModel`           | Per-object 2D box extent on a camera image and metadata |
| `frame_basic_metadata.py` | —                              | `FrameBasicMetadata`       | Shared per-frame metadata used during record generation |

### `boxes_3d` struct fields

Each list entry is a `Box3DDataModel` with the following struct fields:

| Field                      | Polars type          | Description                                                                                                                                                                                                    |
| -------------------------- | -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `box3d_params`             | `Array(Float32, 10)` | 3D box vector in `Box3DFieldIndex` order: `(x, y, z, l, w, h, yaw, vx, vy, vz)`                                                                                                                                |
| `box3d_instance_id`        | `String`             | Instance token of the box's object, equal in every frame of a scene and unique within a frame. Loading hashes it into the integer id of the box (`gt_bboxes_instance_ids` of the batch, -1 for a padding slot) |
| `box3d_dataset_label_name` | `String`             | Original dataset label name                                                                                                                                                                                    |
| `box3d_label_name`         | `String`             | Fine label name, resolved to the class of the model when a sample loads                                                                                                                                        |
| `box3d_num_lidar_points`   | `Int32`              | Number of LiDAR points in the box                                                                                                                                                                              |
| `box3d_num_radar_points`   | `Int32`              | Number of radar points in the box                                                                                                                                                                              |
| `box3d_valid`              | `Boolean`            | Validity flag for this annotation                                                                                                                                                                              |
| `box3d_attributes`         | `List(String)`       | Attribute tags associated with this box                                                                                                                                                                        |
| `box3d_coordinate`         | `String`             | Frame of the parquet the box is in: `LIDAR_COMMON` for the merged cloud of a T4 database, `LIDAR_FORWARD` for the nuScenes lidar turned to x forward, `EGO` for the ego frame                                  |

### `boxes_2d` struct fields

Each list entry is a `Box2DDataModel` with the struct fields below.

- **Null or empty**: the column is null when no 2D annotations are available for the sample, because its scene has none or the sample has no camera frame at its time. It is an empty list when they are available but no box is on the images of the sample. Each database documents when it provides them.
- **Image frame**: a record with `boxes_2d`, even an empty list, is refused when it has no image frames of the sample time `image_frames[0]`, or when a box names an image frame that is not one of them.
- **Extent**: a box is refused when its extent is not four values, is not finite or past the float32 range, or is inverted. A box of zero width or height is kept as given.

| Field                      | Polars type         | Description                                                                                                                                         |
| -------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `box2d_params`             | `Array(Float32, 4)` | Box extent `(x_min, y_min, x_max, y_max)` in pixels of the image the frame names, as the dataset stores it, the leading fields of `Box2DFieldIndex` |
| `box2d_image_frame_id`     | `String`            | `image_frame_id` of the frame of the sample time the box is drawn on, in `image_frames[0]`, which names its camera                                  |
| `box2d_annotation_id`      | `String`            | Identifier of the annotation in the dataset the box comes from                                                                                      |
| `box2d_instance_id`        | `String`            | Instance identifier as the dataset gives it, never looked up                                                                                        |
| `box2d_dataset_label_name` | `String`            | Original dataset label name                                                                                                                         |
| `box2d_label_name`         | `String`            | Fine label name, for a task to resolve to its class index                                                                                           |
| `box2d_attributes`         | `List(String)`      | Attribute tags associated with this box, sorted                                                                                                     |

### `motion` struct fields

One record per motion forecasting sample. The tracks and the map are not stored in the struct; they are read at sample time, the way point clouds are loaded. A scenario dataset such as Argoverse 2 names its tracks and map files relative to the database root, a recording dataset such as T4Dataset leaves the paths null and serves the boxes of the frame records of the window as tracks. The column is null for the records of a perception database.

| Field                  | Polars type | Description                                                                                         |
| ---------------------- | ----------- | --------------------------------------------------------------------------------------------------- |
| `dataset_format`       | `String`    | `DatasetFormat` value naming the dataset family, which fixes the reader and which fields are set    |
| `tracks_relative_path` | `String`    | Agent tracks file of the scenario, null for a recording dataset whose tracks are its frame records  |
| `map_relative_path`    | `String`    | Vector map file of the scenario, null for a recording dataset whose map comes from the map provider |
| `scenario_key`         | `String`    | Key of the scenario inside a container file of several scenarios, null when it has its own files    |
| `focal_track_id`       | `String`    | Identifier of the focal agent, null when the scenario has none                                      |
| `first_step_index`     | `Int32`     | Index of the first step of the window inside the source, 0 when the source is the window            |
| `current_step_index`   | `Int32`     | Index of the current step; steps up to it are observed, steps after it are the future               |
| `num_steps`            | `Int32`     | Number of steps in the window                                                                       |
| `step_seconds`         | `Float64`   | Period between two steps in seconds                                                                 |
| `num_tracks`           | `Int32`     | Number of agent tracks in the window                                                                |

Each nested module follows the same pattern: a `*DatasetSchema` class defines the Polars struct layout, and a matching `*DataModel` Pydantic class implements `DataModelInterface` for serialization. `DatasetRecord.to_dictionary()` delegates to these nested models when writing Parquet; `DatasetRecord.load_from_dictionary()` reconstructs them when reading back.

`DatasetTableSchema`, `DatasetRecord`, and every nested schema/data-model pair are kept in sync. When adding new columns/fields (e.g. 3D bounding boxes), add entries to the relevant `*DatasetSchema` and `*DataModel`, then wire the new column into `DatasetTableSchema` and `DatasetRecord`.

## Extending the schema

| Extension            | How                                                                                                                                      |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| New top-level column | Add a `*DatasetSchema`/`*DataModel` pair (or extend an existing one), then wire the column into `DatasetTableSchema` and `DatasetRecord` |
| New struct field     | Add matching entries to the relevant `*DatasetSchema` and `*DataModel` classes                                                           |

See [T4Dataset](t4dataset.md) for a concrete example of how these schemas are populated from T4 annotations.

## Implementation

| Path                                                    | Description                                                   |
| ------------------------------------------------------- | ------------------------------------------------------------- |
| `autoware_ml/databases/schemas/base_schemas.py`         | `DatasetTableColumn`, `BaseFieldSchema`, `DataModelInterface` |
| `autoware_ml/databases/schemas/dataset_schemas.py`      | `DatasetRecord` and `DatasetTableSchema`                      |
| `autoware_ml/databases/schemas/lidar_frames.py`         | LiDAR frame struct schema and data model                      |
| `autoware_ml/databases/schemas/lidar_sources.py`        | LiDAR source struct schema and data model                     |
| `autoware_ml/databases/schemas/category_mapping.py`     | Category mapping struct schema and data model                 |
| `autoware_ml/databases/schemas/box3d_schemas.py`        | 3D box struct schema and data model                           |
| `autoware_ml/databases/schemas/box2d_schemas.py`        | 2D box struct schema and data model                           |
| `autoware_ml/databases/schemas/motion.py`               | Motion struct schema and data model                           |
| `autoware_ml/databases/schemas/frame_basic_metadata.py` | Shared per-frame metadata model                               |
