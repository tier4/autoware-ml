---
icon: lucide/database
---

# Database Design

The database module provides a layered architecture for describing annotation databases and generating dataset records. A shared protocol and base class sit at the top, with dataset-family-specific implementations underneath. Scenario metadata (splits, versions, sampling parameters) is modelled as immutable Pydantic objects so that every database instance is fully hashable and cacheable.

## Architecture Overview

```mermaid
classDiagram
    direction TB

    class DataModule {
        <<datamodule>>
        prepare_data()
        setup()
    }

    class DatabaseInterface {
        <<Protocol>>
        version
        scenarios
        cache_path
        load_scenario_records()
        process_scenario_records()
    }

    class BaseDatabase {
        get_polars_schema()
        get_main_database_scenario_data()
        get_unique_scenario_data()
        process_scenario_records()
    }

    class scenarios {
        DatasetParams
        ScenarioData
        Scenarios
    }

    class schemas {
        <<package>>
        DatasetRecord
        DatasetTableSchema
        DataModelInterface
        LidarFrameDataModel
        LidarSourceDataModel
        CategoryMappingDataModel
        Box3DDataModel
        Box3DDatasetSchema
    }

    class polars {
        <<external>>
        DataFrame
        Schema
    }

    class ConcreteDatabase {
        <<dataset-specific>>
        process_scenario_records()
    }

    class TrainingInference {
        <<downstream>>
        train()
        evaluate()
        predict()
    }

    DataModule --> DatabaseInterface : prepare_data() builds the record tables

    DatabaseInterface ..> scenarios : uses Scenarios, ScenarioData
    DatabaseInterface --> schemas : process_scenario_records()

    BaseDatabase ..|> DatabaseInterface : satisfies
    ConcreteDatabase --|> BaseDatabase : extends

    schemas --> TrainingInference : Sequence[DatasetRecord] consumed by

    schemas ..> polars : uses pl.DataType, pl.Schema
```

## Core Components

### DatabaseInterface

`DatabaseInterface` is the protocol that every database implementation must satisfy. It defines the contract for version metadata, scenario access, and record generation:

```python
class DatabaseInterface(Protocol):
    @property
    def version(self) -> str: ...

    @property
    def scenarios(self) -> MappingProxyType[str, Scenarios]: ...

    def get_unique_scenario_data(self) -> MappingProxyType[str, ScenarioData]: ...
    def load_scenario_records(self) -> Sequence[DatasetRecord]: ...
    def process_scenario_records(self) -> None: ...
```

All concrete databases are accessed through this protocol, ensuring downstream code (training, evaluation) never depends on a specific dataset format.

### BaseDatabase

`BaseDatabase` provides the shared implementation of `DatabaseInterface`. It handles initialization from version and paths, caching directory creation, Polars schema retrieval, and deduplicating scenario data across groups:

```python
class BaseDatabase:
    def __init__(
        self,
        version: str,
        root_path: str,
        cache_path: str,
        cache_file_prefix_name: str,
        num_workers: int,
        vocabulary: LabelVocabulary,
        box3d_pipelines: Sequence[Box3DPipeline] | None = None,
        lidar_intensity_scale: float | None = None,
        lidar_pointcloud_num_features: int | None = None,
    ) -> None:
        ...

    def get_polars_schema(self) -> pl.Schema: ...
    def get_unique_scenario_data(self) -> MappingProxyType[str, ScenarioData]: ...
    def process_scenario_records(self) -> None:
        raise NotImplementedError("Subclasses must implement process_scenario_records method!")
```

To add a new dataset family, subclass `BaseDatabase` and implement `process_scenario_records()`. See [T4Dataset](t4dataset.md) for a concrete example. A database without point clouds or boxes leaves `box3d_pipelines` and the lidar settings at their default `None`; they then render as `None` in its hash fields.

### Scenarios

The `scenarios` module models scenario metadata as immutable Pydantic objects. `DatasetParams` captures per-dataset preprocessing parameters, `ScenarioData` uniquely identifies a single scenario with its version and sampling settings, and `Scenarios` is the abstract base that concrete implementations extend to parse scenario configs based on a dataset:

```python
class DatasetParams(BaseModel):
    dataset_name: str
    sample_steps: int
    require_semantic_mask: bool = False
    category_aliases: CategoryAliases = CategoryAliases()
    non_key_frames: bool = False  # also serve the frames between scored key frames, unannotated

class ScenarioData(BaseModel):
    dataset_params: DatasetParams
    scenario_id: str
    scenario_version: str
    vehicle_type: str | None = None
    location: str | None = None

class Scenarios(BaseModel):
    scenario_root_path: Path
    dataset_params: Sequence[DatasetParams]
    scenario_data: Mapping[SplitType, Sequence[ScenarioData]] | None = None

    @model_validator(mode="after")
    def build_scenarios(self) -> Scenarios:
        raise NotImplementedError("Subclasses must implement build_scenarios!")
```

### Schema

`process_scenario_records()` — Process scenarios/samples from a database to a parquet file and save it. `BaseDatabase.get_polars_schema()` delegates to `DatasetTableSchema` so records can be serialized to Parquet via `DatasetRecord.to_dictionary()`.

The schema is defined in the `autoware_ml/databases/schemas/` package and covers basic frame metadata, nested LiDAR structs, and annotation fields such as category mapping and 3D boxes. The 3D box payload is modeled by `Box3DDataModel` with its struct layout defined in `Box3DDatasetSchema`, and is stored in the top-level `boxes_3d` list column. See [Dataset Schema](schemas.md) for the full column layout, nested data models, and extension guide.

### Label sets, category aliases and dataset options

A dataset may be annotated at a coarser specification than the classes a model trains: an
older annotation specification may label `manmade` for what the trained classes split into
buildings, poles, signs and barriers. A taxonomy declares such coarser labels as `class_sets`,
each a *label set*: a name for at least two of its classes. A fine label mapped to a label set
says that a point belongs to one of the set's classes, but not to which one.

- Its points get the label index `num_classes + k` for the set at position `k`.
- The segmentation head trains them on the summed probability of the set's classes (cross
  entropy of the marginal, also after the voxel reduction of the targets) and leaves them out
  of the Lovasz term.
- Every metric skips them, because their index is outside the class range.

So the dataset supervises exactly what it knows instead of forcing a guess.

Raw category names are shared across datasets, but their meaning is not: `sidewalk` in an
older specification may still contain the curbs, in a newer one not. A dataset's
`DatasetParams.category_aliases` renames such raw names of the semantic mask categories
(`sidewalk` to `legacy_sidewalk`) when its record table is generated; box category names are
not renamed. The vocabulary lists the renamed categories as fine names of their own, and the
taxonomy maps them to the class or label set they mean there. A dataset with aliases therefore
needs a vocabulary that lists them. An alias key may be absent from some scenes of the dataset,
but generating the records fails when it names no mask category in any of them, so a misspelt
key does not silently keep the old meaning.

`DatasetParams` has one more dataset option, `require_semantic_mask`: keep only the samples
whose LiDAR frame has a semantic mask, for a dataset labelled at a lower rate than it was
recorded. The labelled samples are selected first and `sample_steps` strides over them, so a
stride does not miss the labelled frames. A scenario that contributes no records, because its
scene has no samples or, with this option, no labelled sample, fails record generation with
the dataset and scenario named: a scene listed in a split must contribute to it, so fix the
scenario list instead of letting the split shrink. Only the T4Dataset records generator reads
the dataset options; the nuScenes and Argoverse 2 scenarios reject an option set away from its
default.

The dataset options enter the database hash only when they differ from their defaults, so the
record tables of every other database keep their hash. The label sets do not enter it: the
taxonomy is not one of the database `hash_fields`, and the records store the raw (renamed)
category names, which the taxonomy resolves when the records are read.

### Packed LiDAR frames

A scene may keep the frames of a LiDAR channel, `data/<channel>/*.pcd.bin`, as one
`data/<channel>.pack` file (t4pack v1: every frame compressed on its own with zstd over its
columns, plus a frame index). Packs are written by the data processing tools; autoware-ml only
reads them.

When a scene has a pack, record generation reads its index once and stores the location of every
frame and sweep in `lidar_pointcloud_t4pack_frame`. `lidar_pointcloud_relative_path` keeps the
path of the loose file, so the pack is found next to it. `LoadPointsFromFile` and
`LoadMultiSweepPointsFromFile` choose the file format with `pcd_file_format`, a
`PCDFileFormat` from `autoware_ml.types.dataset`:

| `pcd_file_format` | Reads                                                                                                                     |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `auto` (default)  | the Parquet file when the record has a frame index, else the pack when it has a pack location, else the `.pcd.bin` file   |
| `bin`             | the `.pcd.bin` file of every frame                                                                                        |
| `t4pack`          | the pack of every frame; fails on a record without a pack location                                                        |
| `parquet`         | the Parquet file of the channel of a [T4dataset 1.0 scene](#t4dataset-10-scenes); fails on a record without a frame index |

Every format returns the same points. A pack is read one byte range per frame. In a Hydra config:

```yaml
- _target_: autoware_ml.transforms.multi_task.point_cloud.loading.LoadPointsFromFile
  pcd_file_format:
    _target_: autoware_ml.types.dataset.PCDFileFormat
    _args_: [t4pack]
```

See `autoware_ml/databases/t4pack/t4pack.py`.

### T4dataset 1.0 scenes

T4dataset 1.0 keeps every frame of a sensor channel in one file (a Parquet file per LiDAR
channel, one for its point labels, a video per camera) and addresses a frame by its index. The
format is specified in the [t4-devkit documentation](https://tier4.github.io/t4-devkit/), and
t4-devkit reads the files. It also loads a 0.x scene as 1.0 records, so one records generator
serves both formats.

What the database adds:

- The records carry the index in `lidar_pointcloud_frame_index` and `image_frame_index`, and
  the path columns name the file of the channel. The same transforms then load the frames.
- The loaders rebuild the float32 point matrix of the 0.x layout from the named columns. A
  ring column the migration dropped, because it held `-1` on every point, is filled back.
- The annotated samples are the ones whose LiDAR frame is a key frame: the sample table lists
  a sample for every frame of the recording.
- The key frame flag of a 0.x frame is read from the 0.x table. t4-devkit also marks a 0.x
  frame that only has point labels as a key frame, which would turn a labelled sweep into a
  sample without boxes. A scene migrated to 1.0 has only the flag the migration wrote.
- A camera frame marked invalid is left out of the records and counted in the log. A sample
  holds the frame of every channel, also one with a sensor drop or a synchronization failure.
- A box whose LiDAR point count is null (not counted) gets its points counted from the frame.
  The number of boxes counted is logged per scenario.
- The lidar source of a 0.x scene keeps its 0.x sensor token, which the per-point source
  index files are keyed by. A 1.0 frame names no such file, so a dataset that serves single
  lidar sources (`lidar_sources`) rejects a 1.0 scene.
- The distortion model is derived from the number of coefficients, so an `equidistant`
  (fisheye) camera is not supported yet.

The database hash includes the installed t4-devkit, since another devkit can load the same
scene as other records.

See `autoware_ml/databases/t4channel/channel_files.py`.

### Record Generation

There is no separate generation entrypoint. A task config composes its database from the
`database` config group, Hydra instantiates it, and the datamodule builds the record
table of every database that has no cache yet in `prepare_data()`, which Lightning calls once
on the main node before `setup()`:

```python
def prepare_data(self) -> None:
    for database in self.databases():
        database.process_scenario_records()
```

So the first `train` or `test` run over a database generates its records, and later runs load
the cached table. Override the generation parameters from the command line with Hydra syntax:

```bash
autoware-ml train --config-name <task>/<model>/<config> database.num_workers=32
```

The table is written under `cache_root_path`, `AUTOWARE_ML_CACHE_PATH` of `.env` or `.cache` of
the repository root, as `<cache_path>/<cache_file_prefix_name>_<database_hash>.parquet`. The
hash covers the scenario lists and every field that changes the records, so a changed database
writes a new table next to the old one. See [Configuration Guide](../user-guide/configuration.md) for the path keys.

## Extending the Database

| Extension Point      | How                                                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------ |
| New dataset family   | Subclass `BaseDatabase`, implement `process_scenario_records()`, register in a Hydra config                  |
| New scenario format  | Subclass `Scenarios`, implement `build_scenarios()` to parse format-specific YAML                            |
| New schema columns   | See [Dataset Schema](schemas.md)                                                                             |

## Implementation

| Path                                          | Description                                           |
| --------------------------------------------- | ----------------------------------------------------- |
| `autoware_ml/databases/schemas/`              | Dataset schema package — see [schemas.md](schemas.md) |
| `autoware_ml/databases/scenarios.py`          | `ScenarioData`, `DatasetParams`, `Scenarios`          |
| `autoware_ml/databases/database_interface.py` | `DatabaseInterface` protocol                          |
| `autoware_ml/databases/base_database.py`      | Shared `BaseDatabase` implementation                  |
| `autoware_ml/datamodule/data_module.py`       | `prepare_data()` builds the record tables             |
| `autoware_ml/configs/database/`               | Bundled database configs                              |
