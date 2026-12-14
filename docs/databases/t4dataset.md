---
icon: lucide/database
---

# T4Dataset

This module implements the database layer for the **T4** annotation format, built on top of the abstract base classes in the [database module](design.md).

## Summary

| Property     | Value                                                       |
| ------------ | ----------------------------------------------------------- |
| Format       | JSON (T4 annotation tables via `t4-devkit`)                 |
| Annotations  | 3D bounding boxes, 2D boxes on the camera images            |
| Modality     | Multiple LiDAR, cameras                                     |
| Dependencies | `t4-devkit`, `polars`, `numpy`                              |
| Input        | Scenario YAML files and T4 annotation directories           |
| Output       | Sequence of dataset rows saved as Parquet via Polars        |

## Module relationships

| Module                   | Role                                                                                                                                           | Depends on                                                                              |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `t4scenarios.py`         | `T4Scenarios` extends `Scenarios`: reads scenario YAML files and builds per-split scenario data                                                | `scenarios`                                                                             |
| `t4records_generator.py` | `T4RecordsGenerator` reads T4 annotations via `t4-devkit` and builds one `T4SampleRecord` per sample, or per lidar frame with `non_key_frames` | `scenarios`, `schemas`, `t4-devkit`                                                     |
| `t4sample_records.py`    | `T4SampleRecord` holds intermediate per-sample data and converts to the unified dataset row model                                              | `schemas`                                                                               |
| `t4dataset.py`           | `T4Dataset` extends `BaseDatabase`: orchestrates parallel record generation across scenarios                                                   | `base_database`, `t4scenarios`, `t4records_generator`, `scenarios`, `schemas`, `polars` |

```mermaid
classDiagram
    direction TB

    class polars {
        <<external>>
        DataFrame
        Schema
    }

    class t4_devkit {
        <<external>>
        T4Devkit
        Sample
        SampleData
        CalibratedSensor
    }

    class scenarios {
        <<databases>>
        Scenarios
        ScenarioData
        DatasetParams
    }

    class schemas {
        <<databases>>
        Dataset row model
        DatasetTableSchema
        LidarFrameDataModel
        LidarSourceDataModel
        CategoryMappingDataModel
        Box3DDataModel
        Box3DDatasetSchema
        FrameBasicMetadata
    }

    class BaseDatabase {
        <<databases>>
        get_polars_schema()
        get_unique_scenario_data()
        process_scenario_records()
    }

    class T4Scenarios {
        build_scenarios()
        _build_scenario_data()
        _build_scenario_splits()
    }

    class T4RecordsGenerator {
        generate_dataset_records()
        extract_t4_sample_record()
        _extract_lidar_frame()
        _extract_lidar_sweeps()
        _extract_lidar_sources()
        _extract_category_mapping()
    }

    class T4SampleRecord {
        to_dataset_record()
    }

    class T4Dataset {
        process_scenario_records()
        _run_t4records_generator()
    }

    T4Scenarios --|> scenarios : extends Scenarios

    T4Dataset --|> BaseDatabase : extends
    T4Dataset --> T4Scenarios : scenario groups
    T4Dataset --> T4RecordsGenerator : creates per scenario
    T4Dataset --> polars : writes Parquet via DataFrame

    T4RecordsGenerator --> T4Scenarios : reads ScenarioData
    T4RecordsGenerator --> T4SampleRecord : builds per sample or lidar frame
    T4RecordsGenerator --> schemas : uses FrameBasicMetadata, LidarFrameDataModel, ...
    T4RecordsGenerator --> t4_devkit : reads T4 annotations

    T4SampleRecord --> schemas : converts to dataset row model

    T4Dataset --> schemas : record.to_dictionary() to Parquet
    schemas --> polars : DataFrame with DatasetTableSchema
```

## Output table schema

`T4Dataset.process_scenario_records()` produces a list of `DatasetRecord` objects and persists them as a Polars `DataFrame` written to Parquet. For the complete table layout and nested struct definitions, see [Dataset Schema](schemas.md).

Each row corresponds to one `DatasetRecord` (a frozen Pydantic model). The Parquet file is cached under the database's `cache_path` with a filename derived from the database hash for reproducibility.

## 2D boxes

A T4 database reads the 2D boxes of the `object_ann` table only when it sets `box2d_pipelines`. `t4dataset_common.yaml` leaves it null, so the 3D and segmentation databases store `boxes_2d` as null: the table of a scene may cover only some cameras or classes, as a table of debris on one camera does. A 2D detection database whose scenes are annotated on every camera adds `t4dataset/box2d_pipelines@box2d_pipelines: default_box2d_pipelines` to its defaults, after `t4dataset/t4dataset_common@_here_`: placed before it, the `box2d_pipelines: null` of the common config overrides it and the database reads no 2D boxes.

There, a scene whose `object_ann.json` holds at least one 2D box fills `boxes_2d` with its boxes on the camera keyframes of each sample. A scene without 2D boxes, because it has no `object_ann.json` or an empty one, leaves `boxes_2d` null. Every keyframe of an annotated scene counts as annotated on every camera, so a sample without boxes gets an empty list. A sample with no camera frame at its time has no image to hold boxes, so it gets null too, and a 2D box on such a sample raises.

- A box takes the category of its own `object_ann.category_token`, not the category of its instance: a scene may name instances its instance table does not list, or give a 2D box another category than the 3D box of its instance. The category is read from the `category.json` of the `annotation/` directory, which these tokens point into; `box_annotation_dir` applies to the 3D boxes only.
- A box on an image frame that is not a camera keyframe of its sample, or past the size of its image, raises with its annotation token. A box is not clipped.
- The boxes then go through the `box2d_pipelines` of the database, as the 3D boxes go through `box3d_pipelines`. The default, `configs/database/t4dataset/box2d_pipelines/default_box2d_pipelines.yaml`, resolves the raw names with the vocabulary of the database: a name it maps to null drops its box, and a name it does not list raises. The pipelines are part of the database hash.

## Implementation

| Path                                                     | Description                                                      |
| -------------------------------------------------------- | -----------------------------------------------------------------|
| `autoware_ml/databases/t4dataset/t4scenarios.py`         | T4 scenario YAML parsing and split construction                  |
| `autoware_ml/databases/t4dataset/t4records_generator.py` | T4 annotation reading and per-sample extraction                  |
| `autoware_ml/databases/t4dataset/t4sample_records.py`    | Intermediate `T4SampleRecord` to unified dataset row conversion  |
| `autoware_ml/databases/t4dataset/t4dataset.py`           | T4 database orchestration with parallel processing               |
| `autoware_ml/databases/box2d_pipelines/`                 | Pipelines over the 2D boxes of a sample, `Box2DLabelResolver`    |

## Acknowledgment

T4Dataset is based on the nuScenes dataset schema.

<!-- cspell:ignore Bankiti Liong Krishnan Baldan Beijbom Vora -->
- Repository: <https://github.com/nutonomy/nuscenes-devkit>
- License: Apache 2.0
- Paper: Caesar, H., Bankiti, V., Lang, A. H., Vora, S., Liong, V. E., Xu, Q., Krishnan, A., Pan, Y., Baldan, G., and Beijbom, O. "nuScenes: A Multimodal Dataset for Autonomous Driving." CVPR, 2020.
