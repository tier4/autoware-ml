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
| Modality     | Multiple LiDAR (+ cameras in source data, not yet exported) |
| Dependencies | `t4-devkit`, `polars`, `numpy`                              |
| Input        | Scenario YAML files and T4 annotation directories           |
| Output       | Sequence of dataset rows saved as Parquet via Polars        |

## Module relationships

| Module                   | Role                                                                                              | Depends on                                                                              |
| ------------------------ | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `t4scenarios.py`         | `T4Scenarios` extends `Scenarios`: reads scenario YAML files and builds per-split scenario data   | `scenarios`                                                                             |
| `t4records_generator.py` | `T4RecordsGenerator` reads T4 annotations via `t4-devkit` and builds `T4SampleRecord` per sample  | `scenarios`, `schemas`, `t4-devkit`                                                     |
| `t4sample_records.py`    | `T4SampleRecord` holds intermediate per-sample data and converts to the unified dataset row model | `schemas`                                                                               |
| `t4dataset.py`           | `T4Dataset` extends `BaseDatabase`: orchestrates parallel record generation across scenarios      | `base_database`, `t4scenarios`, `t4records_generator`, `scenarios`, `schemas`, `polars` |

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
    T4RecordsGenerator --> T4SampleRecord : builds per sample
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

A scene with an `object_ann` table fills `boxes_2d` with its boxes on the camera keyframes of each sample; a scene without one leaves both columns null. Every keyframe of an annotated scene counts as annotated, so a sample without boxes gets an empty list.

- `boxes_2d_source` follows the `automatic_annotation` flag of the `object_ann` rows: `object_ann` when no row is an automatic annotation, the boxes the annotators drew; `projected_3d_refined` when every row is, the refined projections of the 3D boxes written to the same table. A scene that mixes both raises.

- A box takes the category of its own `object_ann.category_token`, not the category of its instance: a scene may name instances its instance table does not list, or give a 2D box another category than the 3D box of its instance.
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
