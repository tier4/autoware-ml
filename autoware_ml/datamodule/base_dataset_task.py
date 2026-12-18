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

"""Abstract interface of the task-specific data retrieval of a dataset."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
import logging
from pathlib import Path

import polars as pl

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample


logger = logging.getLogger(__name__)


class BaseDatasetTask(ABC):
    """
    Abstract interface for dataset tasks that defines how a task-specific dataset should be
    implemented when retrieving data.
    """

    def __init__(self, database_root_path: str, dataset_records_dataframe: pl.DataFrame) -> None:
        """
        Initialize the dataset task.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
        """
        self.database_root_path = Path(database_root_path)
        self.dataset_records_dataframe = self.select_columns(dataset_records_dataframe)

    @abstractmethod
    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        """
        Keep the columns of the records the task reads.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Returns:
          pl.DataFrame: The records with the columns of the task.
        """

    @abstractmethod
    def hash_repr(self) -> str:
        """
        Canonical text of the task settings, the same for equal settings in every process.

        Returns:
          str: The settings of the task, without its records.
        """

    @abstractmethod
    def get_data_sample(self, idx: int) -> ModelGTSample:
        """
        Read the annotations of one record.

        Args:
          idx: Index of the record.

        Returns:
          ModelGTSample: Sample holding the annotations of the task.
        """

    def __str__(self) -> str:
        """
        Name of the task, its class name unless a task overrides it.

        Returns:
          str: Name of the task.
        """
        return type(self).__name__

    def _select_required_columns(
        self, dataset_records_dataframe: pl.DataFrame, columns: Sequence[str]
    ) -> pl.DataFrame:
        """
        Keep the given columns of the records, all of which the task needs.

        Args:
          dataset_records_dataframe: Records of the corpus.
          columns: Names of the columns to keep.

        Returns:
          pl.DataFrame: The records with the given columns only.

        Raises:
          ValueError: If a column is missing, as in a record table built by an older version of
            the database.
        """
        missing = [column for column in columns if column not in dataset_records_dataframe.columns]
        if missing:
            raise ValueError(
                f"{self} needs the columns {list(columns)} of the record table, missing "
                f"{missing}. Rebuild the database cache with this version."
            )
        return dataset_records_dataframe.select(list(columns))

    def _box_label_names(self, boxes_column: str, label_field: str) -> pl.Series:
        """
        Fine label name of every box of the records.

        Only the label is pulled out of the box structs, so the full box table is never
        materialised. A record without boxes or with a null box list adds no entry.

        Args:
          boxes_column: Column holding the list of box structs of every record.
          label_field: Field of a box struct holding its fine label name.

        Returns:
          pl.Series: One label name per box, named after label_field.
        """
        return (
            self.dataset_records_dataframe.select(
                pl.col(boxes_column)
                .list.eval(pl.element().struct.field(label_field))
                .alias(label_field)
            )
            .explode(label_field)
            .drop_nulls(label_field)[label_field]
        )

    def log_dataset_info(self) -> None:
        """
        Log one line on the records the task reads.

        The dataset calls this on rank zero every time it is bound to records, so it must stay
        cheap: the default reports the record count, and a task overriding it should only touch
        the columns it summarises.
        """
        logger.info(f"{self}: {len(self.dataset_records_dataframe)} records.")
