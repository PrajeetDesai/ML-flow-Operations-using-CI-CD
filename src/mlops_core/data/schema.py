"""Dataset schema (data contract): expected columns, data types and valid values, loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class SchemaError(ValueError):
    """Raised when a schema file is missing or malformed."""


class ColumnSchema(BaseModel):
    """Rules for one column.

    dtype "float" accepts any numeric column (integers included); "integer" requires an integer column.
    """

    model_config = ConfigDict(extra="forbid")

    dtype: Literal["float", "integer"]
    nullable: bool = False
    min: float | None = None
    max: float | None = None
    allowed_values: list[int | float] | None = None
    description: str | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> ColumnSchema:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) is greater than max ({self.max})")
        if self.allowed_values is not None and not self.allowed_values:
            raise ValueError("allowed_values must not be empty")
        return self


class DatasetSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    description: str = ""
    target: str
    min_rows: int = Field(default=1, ge=1)
    allow_duplicates: bool = False
    columns: dict[str, ColumnSchema] = Field(min_length=1)

    @model_validator(mode="after")
    def _target_is_a_column(self) -> DatasetSchema:
        if self.target not in self.columns:
            raise ValueError(f"target column '{self.target}' is not listed under columns")
        return self


def load_schema(path: str | Path) -> DatasetSchema:
    """Read and validate a schema YAML file.

    Raises:
        SchemaError: The file is missing, is not valid YAML, or does not match the schema format.
    """
    path = Path(path)
    if not path.is_file():
        raise SchemaError(f"Schema file not found: {path}")

    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise SchemaError(f"Schema file is not valid YAML: {path}: {exc}") from exc

    try:
        return DatasetSchema.model_validate(raw)
    except ValidationError as exc:
        raise SchemaError(f"Invalid schema in {path}:\n{exc}") from exc
