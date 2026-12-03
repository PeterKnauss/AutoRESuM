"""Small config dataclasses and column names shared by the model targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

EVENT_ID_COLUMN = "global_event_id"
EXPECTED_COLUMNS: tuple[str, ...] = ("sx", "sy", "sz", "ETPC", "x", "y", "z")


@dataclass
class FileLoadConfig:
    """Where the simulation CSVs are and how much of each to read."""

    input_dir: Path
    max_rows_per_file: Optional[int] = None

    def validate(self) -> None:
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {self.input_dir}")
        if not self.input_dir.is_dir():
            raise NotADirectoryError(f"Input path is not a directory: {self.input_dir}")
        if self.max_rows_per_file is not None and self.max_rows_per_file <= 0:
            raise ValueError("max_rows_per_file must be positive when provided.")


@dataclass
class SamplingConfig:
    """LF/HF/validation HDF5 block sizes."""

    hf_block_size: int = 100000
    lf_block_size: int = 10000
    validation_block_size: Optional[int] = None
    progress: bool = True

    def validate(self) -> None:
        if self.hf_block_size <= 0:
            raise ValueError("hf_block_size must be positive.")
        if self.lf_block_size <= 0:
            raise ValueError("lf_block_size must be positive.")
        if self.validation_block_size is not None and self.validation_block_size <= 0:
            raise ValueError("validation_block_size must be positive when provided.")


@dataclass
class OutputConfig:
    """Where prepared data goes and which table format to write."""

    output_dir: Path
    output_format: str = "csv"

    def validate(self) -> None:
        if self.output_format.lower() not in {"csv", "parquet"}:
            raise ValueError("output_format must be either 'csv' or 'parquet'.")
