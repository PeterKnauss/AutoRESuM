"""Configuration objects for the XLZD pool/block theta-sampling pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

EVENT_ID_COLUMN = "global_event_id"
EXPECTED_COLUMNS: tuple[str, ...] = ("sx", "sy", "sz", "ETPC", "x", "y", "z")

DEFAULT_FILE_STEMS: tuple[str, ...] = (
    "CathodeGrid_2447keVgamma_ROI1sigma_SScut_vetoapplied",
    "FieldCage_2447keVgamma_ROI1sigma_SScut_vetoapplied",
    "GXe_2447keVgamma_ROI1sigma_SScut_vetoapplied",
    "ICV_2447keVgamma_ROI1sigma_SScut_vetoapplied",
    "OCV_2447keVgamma_ROI1sigma_SScut_vetoapplied",
    "TPCPMTTBottom_2447keVgamma_ROI1sigma_SScut_vetoapplied",
    "TPCPMTTop_2447keVgamma_ROI1sigma_SScut_vetoapplied",
)


@dataclass
class FileLoadConfig:
    """File discovery and parsing options."""

    input_dir: Path
    file_stems: Sequence[str] = field(default_factory=lambda: list(DEFAULT_FILE_STEMS))
    glob_pattern: str = "*.csv"
    max_rows_per_file: Optional[int] = None
    concatenate_components: bool = True

    def validate(self) -> None:
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {self.input_dir}")
        if not self.input_dir.is_dir():
            raise NotADirectoryError(f"Input path is not a directory: {self.input_dir}")
        if self.max_rows_per_file is not None and self.max_rows_per_file <= 0:
            raise ValueError("max_rows_per_file must be positive when provided.")

@dataclass
class SamplingConfig:
    """LF/HF/validation block settings."""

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
    """Output file and serialization options."""

    output_dir: Path
    output_format: str = "csv"

    def validate(self) -> None:
        output_format = self.output_format.lower()
        if output_format not in {"csv", "parquet"}:
            raise ValueError("output_format must be either 'csv' or 'parquet'.")