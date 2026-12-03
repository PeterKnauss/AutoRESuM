"""Energy-deposition physics head for CNP/MF-GP workflows.
The CNP learns inner-detector energy spectra; the MF-GP learns ROI efficiency.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence
import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

def find_repo_root(start: Path | None=None) -> Path:
    """Find the repository root containing the generic CNP and MF-GP modules."""
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / 'cnp.py').exists() and (candidate / 'mfgp.py').exists():
            return candidate
    raise RuntimeError('Could not find the XLZD repo root from the current working directory.')
REPO_ROOT = find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from common.config import DEFAULT_FILE_STEMS, EVENT_ID_COLUMN, FileLoadConfig, OutputConfig, SamplingConfig
from common.dataset import split_pool_into_blocks
from common.io_utils import load_event_file, save_dataframe
from common.pipeline_utils import finish_stage, log_stage
from common.theta import INITIAL_Z_FROM_CENTER_COLUMN, Z_FROM_CENTER_COLUMN, add_centered_z_coordinate
import cnp
import mfgp

TARGET_COLUMN = 'energy_bin'
FIDUCIAL_ENERGY_COLUMN = 'fiducial_energy'
TOTAL_ENERGY_COLUMN = 'total_deposited_energy'
THETA_HEADERS = ['detector_R', 'detector_Z']
POSITION_HEADERS = ['s_r', 's_z_from_center']
DIRECTION_HEADERS = ['dir_r', 'dir_z']
ENERGY_INPUT_HEADERS = ['E0']
PHI_HEADERS = [*POSITION_HEADERS, *DIRECTION_HEADERS, *ENERGY_INPUT_HEADERS]
RAW_DIRECTION_COLUMNS = ['dirX', 'dirY', 'dirZ']
SIM_INPUT_COLUMNS = [*RAW_DIRECTION_COLUMNS, 'E0', 'weight']  # required in every simulation CSV
E0_REF = 2.5  # MeV; scale applied to the E0 input so it is O(1)
MANIFEST_NAME = 'file_manifest.csv'

# -----------------------------------------------------------------------------
# Utilities

@dataclass
class HFValidationSplitConfig:
    validation_fraction: float = 0.4
    random_seed: int = 42
    def validate(self) -> None:
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError(f'Validation Fraction must be between 0 and 1, got {self.validation_fraction}')
@dataclass(slots=True)
class EnergyConfig:
    """Physics configuration for fiducial-volume energy binning."""
    R_max: float | None = None
    Z_max: float | None = None
    z_center: float | None = None
    inner_fraction: float = 0.1
    n_energy_bins: int = 100
    energy_min: float = 0.0
    energy_max: float = 2.5
    energy_column: str = 'ETPC'
    energy_unit: str = 'MeV'
    target_energy: float = 2.4
    target_half_width: float = 0.1
    def validate(self) -> None:
        if self.R_max is not None and self.R_max <= 0:
            raise ValueError('R_max must be positive')
        if self.Z_max is not None and self.Z_max <= 0:
            raise ValueError('Z_max must be positive')
        if not 0.0 < float(self.inner_fraction) <= 1.0:
            raise ValueError('inner_fraction must satisfy 0 < inner_fraction <= 1')
        if self.n_energy_bins <= 0:
            raise ValueError('n_energy_bins must be positive')
        if not np.isfinite(self.energy_min) or not np.isfinite(self.energy_max):
            raise ValueError('energy_min and energy_max must be finite')
        if self.energy_max <= self.energy_min:
            raise ValueError('energy_max must be greater than energy_min')
        if not str(self.energy_column).strip():
            raise ValueError('energy_column must be non-empty')
        if not str(self.energy_unit).strip():
            raise ValueError('energy_unit must be non-empty')
        if not np.isfinite(self.target_energy):
            raise ValueError('target_energy must be finite')
        if not np.isfinite(self.target_half_width) or self.target_half_width <= 0:
            raise ValueError('target_half_width must be finite and positive')
        roi_low, roi_high = self.roi_bounds
        if roi_high < self.energy_min or roi_low > self.energy_max:
            raise ValueError(f'Configured target-energy ROI does not overlap the energy-bin range: ROI=[{roi_low}, {roi_high}], bins=[{self.energy_min}, {self.energy_max}]')
    @property
    def n_classes(self) -> int:
        """Number of physical deposited-energy classes used by the CNP."""
        return int(self.n_energy_bins)
    @property
    def phi_headers(self) -> list[str]:
        """Event-level CNP inputs: source position, source direction, and initial energy."""
        return list(PHI_HEADERS)
    @property
    def bin_edges(self) -> np.ndarray:
        return np.linspace(float(self.energy_min), float(self.energy_max), int(self.n_energy_bins) + 1, dtype=float)
    @property
    def bin_centers(self) -> np.ndarray:
        edges = self.bin_edges
        return 0.5 * (edges[:-1] + edges[1:])
    @property
    def roi_bounds(self) -> tuple[float, float]:
        return energy_roi_bounds(self.target_energy, self.target_half_width)
    @property
    def fiducial_scale(self) -> float:
        return float(self.inner_fraction) ** (1.0 / 3.0)
    @property
    def fiducial_R(self) -> float:
        if self.R_max is None:
            raise ValueError('R_max must be set before requesting fiducial_R')
        return float(self.R_max) * self.fiducial_scale
    @property
    def fiducial_Z(self) -> float:
        if self.Z_max is None:
            raise ValueError('Z_max must be set before requesting fiducial_Z')
        return float(self.Z_max) * self.fiducial_scale
@dataclass(frozen=True)
class PreparationConfig:
    """Combined raw-data preparation configuration."""
    file_load: FileLoadConfig
    split: HFValidationSplitConfig
    sampling: SamplingConfig
    energy: EnergyConfig
    output: OutputConfig
    manifest_name: str = MANIFEST_NAME
    def validate(self) -> None:
        self.split.validate()
        if not str(self.manifest_name).strip():
            raise ValueError('manifest must be non-empty')
        for section in (self.file_load, self.sampling, self.energy, self.output):
            validate = getattr(section, 'validate', None)
            if callable(validate):
                validate()
@dataclass(frozen=True)
class PreparationResult:
    """Paths produced by energy-data preparation."""
    output_dir: Path
    training_dir: Path
    validation_dir: Path
    energy_bin_table_path: Path
    hit_count_summary_path: Path
    manifest_path: Path
@dataclass(slots=True)
class EnergyEventBlock:
    """Prepared event-level features and categorical energy targets."""
    features: np.ndarray
    energy_bin: np.ndarray
    event_index: np.ndarray
    valid_events: pd.DataFrame
def _validate_fidelity_series(values: pd.Series, *, context: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors='coerce')
    invalid_numeric = numeric.isna() | ~np.isfinite(numeric.to_numpy(dtype=float))
    non_integer = numeric.notna() & ~np.isclose(numeric.to_numpy(dtype=float), np.rint(numeric.to_numpy(dtype=float)))
    invalid_binary = numeric.notna() & ~numeric.isin({0, 1})
    invalid = invalid_numeric | non_integer | invalid_binary
    if invalid.any():
        bad_rows = values.index[invalid].tolist()
        bad_values = values.loc[invalid].tolist()
        raise ValueError(f'{context} contains invalid fidelity values at rows {bad_rows}: {bad_values}. Fidelity must be exactly 0 (low fidelity) or 1 (high fidelity).')
    return numeric.astype(np.int32)
def _as_h5_array(value: object) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind in {'U', 'O'}:
        arr = arr.astype('S')
    return arr
def block_range(blocks: Sequence[pd.DataFrame]) -> tuple[int, int]:
    if not blocks:
        return (0, 0)
    sizes = [len(block) for block in blocks]
    return (int(min(sizes)), int(max(sizes)))
def _prediction_meta_array(meta: dict[str, np.ndarray], key: str, n_events: int, *, file_path: Path) -> np.ndarray:
    if key not in meta:
        raise ValueError(f'{file_path.name}: missing required metadata field {key!r}')
    values = np.asarray(meta[key]).reshape(-1)
    if len(values) == 1 and n_events != 1:
        values = np.repeat(values[0], n_events)
    if len(values) != n_events:
        raise ValueError(f'{file_path.name}: metadata {key!r} has {len(values)} values for {n_events} events')
    if values.dtype.kind == 'S':
        values = np.char.decode(values, 'utf-8')
    elif values.dtype.kind == 'O':
        values = np.asarray([value.decode('utf-8') if isinstance(value, (bytes, np.bytes_)) else value for value in values])
    return values
def print_summary(
    *, files_loaded: list[Path], total_rows_loaded: int, total_events_prepared: int,
    lf_training_pool: pd.DataFrame | np.ndarray, hf_training_pool: pd.DataFrame | np.ndarray,
    hf_validation_pool: pd.DataFrame | np.ndarray, block_summaries: dict[str, dict[str, int | tuple[int, int]]],
    energy_cfg: EnergyConfig, validation_fraction: float,
) -> None:
    print('\n=== XLZD Fiducial Energy Distribution Summary ===')
    print(f'Total files loaded: {len(files_loaded)}')
    print(f'Total raw rows loaded: {total_rows_loaded:,}')
    print(f'Total event rows prepared: {total_events_prepared:,}')
    print(f'Physical energy bins: {energy_cfg.n_energy_bins:,}')
    print(f'CNP classes: {energy_cfg.n_classes:,} physical energy bins')
    print(f'Energy range: [{energy_cfg.energy_min:.6g}, {energy_cfg.energy_max:.6g}] {energy_cfg.energy_unit}')
    print(f'Inner fiducial volume: {energy_cfg.inner_fraction:.2%}')
    print(f'LF training events (fidelity=0): {len(lf_training_pool):,}')
    print(f'HF training events (fidelity=1): {len(hf_training_pool):,}')
    print(f'HF validation events (fidelity=1): {len(hf_validation_pool):,}')
    print(f'Requested HF validation fraction: {validation_fraction:.2%}')
    for label, info in block_summaries.items():
        size_range = info['size_range']
        print(f"{label}: blocks={info['block_count']}, block_size_range={size_range[0]}-{size_range[1]}, unused_leftover_rows={info['leftover_rows']}")
def load_config(path: str | Path) -> dict:
    """Load a JSON or TOML configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Config file does not exist at {path}')
    suffix = path.suffix.lower()
    if suffix == '.json':
        with path.open('r', encoding='utf-8') as f:
            return json.load(f)
    if suffix == '.toml':
        with path.open('rb') as f:
            return tomllib.load(f)
    raise ValueError(f'Unsupported config format {suffix!r}. Expected json or toml')
def load_file_manifest(input_dir: Path, manifest_name: str=MANIFEST_NAME) -> pd.DataFrame:
    """Load and validate detector geometry and fidelity metadata."""
    manifest_path = input_dir / manifest_name
    if not manifest_path.exists():
        raise FileNotFoundError(f'Missing manifest file {manifest_path}')
    manifest = pd.read_csv(manifest_path, na_values=['', 'None', 'none', 'NULL', 'null', 'NaN', 'nan'], keep_default_na=True)
    required = {'filename', 'R', 'Z', 'z_center', 'fidelity'}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f'Manifest is missing required columns {sorted(missing)}')
    manifest = manifest.copy()
    manifest['filename'] = manifest['filename'].astype(str).str.strip()
    for column in ('R', 'Z', 'z_center'):
        manifest[column] = pd.to_numeric(manifest[column], errors='coerce')
    manifest['fidelity'] = _validate_fidelity_series(manifest['fidelity'], context='file_manifest.csv')
    if manifest[['R', 'Z', 'z_center']].isna().any().any():
        raise ValueError('Manifest contains missing/non-numeric R, Z, or z_center values')
    if manifest['filename'].isna().any() or (manifest['filename'] == '').any():
        raise ValueError('Manifest contains missing filename values')
    manifest['R'] = manifest['R'].astype(float)
    manifest['Z'] = manifest['Z'].astype(float)
    manifest['z_center'] = manifest['z_center'].astype(float)
    manifest['fidelity'] = manifest['fidelity'].astype(np.int32)
    return manifest
def get_manifest_file_path(input_dir: Path, file_name: str) -> Path:
    path = input_dir / file_name
    if not path.exists():
        raise FileNotFoundError(f'Manifest entry points to missing file {path}')
    if not path.is_file():
        raise FileNotFoundError(f'Manifest entry is not a file {path}')
    return path
def build_config(config_path: str | Path) -> PreparationConfig:
    """Build the energy preparation configuration from disk."""
    config_path = Path(config_path)
    raw = load_config(config_path)
    data = raw.get('data', {})
    split = raw.get('split', {})
    blocks = raw.get('blocks', {})
    energy = raw.get('energy', {})
    if 'validation_fraction' not in split:
        raise ValueError('Config must define validation_fraction under [split]')
    if 'input_dir' not in data:
        raise ValueError('Config must define input_dir under [data]')
    if 'output_dir' not in data:
        raise ValueError('Config must define output_dir under [data]')
    config = PreparationConfig(
        file_load=FileLoadConfig(
            input_dir=Path(data['input_dir']),
            file_stems=data.get('file_stems', list(DEFAULT_FILE_STEMS)),
            max_rows_per_file=data.get('max_rows_per_file'),
        ),
        split=HFValidationSplitConfig(
            validation_fraction=float(split['validation_fraction']),
            random_seed=int(split.get('random_seed', 42)),
        ),
        sampling=SamplingConfig(
            hf_block_size=int(blocks.get('hf_block_size', 100000)),
            lf_block_size=int(blocks.get('lf_block_size', 20000)),
            validation_block_size=None if blocks.get('validation_block_size') is None else int(blocks['validation_block_size']),
            progress=bool(blocks.get('progress', True)),
        ),
        energy=EnergyConfig(
            R_max=None,
            Z_max=None,
            z_center=None,
            inner_fraction=float(energy.get('inner_fraction', 0.1)),
            n_energy_bins=int(energy.get('n_energy_bins', 100)),
            energy_min=float(energy.get('energy_min', 0.0)),
            energy_max=float(energy.get('energy_max', 2.5)),
            energy_column=str(energy.get('energy_column', 'ETPC')),
            energy_unit=str(energy.get('energy_unit', 'MeV')),
            target_energy=float(energy.get('target_energy', 2.4)),
            target_half_width=float(energy.get('target_half_width', 0.1)),
        ),
        output=OutputConfig(
            output_dir=Path(data['output_dir']),
            output_format=str(data.get('output_format', 'csv')),
        ),
        manifest_name=str(data.get('manifest', MANIFEST_NAME)),
    )
    config.validate()
    return config
def build_energy_config_for_manifest_row(row: pd.Series, base_energy_cfg: EnergyConfig) -> EnergyConfig:
    cfg = EnergyConfig(
        R_max=float(row['R']),
        Z_max=float(row['Z']),
        z_center=float(row['z_center']),
        inner_fraction=base_energy_cfg.inner_fraction,
        n_energy_bins=base_energy_cfg.n_energy_bins,
        energy_min=base_energy_cfg.energy_min,
        energy_max=base_energy_cfg.energy_max,
        energy_column=base_energy_cfg.energy_column,
        energy_unit=base_energy_cfg.energy_unit,
        target_energy=base_energy_cfg.target_energy,
        target_half_width=base_energy_cfg.target_half_width,
    )
    cfg.validate()
    return cfg

# -----------------------------------------------------------------------------
# Data conversion

def fiducial_dimensions(energy_cfg: EnergyConfig) -> tuple[float, float]:
    """Return the radius and half-height of the configured fiducial volume."""
    energy_cfg.validate()
    return (energy_cfg.fiducial_R, energy_cfg.fiducial_Z)
def inside_fiducial_volume(df: pd.DataFrame, energy_cfg: EnergyConfig) -> np.ndarray:
    """Return a mask selecting deposition rows inside the fiducial volume."""
    required = {'x', 'y', 'z'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Dataframe is missing deposition columns {sorted(missing)}')
    if energy_cfg.z_center is None:
        raise ValueError('z_center must be set before applying the fiducial volume')
    if 'r' in df.columns:
        r = df['r'].to_numpy(dtype=float)
    else:
        r = np.sqrt(np.square(df['x'].to_numpy(dtype=float)) + np.square(df['y'].to_numpy(dtype=float)))
    if Z_FROM_CENTER_COLUMN in df.columns:
        z_from_center = df[Z_FROM_CENTER_COLUMN].to_numpy(dtype=float)
    else:
        z_from_center = np.abs(df['z'].to_numpy(dtype=float) - float(energy_cfg.z_center))
    R_fid, Z_fid = fiducial_dimensions(energy_cfg)
    return (r <= R_fid) & (z_from_center <= Z_fid)
def build_energy_bin_table(energy_cfg: EnergyConfig) -> pd.DataFrame:
    """Build the physical boundaries corresponding to categorical energy bins."""
    energy_cfg.validate()
    edges = energy_cfg.bin_edges
    return pd.DataFrame(
        {
            'energy_bin': np.arange(energy_cfg.n_energy_bins, dtype=np.int32),
            'energy_low': edges[:-1],
            'energy_high': edges[1:],
            'energy_center': energy_cfg.bin_centers,
        }
    )
def energy_to_bin(energy: np.ndarray | pd.Series | float, energy_cfg: EnergyConfig) -> np.ndarray:
    """Map deposited energy values to zero-indexed categorical bins."""
    values = np.asarray(energy, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('fiducial_energy contains non-finite values')
    low = float(energy_cfg.energy_min)
    high = float(energy_cfg.energy_max)
    outside = (values < low) | (values > high)
    if np.any(outside):
        bad = values[outside]
        raise ValueError(
            f'fiducial_energy falls outside the configured energy range [{low}, {high}]. '
            f'Observed out-of-range min/max: {float(np.min(bad)):.6g}/{float(np.max(bad)):.6g}. '
            'Increase energy_max (normally to at least E0) or correct the units.'
        )
    bins = np.searchsorted(energy_cfg.bin_edges, values, side='right') - 1
    bins = np.where(values == high, energy_cfg.n_energy_bins - 1, bins)
    return bins.astype(np.int64)
def validate_energy_binning(events: pd.DataFrame, energy_cfg: EnergyConfig, *, source_name: str='events') -> None:
    """Catch unit/range choices that collapse the observed energy spectrum into one bin."""
    if energy_cfg.energy_column not in events.columns:
        raise ValueError(f'{source_name}: missing energy column {energy_cfg.energy_column!r}')
    values = pd.to_numeric(events[energy_cfg.energy_column], errors='coerce').to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f'{source_name}: energy column {energy_cfg.energy_column!r} has no finite values')
    observed_min = float(values.min())
    observed_max = float(values.max())
    observed_span = observed_max - observed_min
    bin_width = float((energy_cfg.energy_max - energy_cfg.energy_min) / energy_cfg.n_energy_bins)
    if observed_min < energy_cfg.energy_min or observed_max > energy_cfg.energy_max:
        raise ValueError(
            f'{source_name}: observed {energy_cfg.energy_column} range [{observed_min:.6g}, {observed_max:.6g}] '
            f'{energy_cfg.energy_unit} lies outside the configured [{energy_cfg.energy_min:.6g}, '
            f'{energy_cfg.energy_max:.6g}] {energy_cfg.energy_unit} range.'
        )
    if observed_span > 0 and bin_width >= observed_span:
        raise ValueError(
            f'{source_name}: configured energy bin width is {bin_width:.6g} {energy_cfg.energy_unit}, while the '
            f'entire observed {energy_cfg.energy_column} range is only [{observed_min:.6g}, {observed_max:.6g}] '
            f'{energy_cfg.energy_unit}. The full spectrum would collapse into about one bin. This usually indicates '
            'an energy-unit mismatch (for example keV settings applied to MeV data). Adjust [energy].energy_min, '
            'energy_max, target_energy, and target_half_width to the same units as the raw energy column.'
        )
def add_local_direction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rotate the lab-frame source direction into the detector's symmetry frame.

    dir_r: component along the source's outward radial direction (negative = pointing inward).
    dir_z: dirZ with its sign flipped for sources below z_center (negative = toward the midplane).
    The tangential component is fixed by the unit norm up to sign, so it is not an input.
    """
    sx, sy = (df[c].to_numpy(dtype=float) for c in ('sx', 'sy'))
    dx, dy, dz = (df[c].to_numpy(dtype=float) for c in RAW_DIRECTION_COLUMNS)
    s_r = np.hypot(sx, sy)
    on_axis = s_r <= 1e-9
    radial = np.where(on_axis, np.hypot(dx, dy), (dx * sx + dy * sy) / np.where(on_axis, 1.0, s_r))
    side = np.where(df['s_z_signed'].to_numpy(dtype=float) < 0.0, -1.0, 1.0)
    out = df.copy()
    out['dir_r'] = radial
    out['dir_z'] = dz * side
    return out
def scale_extra_inputs(values: np.ndarray, headers: Sequence[str]) -> np.ndarray:
    """Scale non-position CNP inputs (direction cosines are already O(1); E0 is divided by E0_REF)."""
    out = np.asarray(values, dtype=np.float32).copy()
    for j, name in enumerate(headers):
        if name == 'E0':
            out[:, j] /= np.float32(E0_REF)
    return out
def build_energy_event_block(*, block_df: pd.DataFrame, energy_cfg: EnergyConfig, feature_columns: Sequence[str]=PHI_HEADERS, keep_event_data: bool=True) -> EnergyEventBlock:
    """Build energy-bin targets for inner-hit events and retain hit-count metadata."""
    required = {EVENT_ID_COLUMN, 'sx', 'sy', 'sz', 'x', 'y', 'z', energy_cfg.energy_column}
    use_direction = any(c in DIRECTION_HEADERS for c in feature_columns)
    use_e0 = any(c in ENERGY_INPUT_HEADERS for c in feature_columns)
    if use_direction:
        required |= set(RAW_DIRECTION_COLUMNS)
    if use_e0:
        required.add('E0')
    missing = required - set(block_df.columns)
    if missing:
        raise ValueError(f'Block is missing required columns: {sorted(missing)}. Direction and E0 inputs need CSVs with dirX, dirY, dirZ and E0 columns.')
    work = add_centered_z_coordinate(block_df, float(energy_cfg.z_center))
    if 's_r' not in work.columns:
        work['s_r'] = np.sqrt(np.square(work['sx'].to_numpy(dtype=float)) + np.square(work['sy'].to_numpy(dtype=float)))
    missing_features = [c for c in feature_columns if c not in work.columns and c not in DIRECTION_HEADERS]
    if missing_features:
        raise ValueError(f'Block is missing required feature columns: {missing_features}')
    inside = inside_fiducial_volume(work, energy_cfg)
    work['_inside_fiducial'] = inside.astype(np.int8)
    work['_fiducial_energy_contribution'] = np.where(inside, work[energy_cfg.energy_column].to_numpy(dtype=float), 0.0)
    source_total_inner_hits = int(np.count_nonzero(inside))
    source_total_hits = int(len(work))
    source_total_outer_hits = source_total_hits - source_total_inner_hits
    direction_agg = {}
    if use_direction:
        work['s_z_signed'] = work['sz'].to_numpy(dtype=float) - float(energy_cfg.z_center)
        direction_agg = {c: (c, 'first') for c in [*RAW_DIRECTION_COLUMNS, 's_z_signed']}
    grouped = work.groupby(EVENT_ID_COLUMN, sort=False, dropna=False)
    event_df = grouped.agg(
        sx=('sx', 'first'),
        sy=('sy', 'first'),
        sz=('sz', 'first'),
        s_r=('s_r', 'first'),
        s_z_from_center=(INITIAL_Z_FROM_CENTER_COLUMN, 'first'),
        fiducial_energy=('_fiducial_energy_contribution', 'sum'),
        total_deposited_energy=(energy_cfg.energy_column, 'sum'),
        n_total_hits=(energy_cfg.energy_column, 'size'),
        n_inner_hits=('_inside_fiducial', 'sum'),
        **direction_agg,
    ).reset_index()
    event_df['n_outer_hits'] = event_df['n_total_hits'] - event_df['n_inner_hits']
    if 'E0' in work.columns:
        e0 = grouped['E0'].first().reset_index(drop=True)
        event_df['E0'] = e0.to_numpy(dtype=float)
    if 'weight' in work.columns:
        event_df['weight'] = grouped['weight'].first().reset_index(drop=True).to_numpy(dtype=float)
    if use_direction:
        event_df = add_local_direction_features(event_df)
    event_df['source_total_hits'] = source_total_hits
    event_df['source_total_inner_hits'] = source_total_inner_hits
    event_df['source_total_outer_hits'] = source_total_outer_hits
    event_df = event_df[event_df['n_inner_hits'] > 0].copy().reset_index(drop=True)
    if event_df.empty:
        features = np.empty((0, len(feature_columns)), dtype=np.float32)
        target = np.empty(0, dtype=np.int64)
        event_index = np.empty(0, dtype=np.int64)
        valid_events = event_df if keep_event_data else event_df.iloc[:0].copy()
        return EnergyEventBlock(features=features, energy_bin=target, event_index=event_index, valid_events=valid_events)
    event_df[TARGET_COLUMN] = energy_to_bin(event_df[FIDUCIAL_ENERGY_COLUMN].to_numpy(dtype=float), energy_cfg)
    event_df['original_event_id'] = event_df[EVENT_ID_COLUMN].to_numpy(dtype=np.int64)
    features = event_df[list(feature_columns)].to_numpy(dtype=np.float32)
    target = event_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    event_index = np.arange(len(event_df), dtype=np.int64)
    if keep_event_data:
        valid_events = event_df.copy()
        valid_events['event_index'] = event_index
    else:
        valid_events = event_df.iloc[:0].copy()
    return EnergyEventBlock(features=features, energy_bin=target, event_index=event_index, valid_events=valid_events)
def assign_energy_bins_for_file(*, events: pd.DataFrame, energy_cfg: EnergyConfig, phi_headers: Sequence[str]=PHI_HEADERS) -> pd.DataFrame:
    """Prepare event-level energy-bin labels for one source file."""
    block = build_energy_event_block(block_df=events, energy_cfg=energy_cfg, feature_columns=phi_headers, keep_event_data=True)
    return block.valid_events.reset_index(drop=True)
def compact_energy_events(events: pd.DataFrame, *, source_categories: Sequence[str] | None = None) -> pd.DataFrame:
    """Keep only the columns the H5 blocks need, and store them compactly.

    Intermediate columns (raw positions and direction cosines, s_z_signed, ...) are not needed
    after the features are built. Continuous geometry and input columns become float32, which is
    what the H5 files store anyway, so the written blocks are unchanged. Energies, E0 and weight
    stay float64 because they are written to the block meta at that precision.
    """
    float32_cols = ['detector_R', 'detector_Z', 'detector_z_center', 'fiducial_R', 'fiducial_Z', 'inner_fraction', *POSITION_HEADERS, *DIRECTION_HEADERS]
    float64_cols = ['E0', 'weight', FIDUCIAL_ENERGY_COLUMN, TOTAL_ENERGY_COLUMN]
    int32_cols = [TARGET_COLUMN, 'fidelity', 'n_inner_hits', 'n_outer_hits', 'n_total_hits', 'source_total_inner_hits', 'source_total_outer_hits', 'source_total_hits']
    int64_cols = [EVENT_ID_COLUMN, 'original_event_id']
    data: dict[str, object] = {}
    for cols, dtype in ((int64_cols, np.int64), (int32_cols, np.int32), (float32_cols, np.float32), (float64_cols, np.float64)):
        for col in cols:
            if col in events.columns and col not in data:
                data[col] = events[col].to_numpy(dtype=dtype)
    if 'source_file' in events.columns:
        values = events['source_file'].astype(str)
        data['source_file'] = pd.Categorical(values, categories=list(source_categories)) if source_categories is not None else values.astype('category')
    return pd.DataFrame(data)
def split_hf_training_validation_indices(events: pd.DataFrame, *, validation_fraction: float, random_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index version of the LF/HF split: returns row positions into ``events`` instead of copies.

    Same seeded permutation as before, so each pool holds exactly the same rows in the same order.
    """
    if 'fidelity' not in events.columns:
        raise ValueError('Events are missing the fidelity column')
    fidelity = _validate_fidelity_series(events['fidelity'], context='Prepared events').to_numpy()
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError('Validation fraction must be between 0 and 1')
    lf_rows = np.flatnonzero(fidelity == 0)
    hf_rows = np.flatnonzero(fidelity == 1)
    if hf_rows.size == 0:
        raise ValueError('No HF events were found')
    n_hf = int(hf_rows.size)
    if n_hf < 2:
        raise ValueError('At least two HF events are required')
    n_validation = int(round(n_hf * float(validation_fraction)))
    n_validation = min(max(1, n_validation), n_hf - 1)
    rng = np.random.default_rng(int(random_seed))
    order = rng.permutation(n_hf)
    hf_validation_rows = hf_rows[order[:n_validation]]
    hf_training_rows = hf_rows[order[n_validation:]]
    print(f'[split] LF training (fidelity=0): {len(lf_rows):,}')
    print(f'[split] HF training (fidelity=1): {len(hf_training_rows):,}')
    print(f'[split] HF validation (fidelity=1): {len(hf_validation_rows):,} ({validation_fraction:.2%} requested)')
    return (lf_rows, hf_training_rows, hf_validation_rows)
def split_hf_training_validation(events: pd.DataFrame, *, validation_fraction: float, random_seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep LF events for training and split HF events into train/validation pools (DataFrame copies).

    Kept for notebooks; the preparation pipeline uses the index version above to avoid the copies.
    """
    lf_rows, hf_training_rows, hf_validation_rows = split_hf_training_validation_indices(events, validation_fraction=validation_fraction, random_seed=random_seed)
    return (events.iloc[lf_rows].reset_index(drop=True), events.iloc[hf_training_rows].reset_index(drop=True), events.iloc[hf_validation_rows].reset_index(drop=True))
def plan_pool_blocks(n_rows: int, *, block_size: int) -> tuple[list[tuple[int, int]], int]:
    """Block boundaries (start, end) and leftover rows, using the same rule as split_pool_into_blocks."""
    if block_size <= 0:
        raise ValueError('block_size must be positive.')
    num_blocks = int(n_rows) // int(block_size)
    if num_blocks == 0:
        return ([], int(n_rows))
    base_size = int(n_rows) // num_blocks
    remainder = int(n_rows) % num_blocks
    plan: list[tuple[int, int]] = []
    start = 0
    for block_index in range(num_blocks):
        end = start + base_size + (1 if block_index < remainder else 0)
        plan.append((start, end))
        start = end
    return (plan, int(n_rows) - start)
def iter_pool_blocks(table: pd.DataFrame, rows: np.ndarray, plan: Sequence[tuple[int, int]]) -> Iterator[pd.DataFrame]:
    """Yield one block at a time, gathered from the shared table by row position."""
    for start, end in plan:
        yield table.iloc[rows[start:end]].reset_index(drop=True)
def write_h5_class_block(
    *, output_path: Path, theta: np.ndarray, phi: np.ndarray, energy_bin: np.ndarray,
    theta_headers: Sequence[str], phi_headers: Sequence[str], meta: dict[str, np.ndarray],
) -> None:
    """Write one event-class HDF5 block for the generic CNP."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    theta = np.asarray(theta, dtype=np.float32)
    phi = np.asarray(phi, dtype=np.float32)
    energy_bin = np.asarray(energy_bin, dtype=np.int64).reshape(-1)
    if theta.ndim != 2:
        raise ValueError(f'theta must have shape (N, theta_dim), got {theta.shape}')
    if phi.ndim != 2:
        raise ValueError(f'phi must have shape (N, phi_dim), got {phi.shape}')
    if energy_bin.ndim != 1:
        raise ValueError(f'energy_bin must have shape (N,), got {energy_bin.shape}')
    if len(theta) != len(phi) or len(phi) != len(energy_bin):
        raise ValueError(f'theta/phi/target length mismatch: theta={len(theta)}, phi={len(phi)}, energy_bin={len(energy_bin)}')
    if theta.shape[1] != len(theta_headers):
        raise ValueError('theta dim/header mismatch')
    if phi.shape[1] != len(phi_headers):
        raise ValueError('phi dim/header mismatch')
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('theta', data=theta, compression='gzip', compression_opts=4)
        f.create_dataset('phi', data=phi, compression='gzip', compression_opts=4)
        f.create_dataset(TARGET_COLUMN, data=energy_bin, compression='gzip', compression_opts=4)
        f.create_dataset('theta_labels', data=np.asarray(theta_headers, dtype='S'))
        f.create_dataset('phi_labels', data=np.asarray(phi_headers, dtype='S'))
        f.create_dataset('target_headers', data=np.asarray([TARGET_COLUMN], dtype='S'))
        meta_group = f.create_group('meta')
        for key, value in meta.items():
            meta_group.create_dataset(key, data=_as_h5_array(value), compression='gzip', compression_opts=4)
def write_h5_all_class_blocks(
    *, blocks: Iterable[pd.DataFrame], output_dir: Path, split_name: str, file_prefix: str,
    theta_headers: Sequence[str], phi_headers: Sequence[str], n_energy_bins: int,
) -> pd.DataFrame:
    """Write all prepared blocks and return their manifest table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    required_columns = {
        *theta_headers, *phi_headers, TARGET_COLUMN, EVENT_ID_COLUMN, 'fidelity',
        FIDUCIAL_ENERGY_COLUMN, TOTAL_ENERGY_COLUMN,
        'n_inner_hits', 'n_outer_hits', 'n_total_hits',
        'source_total_inner_hits', 'source_total_outer_hits', 'source_total_hits',
    }
    for block_index, block_df in enumerate(blocks):
        if block_df.empty:
            continue
        missing = required_columns - set(block_df.columns)
        if missing:
            raise ValueError(f'Block {block_index} is missing required columns: {sorted(missing)}')
        fidelity_values = _validate_fidelity_series(block_df['fidelity'], context=f'Block {block_index}').to_numpy(dtype=np.int32)
        unique_fidelities = np.unique(fidelity_values)
        if len(unique_fidelities) != 1:
            raise ValueError(f'Block {block_index} mixes fidelities {unique_fidelities.tolist()}')
        block_fidelity = int(unique_fidelities[0])
        theta = block_df[list(theta_headers)].to_numpy(dtype=np.float32)
        phi = block_df[list(phi_headers)].to_numpy(dtype=np.float32)
        target = block_df[TARGET_COLUMN].to_numpy(dtype=np.int64).reshape(-1)
        source_file = block_df['source_file'].astype(str).to_numpy() if 'source_file' in block_df.columns else np.asarray(['unknown'] * len(block_df))
        meta = {
            'event_index': block_df[EVENT_ID_COLUMN].to_numpy(dtype=np.int64),
            'original_event_id': (
                block_df['original_event_id'].to_numpy(dtype=np.int64)
                if 'original_event_id' in block_df.columns
                else block_df[EVENT_ID_COLUMN].to_numpy(dtype=np.int64)
            ),
            'energy_bin': target,
            FIDUCIAL_ENERGY_COLUMN: block_df[FIDUCIAL_ENERGY_COLUMN].to_numpy(dtype=np.float64),
            TOTAL_ENERGY_COLUMN: block_df[TOTAL_ENERGY_COLUMN].to_numpy(dtype=np.float64),
            'source_file': np.asarray(source_file, dtype='S'),
            'fidelity': fidelity_values,
            'split_name': np.asarray([split_name] * len(block_df), dtype='S'),
            'detector_R': block_df['detector_R'].to_numpy(dtype=np.float32),
            'detector_Z': block_df['detector_Z'].to_numpy(dtype=np.float32),
            'detector_z_center': block_df['detector_z_center'].to_numpy(dtype=np.float32),
            'fiducial_R': block_df['fiducial_R'].to_numpy(dtype=np.float32),
            'fiducial_Z': block_df['fiducial_Z'].to_numpy(dtype=np.float32),
            'inner_fraction': block_df['inner_fraction'].to_numpy(dtype=np.float32),
            'n_inner_hits': block_df['n_inner_hits'].to_numpy(dtype=np.int64),
            'n_outer_hits': block_df['n_outer_hits'].to_numpy(dtype=np.int64),
            'n_total_hits': block_df['n_total_hits'].to_numpy(dtype=np.int64),
            'source_total_inner_hits': block_df['source_total_inner_hits'].to_numpy(dtype=np.int64),
            'source_total_outer_hits': block_df['source_total_outer_hits'].to_numpy(dtype=np.int64),
            'source_total_hits': block_df['source_total_hits'].to_numpy(dtype=np.int64),
        }
        if 'E0' in block_df.columns:
            meta['E0'] = block_df['E0'].to_numpy(dtype=np.float64)
        if 'weight' in block_df.columns:
            meta['weight'] = block_df['weight'].to_numpy(dtype=np.float64)
        output_path = output_dir / f'{file_prefix}_block{block_index:04d}_event_classes.h5'
        write_h5_class_block(output_path=output_path, theta=theta, phi=phi, energy_bin=target, theta_headers=theta_headers, phi_headers=phi_headers, meta=meta)
        class_counts = np.bincount(target, minlength=n_energy_bins)
        records.append(
            {
                'split_name': split_name,
                'fidelity': block_fidelity,
                'block_index': block_index,
                'file_name': output_path.name,
                'file_path': str(output_path),
                'original_block_rows': int(len(block_df)),
                'saved_event_rows': int(len(target)),
                'dropped_rows': 0,
                'inner_hits': int(block_df['n_inner_hits'].sum()),
                'outer_hits': int(block_df['n_outer_hits'].sum()),
                'total_hits': int(block_df['n_total_hits'].sum()),
                'n_energy_bins': int(n_energy_bins),
                'n_classes': int(n_energy_bins),
                'min_class_index': int(target.min()),
                'max_class_index': int(target.max()),
                'nonzero_classes': int(np.count_nonzero(class_counts)),
            }
        )
    return pd.DataFrame.from_records(records)
def prepare_energy_cnp_data(config: PreparationConfig | str | Path, *, manifest_name: str | None=None, verbose: bool = False) -> PreparationResult:
    """Run raw-data conversion, splitting, and HDF5 preparation."""
    if isinstance(config, (str, Path)):
        config = build_config(config)
    config.validate()
    manifest_name = config.manifest_name if manifest_name is None else str(manifest_name)
    validation_fraction = config.split.validation_fraction
    total_start = time.perf_counter()
    input_dir = config.file_load.input_dir
    output_dir = config.output.output_dir
    output_format = config.output.output_format
    if output_dir.exists():
        stage_start = log_stage(f'Clearing existing dataset directory: {output_dir}')
        shutil.rmtree(output_dir)
        finish_stage(stage_start, 'Removed previous energy dataset')
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_start = log_stage('Loading file manifest')
    input_manifest = load_file_manifest(input_dir, manifest_name=manifest_name)
    finish_stage(stage_start, f'Loaded {len(input_manifest)} manifest rows from {input_dir / manifest_name}')
    files_loaded: list[Path] = []
    prepared_event_parts: list[pd.DataFrame] = []
    source_categories = [str(name) for name in input_manifest['filename']]
    bin_table_parts: list[pd.DataFrame] = []
    hit_summary_records: list[dict[str, object]] = []
    total_rows_loaded = 0
    for manifest_index, row in input_manifest.iterrows():
        source_name = str(row['filename'])
        fidelity = int(row['fidelity'])
        data_path = get_manifest_file_path(input_dir, source_name)
        print('\n' + '=' * 80)
        print(f'Processing manifest row {manifest_index + 1}')
        print(f'source_file={source_name}')
        print(f"manifest R={row.get('R')}, Z={row.get('Z')}")
        print(f'fidelity={fidelity}')
        print('=' * 80)
        stage_start = log_stage(f'Loading {data_path.name}')
        events = load_event_file(data_path, max_rows=config.file_load.max_rows_per_file, extra_columns=SIM_INPUT_COLUMNS)
        energy_cfg = build_energy_config_for_manifest_row(row, config.energy)
        validate_energy_binning(events, energy_cfg=energy_cfg, source_name=data_path.name)
        finish_stage(stage_start, f'Loaded {len(events):,} rows')
        files_loaded.append(data_path)
        total_rows_loaded += int(len(events))
        detector_R = float(energy_cfg.R_max)
        detector_Z = float(energy_cfg.Z_max)
        z_center = float(energy_cfg.z_center)
        R_fid, Z_fid = fiducial_dimensions(energy_cfg)
        stage_start = log_stage('Building inner-detector energy classes')
        events = add_centered_z_coordinate(events, z_center)
        hit_mask = inside_fiducial_volume(events, energy_cfg)
        total_hits = int(len(events))
        inner_hits = int(np.count_nonzero(hit_mask))
        outer_hits = total_hits - inner_hits
        event_has_inner = pd.Series(hit_mask, index=events.index).groupby(events[EVENT_ID_COLUMN], sort=False).any()
        total_source_events = int(event_has_inner.size)
        inner_source_events = int(event_has_inner.sum())
        outer_only_events = total_source_events - inner_source_events
        hit_summary_records.append(
            {
                'source_file': source_name,
                'fidelity': fidelity,
                'detector_R': detector_R,
                'detector_Z': detector_Z,
                'detector_z_center': z_center,
                'fiducial_R': R_fid,
                'fiducial_Z': Z_fid,
                'inner_fraction': float(energy_cfg.inner_fraction),
                'total_hits': total_hits,
                'inner_hits': inner_hits,
                'outer_hits': outer_hits,
                'total_events': total_source_events,
                'inner_events': inner_source_events,
                'outer_only_events': outer_only_events,
            }
        )
        prepared_events = assign_energy_bins_for_file(events=events, energy_cfg=energy_cfg, phi_headers=energy_cfg.phi_headers)
        prepared_events['source_file'] = source_name
        prepared_events['fidelity'] = fidelity
        prepared_events['detector_R'] = detector_R
        prepared_events['detector_Z'] = detector_Z
        prepared_events['detector_z_center'] = z_center
        prepared_events['fiducial_R'] = R_fid
        prepared_events['fiducial_Z'] = Z_fid
        prepared_events['inner_fraction'] = float(energy_cfg.inner_fraction)
        if len(prepared_events):
            inside_energy = prepared_events[FIDUCIAL_ENERGY_COLUMN].to_numpy(dtype=float)
            energy_text = f'inner energy range=[{inside_energy.min():.6g}, {inside_energy.max():.6g}] {energy_cfg.energy_unit}'
        else:
            energy_text = 'no events with inner-detector hits'
        finish_stage(
            stage_start,
            f'Prepared {len(prepared_events):,}/{total_source_events:,} inner-hit events; '
            f'inner/outer hits={inner_hits:,}/{outer_hits:,}; fiducial R={R_fid:.6g}, Z={Z_fid:.6g} '
            f'({energy_cfg.inner_fraction:.2%} volume); {energy_text}',
        )
        bin_table = build_energy_bin_table(energy_cfg)
        bin_table['source_file'] = source_name
        bin_table['fidelity'] = fidelity
        bin_table['detector_R'] = detector_R
        bin_table['detector_Z'] = detector_Z
        bin_table['detector_z_center'] = z_center
        bin_table['fiducial_R'] = R_fid
        bin_table['fiducial_Z'] = Z_fid
        bin_table['inner_fraction'] = float(energy_cfg.inner_fraction)
        bin_table_parts.append(bin_table)
        if not prepared_events.empty:
            prepared_event_parts.append(compact_energy_events(prepared_events, source_categories=source_categories))
        del events, prepared_events, bin_table
    stage_start = log_stage('Concatenating energy-class events across detector geometries')
    if not prepared_event_parts:
        raise RuntimeError('No energy-class events were produced from the manifest')
    all_events = pd.concat(prepared_event_parts, ignore_index=True, sort=False)
    prepared_event_parts.clear()  # release the per-file tables now that they are in all_events
    all_events['mixed_event_index'] = np.arange(len(all_events), dtype=np.int64)
    all_events[EVENT_ID_COLUMN] = all_events['mixed_event_index']
    all_events['fidelity'] = _validate_fidelity_series(all_events['fidelity'], context='Combined prepared events')
    finish_stage(stage_start, f'Combined event table has {len(all_events):,} rows')
    stage_start = log_stage('Splitting only high-fidelity events for validation')
    lf_training_rows, hf_training_rows, hf_validation_rows = split_hf_training_validation_indices(all_events, validation_fraction=validation_fraction, random_seed=config.split.random_seed)
    finish_stage(stage_start, 'HF split complete')
    validation_block_size = config.sampling.hf_block_size if config.sampling.validation_block_size is None else config.sampling.validation_block_size
    pool_specs = (
        ('LF training', lf_training_rows, output_dir / 'training' / 'lf', 'training', 'lf', config.sampling.lf_block_size),
        ('HF training', hf_training_rows, output_dir / 'training' / 'hf', 'training', 'hf', config.sampling.hf_block_size),
        ('HF validation', hf_validation_rows, output_dir / 'validation' / 'hf', 'validation', 'hf', validation_block_size),
    )
    manifest_parts: list[pd.DataFrame] = []
    block_summaries: dict[str, dict[str, int | tuple[int, int]]] = {}
    for label, pool_rows, pool_output_dir, split_name, file_prefix, block_size in pool_specs:
        stage_start = log_stage(f'Writing {label} event-class H5 blocks')
        plan, leftover_rows = plan_pool_blocks(len(pool_rows), block_size=block_size)
        block_manifest = write_h5_all_class_blocks(
            blocks=iter_pool_blocks(all_events, pool_rows, plan),
            output_dir=pool_output_dir,
            split_name=split_name,
            file_prefix=file_prefix,
            theta_headers=THETA_HEADERS,
            phi_headers=config.energy.phi_headers,
            n_energy_bins=config.energy.n_energy_bins,
        )
        if not block_manifest.empty:
            manifest_parts.append(block_manifest)
        sizes = [end - start for start, end in plan]
        block_summaries[label] = {'block_count': int(len(plan)), 'size_range': (int(min(sizes)), int(max(sizes))) if sizes else (0, 0), 'leftover_rows': int(leftover_rows)}
        finish_stage(stage_start, f'{len(block_manifest)} {label} blocks written')
    stage_start = log_stage('Writing pool tables and manifests')
    if verbose:
        save_dataframe(all_events, output_dir / 'processed_all_events', output_format)
        save_dataframe(all_events.iloc[lf_training_rows].reset_index(drop=True), output_dir / 'lf_training_pool', output_format)
        save_dataframe(all_events.iloc[hf_training_rows].reset_index(drop=True), output_dir / 'hf_training_pool', output_format)
        save_dataframe(all_events.iloc[hf_validation_rows].reset_index(drop=True), output_dir / 'hf_validation_pool', output_format)
    else:
        print(f"Verbose set to false, skipping saving of prepared events and pools")
    bin_table_by_theta = pd.concat(bin_table_parts, ignore_index=True, sort=False) if bin_table_parts else pd.DataFrame()
    energy_bin_table_path = save_dataframe(bin_table_by_theta, output_dir / 'energy_bin_table_by_theta', output_format)
    hit_count_summary = pd.DataFrame.from_records(hit_summary_records)
    hit_count_summary_path = save_dataframe(hit_count_summary, output_dir / 'hit_count_summary', output_format)
    manifest_df = pd.concat(manifest_parts, ignore_index=True, sort=False) if manifest_parts else pd.DataFrame()
    manifest_path = save_dataframe(manifest_df, output_dir / 'event_class_manifest', output_format)
    finish_stage(stage_start, 'Output files written')
    print_summary(
        files_loaded=files_loaded,
        total_rows_loaded=total_rows_loaded,
        total_events_prepared=len(all_events),
        lf_training_pool=lf_training_rows,
        hf_training_pool=hf_training_rows,
        hf_validation_pool=hf_validation_rows,
        block_summaries=block_summaries,
        energy_cfg=config.energy,
        validation_fraction=validation_fraction,
    )
    print(
        f"\nArtifacts:\n- energy bin table by theta: {energy_bin_table_path}"
        f"\n- hit count summary: {hit_count_summary_path}"
        f"\n- manifest: {manifest_path}"
        f"\n- training H5 root: {output_dir / 'training'}"
        f"\n- validation H5 root: {output_dir / 'validation'}"
    )
    print(f'\nTotal elapsed: {time.perf_counter() - total_start:.2f}s')
    return PreparationResult(
        output_dir=output_dir,
        training_dir=output_dir / 'training',
        validation_dir=output_dir / 'validation',
        energy_bin_table_path=Path(energy_bin_table_path),
        hit_count_summary_path=Path(hit_count_summary_path),
        manifest_path=Path(manifest_path),
    )

# -----------------------------------------------------------------------------
# CNP

@dataclass(frozen=True)
class EnergyPredictionResults:
    """Outputs from aggregated CNP energy-distribution prediction."""
    prediction_path: Path
    n_events: int
    n_groups: int
def compute_energy_class_weights(pool: 'EnergyH5EventPool', *, beta: float=0.5, max_weight: float | None=20.0):
    """Compute optional inverse-frequency weights for energy classes."""
    import torch
    counts = np.zeros(pool.n_classes, dtype=np.float64)
    for file_path in pool.files:
        with h5py.File(file_path, 'r') as f:
            target = np.asarray(f[TARGET_COLUMN], dtype=np.int64).reshape(-1)
        counts += np.bincount(target, minlength=pool.n_classes)
    safe_counts = np.maximum(counts, 1.0)
    weights = safe_counts ** (-float(beta))
    present = counts > 0
    if np.any(present):
        weights[present] /= weights[present].mean()
    weights[~present] = 0.0
    if max_weight is not None:
        weights = np.clip(weights, 0.0, float(max_weight))
    return torch.tensor(weights, dtype=torch.float32)
def energy_classification_loss(logits, target, *, sigma: float=1.25, hard_fraction: float=0.5, class_weights=None):
    """Ordered categorical loss over physical deposited-energy bins."""
    import torch
    import torch.nn.functional as F
    if sigma <= 0:
        raise ValueError('sigma must be greater than zero')
    if not 0.0 <= hard_fraction <= 1.0:
        raise ValueError('hard_fraction must be between 0 and 1')
    target = target.long().reshape(-1)
    n_classes = logits.shape[-1]
    indices = torch.arange(n_classes, device=logits.device, dtype=logits.dtype)
    distances = indices.unsqueeze(0) - target.to(logits.dtype).unsqueeze(1)
    gaussian_target = torch.exp(-0.5 * torch.square(distances / sigma))
    gaussian_target = gaussian_target / gaussian_target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    hard_target = F.one_hot(target, num_classes=n_classes).to(dtype=logits.dtype)
    soft_target = hard_fraction * hard_target + (1.0 - hard_fraction) * gaussian_target
    log_probabilities = F.log_softmax(logits, dim=-1)
    per_event_loss = -torch.sum(soft_target * log_probabilities, dim=-1)
    if class_weights is not None:
        weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        sample_weights = weights[target]
        return torch.sum(sample_weights * per_event_loss) / sample_weights.sum().clamp_min(1e-12)
    return per_event_loss.mean()
Batch = tuple[np.ndarray, np.ndarray]
BatchProvider = Callable[[int], Batch]
EpochProvider = Callable[[int], Iterable[Batch]]

class EnergyH5EventPool:
    """Read prepared HDF5 blocks and provide generic CNP batches."""
    def __init__(self, directory: str | Path, *, theta_headers: Sequence[str]=THETA_HEADERS, phi_headers: Sequence[str]=PHI_HEADERS, n_energy_bins: int, seed: int=42, cache_files: bool=True) -> None:
        self.directory = Path(directory)
        self.theta_headers = list(theta_headers)
        self.phi_headers = list(phi_headers)
        self.n_energy_bins = int(n_energy_bins)
        self.n_classes = self.n_energy_bins
        self.rng = np.random.default_rng(seed)
        self.cache_files = bool(cache_files)
        self._cache: dict[Path, tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
        self._row_count_cache: dict[Path, int] = {}
        if not self.directory.exists():
            raise FileNotFoundError(f'H5 directory does not exist: {self.directory}')
        self.files = sorted((p for p in self.directory.rglob('*.h5') if p.is_file()))
        if not self.files:
            raise FileNotFoundError(f'No H5 files found in {self.directory}')
    @staticmethod
    def _decode_labels(arr: np.ndarray) -> list[str]:
        return [item.decode('utf-8') if isinstance(item, (bytes, np.bytes_)) else str(item) for item in arr]
    @staticmethod
    def _read_meta(f: h5py.File) -> dict[str, np.ndarray]:
        if 'meta' not in f:
            return {}
        return {key: np.asarray(f['meta'][key]) for key in f['meta'].keys()}
    def _load_one(self, file_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        if self.cache_files and file_path in self._cache:
            return self._cache[file_path]
        with h5py.File(file_path, 'r') as f:
            required = {'theta', 'phi', TARGET_COLUMN}
            missing = required - set(f.keys())
            if missing:
                raise ValueError(f'{file_path.name}: missing HDF5 datasets {sorted(missing)}')
            theta = np.asarray(f['theta'], dtype=np.float32)
            phi = np.asarray(f['phi'], dtype=np.float32)
            target = np.asarray(f[TARGET_COLUMN], dtype=np.int64).reshape(-1)
            meta = self._read_meta(f)
            if theta.ndim != 2 or phi.ndim != 2:
                raise ValueError(f'{file_path.name}: theta and phi must both be 2D')
            if len(theta) != len(phi) or len(phi) != len(target):
                raise ValueError(f'{file_path.name}: row count mismatch')
            if theta.shape[1] != len(self.theta_headers):
                raise ValueError(f'{file_path.name}: theta dim/header mismatch')
            if phi.shape[1] != len(self.phi_headers):
                raise ValueError(f'{file_path.name}: phi dim/header mismatch')
            if len(target):
                y_min, y_max = (int(target.min()), int(target.max()))
                if y_min < 0 or y_max >= self.n_classes:
                    raise ValueError(f'{file_path.name}: energy class must be in [0, {self.n_classes - 1}], got min={y_min}, max={y_max}')
            if 'theta_labels' in f:
                labels = self._decode_labels(np.asarray(f['theta_labels']))
                if labels != self.theta_headers:
                    raise ValueError(f'Theta labels mismatch in {file_path.name}')
            if 'phi_labels' in f:
                labels = self._decode_labels(np.asarray(f['phi_labels']))
                if labels != self.phi_headers:
                    raise ValueError(f'Phi labels mismatch in {file_path.name}: file has {labels}, expected {self.phi_headers}. Re-run data preparation to regenerate the HDF5 blocks.')
            if 'target_headers' in f:
                labels = self._decode_labels(np.asarray(f['target_headers']))
                if labels != [TARGET_COLUMN]:
                    raise ValueError(f'Target headers mismatch in {file_path.name}')
            if 'fidelity' not in meta:
                raise ValueError(f'{file_path.name}: missing required meta/fidelity')
            fidelity = pd.Series(np.asarray(meta['fidelity']).reshape(-1))
            if len(fidelity) == 1 and len(target) != 1:
                fidelity = pd.Series(np.repeat(fidelity.iloc[0], len(target)))
            if len(fidelity) != len(target):
                raise ValueError(f'{file_path.name}: fidelity has {len(fidelity)} values for {len(target)} events')
            meta['fidelity'] = _validate_fidelity_series(fidelity, context=f'{file_path.name} meta/fidelity').to_numpy(dtype=np.int32)
            # x = np.concatenate([theta, phi], axis=1).astype(np.float32)
            n_pos = len(POSITION_HEADERS)
            if self.phi_headers[:n_pos] != POSITION_HEADERS:
                raise ValueError(f'phi_headers must start with {POSITION_HEADERS}, got {self.phi_headers}')
            x = cnp.build_cnp_features(theta, phi[:, :n_pos], r_ref=2200.0, z_ref=2200.0)
            if phi.shape[1] > n_pos:
                x = np.concatenate([x, scale_extra_inputs(phi[:, n_pos:], self.phi_headers[n_pos:])], axis=1).astype(np.float32)
        result = (x, target, meta)
        if self.cache_files:
            self._cache[file_path] = result
        return result
    def _count_rows_one(self, file_path: Path) -> int:
        if file_path in self._row_count_cache:
            return self._row_count_cache[file_path]
        with h5py.File(file_path, 'r') as f:
            count = int(f[TARGET_COLUMN].shape[0])
        self._row_count_cache[file_path] = count
        return count
    def _choose_files(self, files_per_batch: int) -> list[Path]:
        if files_per_batch <= 0:
            raise ValueError('files_per_batch must be positive')
        count = min(int(files_per_batch), len(self.files))
        if count == len(self.files):
            return list(self.files)
        indices = self.rng.choice(len(self.files), size=count, replace=False)
        return [self.files[int(i)] for i in indices]
    def sample_batch(self, batch_size: int, files_per_batch: int=32) -> Batch:
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        chosen = self._choose_files(files_per_batch)
        per_file = max(1, int(np.ceil(batch_size / len(chosen))))
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for file_path in chosen:
            x, y, _meta = self._load_one(file_path)
            if len(y) == 0:
                continue
            indices = self.rng.integers(0, len(y), size=per_file)
            x_parts.append(x[indices])
            y_parts.append(y[indices])
        if not x_parts:
            raise RuntimeError('Could not sample a non-empty batch from HDF5 files')
        return (np.vstack(x_parts).astype(np.float32)[:batch_size], np.concatenate(y_parts).astype(np.int64)[:batch_size])
    def iter_epoch_batches(self, batch_size: int, files_per_batch: int=32, *, shuffle: bool=True, drop_last: bool=False) -> Iterator[Batch]:
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        if files_per_batch <= 0:
            raise ValueError('files_per_batch must be positive')
        file_order = list(self.files)
        if shuffle and len(file_order) > 1:
            order = self.rng.permutation(len(file_order))
            file_order = [file_order[int(i)] for i in order]
        x_buffer: list[np.ndarray] = []
        y_buffer: list[np.ndarray] = []
        for file_start in range(0, len(file_order), files_per_batch):
            for file_path in file_order[file_start:file_start + files_per_batch]:
                x, y, _meta = self._load_one(file_path)
                if len(y) == 0:
                    continue
                if shuffle and len(y) > 1:
                    order = self.rng.permutation(len(y))
                    x = x[order]
                    y = y[order]
                x_buffer.append(x)
                y_buffer.append(y)
            if not x_buffer:
                continue
            x_all = np.vstack(x_buffer).astype(np.float32)
            y_all = np.concatenate(y_buffer).astype(np.int64)
            if shuffle and len(y_all) > 1:
                order = self.rng.permutation(len(y_all))
                x_all = x_all[order]
                y_all = y_all[order]
            while len(y_all) >= batch_size:
                yield (x_all[:batch_size], y_all[:batch_size])
                x_all = x_all[batch_size:]
                y_all = y_all[batch_size:]
            x_buffer = [x_all] if len(y_all) else []
            y_buffer = [y_all] if len(y_all) else []
        if y_buffer and len(y_buffer[0]) and (not drop_last):
            yield (x_buffer[0], y_buffer[0])
    def total_events(self) -> int:
        return sum((self._count_rows_one(file_path) for file_path in self.files))
    def iter_file_data(self) -> Iterator[tuple[Path, np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
        for file_path in self.files:
            x, y, meta = self._load_one(file_path)
            yield (file_path, x.astype(np.float32), y.astype(np.int64), meta)
@dataclass
class EnergyCNPProviders:
    """Training, validation, and inference-context providers for the CNP."""
    training_pool: EnergyH5EventPool
    validation_pool: Optional[EnergyH5EventPool]
    inference_pool: EnergyH5EventPool
    files_per_batch_train: int = 32
    files_per_batch_validation: int = 16
    def train_batch_fn(self, batch_size: int) -> Batch:
        return self.training_pool.sample_batch(batch_size, files_per_batch=self.files_per_batch_train)
    def validation_batch_fn(self, batch_size: int) -> Batch:
        pool = self.validation_pool or self.training_pool
        return pool.sample_batch(batch_size, files_per_batch=self.files_per_batch_validation)
    def epoch_batches_fn(self, batch_size: int) -> Iterable[Batch]:
        return self.training_pool.iter_epoch_batches(batch_size, files_per_batch=self.files_per_batch_train, shuffle=True, drop_last=False)
    def inference_context_fn(self, context_size: int) -> Batch:
        return self.inference_pool.sample_batch(context_size, files_per_batch=self.files_per_batch_train)
def build_energy_cnp_providers(
    prepared_dir: str | Path, *, n_energy_bins: int,
    theta_headers: Sequence[str]=THETA_HEADERS, phi_headers: Sequence[str]=PHI_HEADERS,
    files_per_batch_train: int=32, files_per_batch_validation: Optional[int]=None,
    seed: int=42, cache_training_files: bool=True,
) -> EnergyCNPProviders:
    """Build all CNP providers from a prepared energy dataset."""
    prepared_dir = Path(prepared_dir)
    validation_files_per_batch = int(files_per_batch_validation if files_per_batch_validation is not None else max(1, files_per_batch_train // 2))
    training_pool = EnergyH5EventPool(prepared_dir / 'training', theta_headers=theta_headers, phi_headers=phi_headers, n_energy_bins=n_energy_bins, seed=seed, cache_files=cache_training_files)
    validation_dir = prepared_dir / 'validation'
    validation_files = sorted((p for p in validation_dir.rglob('*.h5') if p.is_file())) if validation_dir.exists() else []
    if validation_files:
        validation_pool: Optional[EnergyH5EventPool] = EnergyH5EventPool(
            validation_dir,
            theta_headers=theta_headers,
            phi_headers=phi_headers,
            n_energy_bins=n_energy_bins,
            seed=seed + 1,
            cache_files=False,
        )
    else:
        validation_pool = None
        print('[warn] No held-out validation HDF5 blocks were found; validation_batch_fn will sample from the training pool.')
    inference_pool = EnergyH5EventPool(prepared_dir / 'training', theta_headers=theta_headers, phi_headers=phi_headers, n_energy_bins=n_energy_bins, seed=seed + 104729, cache_files=False)
    return EnergyCNPProviders(
        training_pool=training_pool,
        validation_pool=validation_pool,
        inference_pool=inference_pool,
        files_per_batch_train=int(files_per_batch_train),
        files_per_batch_validation=validation_files_per_batch,
    )

# -----------------------------------------------------------------------------
# MF-GP

@dataclass(slots=True)
class EnergyMFGPValidationData:
    """MF-GP validation inputs and high-fidelity ROI-efficiency truth values."""
    x: np.ndarray
    y_true: np.ndarray
    frame: pd.DataFrame
    input_names: list[str]
def energy_roi_bounds(target_energy: float, target_half_width: float) -> tuple[float, float]:
    """Return the inclusive physical energy window used for the MF-GP scalar."""
    target_energy = float(target_energy)
    target_half_width = float(target_half_width)
    if not np.isfinite(target_energy):
        raise ValueError('target_energy must be finite')
    if not np.isfinite(target_half_width) or target_half_width <= 0:
        raise ValueError('target_half_width must be finite and positive')
    return (target_energy - target_half_width, target_energy + target_half_width)
def energy_roi_bin_mask(energy_centers: np.ndarray | pd.Series, *, target_energy: float, target_half_width: float) -> np.ndarray:
    """Select energy bins whose centers lie inside the configured ROI."""
    centers = np.asarray(energy_centers, dtype=float)
    if not np.isfinite(centers).all():
        raise ValueError('energy_center contains non-finite values')
    energy_low, energy_high = energy_roi_bounds(target_energy, target_half_width)
    return (centers >= energy_low) & (centers <= energy_high)
def _load_energy_mfgp_rows(cnp_prediction_path: str | Path, *, iteration: int=0) -> pd.DataFrame:
    """Load CNP output and keep bins inside the ROI stored in the energy output."""
    cnp_prediction_path = Path(cnp_prediction_path)
    if not cnp_prediction_path.exists():
        raise FileNotFoundError(f'CNP prediction file does not exist: {cnp_prediction_path}')
    df = pd.read_csv(cnp_prediction_path)
    required = {*THETA_HEADERS, 'iteration', 'fidelity', 'energy_bin', 'energy_center', 'y_cnp', 'y_cnp_err', 'y_raw', 'target_energy', 'target_half_width'}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f'CNP prediction file is missing required energy-ROI columns. Re-run run_energy_cnp_prediction with the current energy config. Missing: {missing}')
    numeric_columns = [*THETA_HEADERS, 'iteration', 'fidelity', 'energy_bin', 'energy_center', 'y_cnp', 'y_cnp_err', 'y_raw', 'target_energy', 'target_half_width']
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    if df[numeric_columns].isna().any().any():
        bad = [column for column in numeric_columns if df[column].isna().any()]
        raise ValueError(f'CNP prediction file contains non-numeric values in {bad}')
    df['fidelity'] = _validate_fidelity_series(df['fidelity'], context=f'MF-GP adapter input {cnp_prediction_path.name}').astype(np.int32)
    bins = df['energy_bin'].to_numpy(dtype=float)
    if not np.allclose(bins, np.rint(bins)):
        raise ValueError('energy_bin contains non-integer values')
    df['energy_bin'] = np.rint(bins).astype(np.int32)
    if (df['energy_bin'] < 0).any():
        raise ValueError('energy_bin must use zero-indexed non-negative classes')
    df = df[df['iteration'].astype(int) == int(iteration)].copy()
    if df.empty:
        raise ValueError(f'No CNP prediction rows found for iteration={iteration}')
    roi_pairs = df[['target_energy', 'target_half_width']].drop_duplicates()
    if len(roi_pairs) != 1:
        raise ValueError('CNP prediction rows contain multiple target-energy ROI settings. Use one energy configuration per MF-GP dataset.')
    target_energy = float(roi_pairs.iloc[0]['target_energy'])
    target_half_width = float(roi_pairs.iloc[0]['target_half_width'])
    energy_low, energy_high = energy_roi_bounds(target_energy, target_half_width)
    keys = [*THETA_HEADERS, 'fidelity', 'energy_bin']
    if df.duplicated(keys).any():
        if 'n_samples' in df.columns:
            weights = pd.to_numeric(df['n_samples'], errors='coerce').to_numpy(dtype=float)
        else:
            weights = np.ones(len(df), dtype=float)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError('n_samples must be finite and positive')
        work = df.copy()
        work['_w'] = weights
        work['_y_cnp_w'] = work['y_cnp'] * work['_w']
        work['_y_raw_w'] = work['y_raw'] * work['_w']
        work['_err_sq_w'] = np.square(work['y_cnp_err']) * work['_w']
        df = work.groupby(keys, as_index=False, sort=True).agg(
            energy_center=('energy_center', 'first'),
            _w=('_w', 'sum'),
            _y_cnp_w=('_y_cnp_w', 'sum'),
            _y_raw_w=('_y_raw_w', 'sum'),
            _err_sq_w=('_err_sq_w', 'sum'),
        )
        df['y_cnp'] = df['_y_cnp_w'] / df['_w']
        df['y_raw'] = df['_y_raw_w'] / df['_w']
        df['y_cnp_err'] = np.sqrt(df['_err_sq_w'] / df['_w'])
        df['iteration'] = int(iteration)
        df['target_energy'] = target_energy
        df['target_half_width'] = target_half_width
    roi_mask = energy_roi_bin_mask(df['energy_center'], target_energy=target_energy, target_half_width=target_half_width)
    df = df.loc[roi_mask].copy()
    if df.empty:
        raise ValueError(f'No energy bins fall inside the configured ROI [{energy_low:.6g}, {energy_high:.6g}]')
    expected_bins = set(df['energy_bin'].astype(int).unique().tolist())
    problems: list[str] = []
    for key, group in df.groupby([*THETA_HEADERS, 'fidelity'], sort=False):
        values = group['energy_bin'].astype(int)
        actual = set(values.tolist())
        missing_bins = sorted(expected_bins - actual)
        duplicate_bins = sorted(values[values.duplicated()].unique().tolist())
        if missing_bins or duplicate_bins:
            problems.append(f'{key}: missing={missing_bins}, duplicates={duplicate_bins}')
    if problems:
        raise ValueError('Each detector geometry/fidelity must contain exactly one row for every energy bin selected by the ROI.\n' + '\n'.join(problems[:10]))
    df['roi_energy_min'] = energy_low
    df['roi_energy_max'] = energy_high
    return df.sort_values([*THETA_HEADERS, 'fidelity', 'energy_bin']).reset_index(drop=True)
def build_energy_mfgp_training_data(cnp_prediction_path: str | Path, *, iteration: int=0) -> mfgp.MFGPTrainingData:
    """Collapse LF/HF energy spectra into one ROI-efficiency scalar per geometry."""
    df = _load_energy_mfgp_rows(cnp_prediction_path, iteration=iteration)
    lf = df[df['fidelity'] == 0].copy()
    hf = df[df['fidelity'] == 1].copy()
    if lf.empty:
        raise ValueError('Energy CNP training output contains no fidelity=0 low-fidelity rows')
    if hf.empty:
        raise ValueError('Energy CNP training output contains no fidelity=1 high-fidelity rows')
    lf = (
        lf.groupby(THETA_HEADERS, as_index=False, sort=True)
        .agg(
            y_lf=('y_cnp', 'sum'),
            y_lf_err=('y_cnp_err', lambda values: float(
                np.sqrt(np.sum(np.square(values.to_numpy(dtype=float))))
            )),
        )
        .sort_values(THETA_HEADERS, kind='mergesort')
        .reset_index(drop=True)
    )
    hf = hf.groupby(THETA_HEADERS, as_index=False, sort=True).agg(y_hf=('y_raw', 'sum')).sort_values(THETA_HEADERS, kind='mergesort').reset_index(drop=True)
    x_lf = lf[THETA_HEADERS].to_numpy(dtype=float)
    y_lf = lf['y_lf'].to_numpy(dtype=float)
    y_lf_err = lf['y_lf_err'].to_numpy(dtype=float)
    x_hf = hf[THETA_HEADERS].to_numpy(dtype=float)
    y_hf = hf['y_hf'].to_numpy(dtype=float)
    return mfgp.MFGPTrainingData(x_lf=x_lf, y_lf=y_lf, x_hf=x_hf, y_hf=y_hf, y_lf_err=y_lf_err, input_names=list(THETA_HEADERS))
def build_energy_mfgp_validation_data(cnp_prediction_path: str | Path, *, iteration: int=0) -> EnergyMFGPValidationData:
    """Collapse held-out HF energy spectra into ROI-efficiency validation targets."""
    df = _load_energy_mfgp_rows(cnp_prediction_path, iteration=iteration)
    hf = df[df['fidelity'] == 1].copy()
    if hf.empty:
        raise ValueError('Energy CNP validation output contains no fidelity=1 high-fidelity rows')
    validation = hf.groupby(THETA_HEADERS, as_index=False, sort=True).agg(y_true=('y_raw', 'sum')).sort_values(THETA_HEADERS, kind='mergesort').reset_index(drop=True)
    validation['target_energy'] = float(df['target_energy'].iloc[0])
    validation['target_half_width'] = float(df['target_half_width'].iloc[0])
    validation['roi_energy_min'] = float(df['roi_energy_min'].iloc[0])
    validation['roi_energy_max'] = float(df['roi_energy_max'].iloc[0])
    return EnergyMFGPValidationData(x=validation[THETA_HEADERS].to_numpy(dtype=float), y_true=validation['y_true'].to_numpy(dtype=float), frame=validation, input_names=list(THETA_HEADERS))

# -----------------------------------------------------------------------------
# Runners

def run_energy_cnp_training(energy_config_path: str | Path, cnp_config_path: str | Path) -> cnp.TrainResult:
    """Train the generic categorical CNP using energy-specific providers."""
    energy_raw = load_config(energy_config_path)
    cnp_raw = load_config(cnp_config_path)
    energy_cfg = energy_raw.get('energy', {})
    provider_cfg = energy_raw.get('provider', {})
    loss_cfg = energy_raw.get('loss', {})
    run_cfg = cnp_raw.get('run', {})
    training_cfg = cnp_raw.get('training', {})
    context_cfg = cnp_raw.get('context', {})
    model_cfg = cnp_raw.get('model', {})
    optimizer_cfg = cnp_raw.get('optimizer', {})
    prepared_dir = Path(energy_raw['data']['output_dir'])
    n_bins = int(energy_cfg.get('n_energy_bins', 100))
    bins_for_names = EnergyConfig(
        inner_fraction=float(energy_cfg.get('inner_fraction', 0.1)),
        n_energy_bins=n_bins,
        energy_min=float(energy_cfg.get('energy_min', 0.0)),
        energy_max=float(energy_cfg.get('energy_max', 2.5)),
        energy_column=str(energy_cfg.get('energy_column', 'ETPC')),
        energy_unit=str(energy_cfg.get('energy_unit', 'MeV')),
        target_energy=float(energy_cfg.get('target_energy', 2.4)),
        target_half_width=float(energy_cfg.get('target_half_width', 0.1)),
    )
    bins_for_names.validate()
    providers = build_energy_cnp_providers(
        prepared_dir=prepared_dir,
        n_energy_bins=n_bins,
        phi_headers=bins_for_names.phi_headers,
        files_per_batch_train=int(provider_cfg.get('files_per_batch_train', 32)),
        files_per_batch_validation=(
            None
            if provider_cfg.get('files_per_batch_validation') is None
            else int(provider_cfg['files_per_batch_validation'])
        ),
        seed=int(run_cfg.get('seed', 42)),
        cache_training_files=bool(provider_cfg.get('cache_training_files', True)),
    )
    class_weights = None
    if bool(loss_cfg.get('use_class_weights', False)):
        class_weights = compute_energy_class_weights(providers.training_pool, beta=float(loss_cfg.get('class_weight_beta', 0.5)), max_weight=loss_cfg.get('class_weight_max', 20.0))
    loss_fn = partial(energy_classification_loss, sigma=float(loss_cfg.get('sigma', 1.25)), hard_fraction=float(loss_cfg.get('hard_fraction', 0.5)), class_weights=class_weights)
    device = run_cfg.get('device', 'auto')
    if device == 'auto':
        device = None
    edges = bins_for_names.bin_edges
    n_classes = bins_for_names.n_classes
    class_names = [f'energy_{edges[i]:.6g}_{edges[i + 1]:.6g}_{bins_for_names.energy_unit}' for i in range(n_bins)]
    return cnp.train_cnp(
        train_batch_fn=providers.train_batch_fn,
        validation_batch_fn=providers.validation_batch_fn,
        epoch_batches_fn=providers.epoch_batches_fn if bool(training_cfg.get('use_full_epochs', False)) else None,
        inference_context_fn=providers.inference_context_fn,
        loss_fn=loss_fn,
        n_classes=n_classes,
        out_dir=Path(run_cfg.get('output_dir', 'cnp_outputs')),
        version=str(run_cfg.get('version', 'default')),
        epochs=int(training_cfg.get('epochs', 15)),
        steps_per_epoch=int(training_cfg.get('steps_per_epoch', 5000)),
        batch_size=int(training_cfg.get('batch_size', 12000)),
        validation_batch_size=(
            None
            if training_cfg.get('validation_batch_size') is None
            else int(training_cfg['validation_batch_size'])
        ),
        context_ratio=float(context_cfg.get('ratio', 1.0 / 3.0)),
        context_mode=str(context_cfg.get('mode', 'random')),
        inference_context_size=int(context_cfg.get('inference_size', 4096)),
        learning_rate=float(optimizer_cfg.get('learning_rate', 0.0001)),
        weight_decay=float(optimizer_cfg.get('weight_decay', 0.0)),
        repr_dim=int(model_cfg.get('representation_dim', 32)),
        hidden=int(model_cfg.get('hidden_dim', 128)),
        dropout=float(model_cfg.get('dropout', 0.1)),
        monitor_every=int(training_cfg.get('monitor_every', 1000)),
        seed=int(run_cfg.get('seed', 42)),
        device=device,
        input_names=[*THETA_HEADERS, *bins_for_names.phi_headers],
        class_names=class_names,
        warmup_steps=int(training_cfg.get('warmup_steps', 0)),
        warmup_pool_size=int(training_cfg.get('warmup_pool_size', 8)),
        checkpoint_metadata={
            'distribution': 'fiducial_energy',
            'n_energy_bins': n_bins,
            'n_classes': n_classes,
            'energy_min': float(bins_for_names.energy_min),
            'energy_max': float(bins_for_names.energy_max),
            'inner_fraction': float(bins_for_names.inner_fraction),
            'energy_column': bins_for_names.energy_column,
            'energy_unit': bins_for_names.energy_unit,
            'target_energy': float(bins_for_names.target_energy),
            'target_half_width': float(bins_for_names.target_half_width),
            'phi_headers': list(bins_for_names.phi_headers),
            'e0_ref': float(E0_REF),
        },
    )
def run_energy_cnp_prediction(
    energy_config_path: str | Path, cnp_config_path: str | Path, *, split: str='validation',
    model_path: str | Path | None=None, output_path: str | Path | None=None, iteration: int=0,
) -> EnergyPredictionResults:
    """Predict and aggregate the inner-detector energy distribution for one split."""
    energy_raw = load_config(energy_config_path)
    cnp_raw = load_config(cnp_config_path)
    energy_section = energy_raw.get('energy', {})
    run_cfg = cnp_raw.get('run', {})
    prediction_cfg = cnp_raw.get('prediction', {})
    n_bins = int(energy_section.get('n_energy_bins', 100))
    bin_cfg = EnergyConfig(
        inner_fraction=float(energy_section.get('inner_fraction', 0.1)),
        n_energy_bins=n_bins,
        energy_min=float(energy_section.get('energy_min', 0.0)),
        energy_max=float(energy_section.get('energy_max', 2.5)),
        energy_column=str(energy_section.get('energy_column', 'ETPC')),
        energy_unit=str(energy_section.get('energy_unit', 'MeV')),
        target_energy=float(energy_section.get('target_energy', 2.4)),
        target_half_width=float(energy_section.get('target_half_width', 0.1)),
    )
    bin_cfg.validate()
    n_classes = bin_cfg.n_classes
    roi_energy_min, roi_energy_max = bin_cfg.roi_bounds
    bin_table = build_energy_bin_table(bin_cfg).set_index('energy_bin')
    prepared_dir = Path(energy_raw['data']['output_dir'])
    split = split.lower()
    if split == 'training':
        pool_dir = prepared_dir / 'training'
    elif split == 'validation':
        pool_dir = prepared_dir / 'validation'
    else:
        raise ValueError("split must be either 'training' or 'validation'")
    pool = EnergyH5EventPool(pool_dir, theta_headers=THETA_HEADERS, phi_headers=bin_cfg.phi_headers, n_energy_bins=n_bins, seed=int(run_cfg.get('seed', 42)), cache_files=False)
    cnp_output_dir = Path(run_cfg.get('output_dir', 'cnp_outputs'))
    cnp_output_dir.mkdir(parents=True, exist_ok=True)
    version = str(run_cfg.get('version', 'default'))
    if model_path is None:
        model_path = cnp_output_dir / f'cnp_{version}_model.pth'
    if output_path is None:
        output_path = cnp_output_dir / (f'cnp_{version}_output.csv' if split == 'training' else f'cnp_{version}_output_validation.csv')
    model_path = Path(model_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        raise FileNotFoundError(f'CNP model does not exist: {model_path}')
    device = run_cfg.get('device', 'auto')
    if device == 'auto':
        device = None
    mc_samples = int(prediction_cfg.get('mc_samples', 30))
    chunk_size = int(prediction_cfg.get('chunk_size', 20000))
    accumulators: dict[tuple, dict[str, object]] = {}
    total_events = 0
    pbar = tqdm(pool.iter_file_data(), total=len(pool.files), desc=f'Predicting {split}', unit='file')
    for file_path, x, true_bin, meta in pbar:
        n_events = len(true_bin)
        if n_events == 0:
            continue
        pbar.set_postfix(file=file_path.name, events=f'{n_events:,}')
        prediction = cnp.predict_distribution(model_path=model_path, x=x, mc_samples=mc_samples, chunk_size=chunk_size, device=device)
        probabilities = np.asarray(prediction.probabilities, dtype=np.float64)
        uncertainties = np.asarray(prediction.uncertainty, dtype=np.float64)
        true_bin = np.asarray(true_bin, dtype=np.int64).reshape(-1)
        expected_shape = (n_events, n_classes)
        if probabilities.shape != expected_shape:
            raise ValueError(f'{file_path.name}: prediction shape {probabilities.shape} does not match expected {expected_shape}')
        if uncertainties.shape != expected_shape:
            raise ValueError(f'{file_path.name}: uncertainty shape {uncertainties.shape} does not match expected {expected_shape}')
        split_name = _prediction_meta_array(meta, 'split_name', n_events, file_path=file_path).astype(str)
        fidelity = _prediction_meta_array(meta, 'fidelity', n_events, file_path=file_path).astype(np.int32)
        detector_R = _prediction_meta_array(meta, 'detector_R', n_events, file_path=file_path).astype(float)
        detector_Z = _prediction_meta_array(meta, 'detector_Z', n_events, file_path=file_path).astype(float)
        detector_z_center = _prediction_meta_array(meta, 'detector_z_center', n_events, file_path=file_path).astype(float)
        inner_fraction = _prediction_meta_array(meta, 'inner_fraction', n_events, file_path=file_path).astype(float)
        event_weight = _prediction_meta_array(meta, 'weight', n_events, file_path=file_path).astype(float) if 'weight' in meta else np.ones(n_events)
        group_data = pd.DataFrame(
            {
                'split_name': split_name,
                'fidelity': fidelity,
                'detector_R': detector_R,
                'detector_Z': detector_Z,
                'detector_z_center': detector_z_center,
                'inner_fraction': inner_fraction,
            }
        )
        group_columns = ['split_name', 'fidelity', 'detector_R', 'detector_Z', 'detector_z_center', 'inner_fraction']
        for group_key, indices in group_data.groupby(group_columns, sort=False).indices.items():
            indices = np.asarray(indices, dtype=np.int64)
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            if group_key not in accumulators:
                accumulators[group_key] = {
                    'n_samples': 0,
                    'weight_sum': 0.0,
                    'probability_sum': np.zeros(n_classes, dtype=np.float64),
                    'uncertainty_sq_sum': np.zeros(n_classes, dtype=np.float64),
                    'truth_count': np.zeros(n_classes, dtype=np.float64),
                }
            state = accumulators[group_key]
            w = event_weight[indices]
            state['n_samples'] += len(indices)
            state['weight_sum'] += float(w.sum())
            state['probability_sum'] += (w[:, None] * probabilities[indices]).sum(axis=0)
            state['uncertainty_sq_sum'] += np.square(w[:, None] * uncertainties[indices]).sum(axis=0)
            state['truth_count'] += np.bincount(true_bin[indices], weights=w, minlength=n_classes)
        total_events += n_events
    rows: list[dict] = []
    for group_key, state in accumulators.items():
        split_value, fidelity_value, detector_R_value, detector_Z_value, detector_z_center_value, inner_fraction_value = group_key
        n_samples = int(state['n_samples'])
        if n_samples <= 0:
            continue
        weight_sum = float(state['weight_sum'])
        y_cnp_all = state['probability_sum'] / weight_sum
        y_cnp_err_all = np.sqrt(state['uncertainty_sq_sum']) / weight_sum
        y_raw_all = state['truth_count'] / weight_sum
        for energy_bin in range(n_bins):
            bin_info = bin_table.loc[energy_bin]
            rows.append(
                {
                    'iteration': int(iteration),
                    'split_name': str(split_value),
                    'fidelity': int(fidelity_value),
                    'n_samples': n_samples,
                    'detector_R': float(detector_R_value),
                    'detector_Z': float(detector_Z_value),
                    'detector_z_center': float(detector_z_center_value),
                    'inner_fraction': float(inner_fraction_value),
                    'energy_unit': bin_cfg.energy_unit,
                    'target_energy': float(bin_cfg.target_energy),
                    'target_half_width': float(bin_cfg.target_half_width),
                    'roi_energy_min': float(roi_energy_min),
                    'roi_energy_max': float(roi_energy_max),
                    'energy_bin': int(energy_bin),
                    'energy_low': float(bin_info['energy_low']),
                    'energy_high': float(bin_info['energy_high']),
                    'energy_center': float(bin_info['energy_center']),
                    'y_cnp': float(y_cnp_all[energy_bin]),
                    'y_cnp_err': float(y_cnp_err_all[energy_bin]),
                    'y_raw': float(y_raw_all[energy_bin]),
                    'source_file': 'aggregated_inner_energy_predictions',
                }
            )
    if not rows:
        raise RuntimeError(f'CNP prediction produced no energy rows for split {split!r}')
    prediction_df = pd.DataFrame(rows).sort_values(['split_name', 'fidelity', 'detector_R', 'detector_Z', 'energy_bin']).reset_index(drop=True)
    prediction_df.to_csv(output_path, index=False)
    print()
    print(f'Prediction split:  {split}')
    print(f'Predicted inner events: {total_events:,}')
    print(f'Prediction groups:  {len(accumulators):,}')
    print(f'Saved predictions: {output_path}')
    return EnergyPredictionResults(prediction_path=output_path, n_events=total_events, n_groups=len(accumulators))
def run_energy_mfgp_training(cnp_prediction_path: str | Path, mfgp_config_path: str | Path, *, iteration: int=0) -> mfgp.MFGPTrainResult:
    """Train the generic MF-GP on the ROI efficiency stored by the energy pipeline."""
    training_data = build_energy_mfgp_training_data(cnp_prediction_path, iteration=iteration)
    return mfgp.run_mfgp_training(mfgp_config_path, training_data)
def run_energy_mfgp_prediction(
    cnp_prediction_path: str | Path, mfgp_config_path: str | Path, *, model_path: str | Path,
    iteration: int=0, output_path: str | Path | None=None, metrics_path: str | Path | None=None,
    normalize_distribution: bool=True,
) -> mfgp.MFGPPredictionResults:
    """Evaluate held-out ROI efficiency; ``normalize_distribution`` is compatibility-only."""
    _ = normalize_distribution
    validation_data = build_energy_mfgp_validation_data(cnp_prediction_path, iteration=iteration)
    result = mfgp.run_mfgp_prediction(
        mfgp_config_path,
        model_path=model_path,
        x=validation_data.x,
        y_true=validation_data.y_true,
        output_path=output_path,
        metrics_path=metrics_path,
    )
    for column in ('target_energy', 'target_half_width', 'roi_energy_min', 'roi_energy_max'):
        result.frame[column] = validation_data.frame[column].to_numpy()
    if result.output_path is not None:
        result.frame.to_csv(result.output_path, index=False)
    return result

# -----------------------------------------------------------------------------
# Analysis helpers
# -----------------------------------------------------------------------------
def aggregate_energy_prediction_distribution(prediction_path: str | Path, *, fidelity: int | None=None, iteration: int=0) -> pd.DataFrame:
    """Combine all detector geometries/files into one event-weighted energy spectrum."""
    prediction_path = Path(prediction_path)
    df = pd.read_csv(prediction_path)
    required = {'iteration', 'fidelity', 'n_samples', 'energy_bin', 'energy_low', 'energy_high', 'energy_center', 'y_cnp', 'y_cnp_err', 'y_raw'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Prediction CSV is missing required columns: {sorted(missing)}')
    df = df[df['iteration'].astype(int) == int(iteration)].copy()
    if fidelity is not None:
        df = df[df['fidelity'].astype(int) == int(fidelity)].copy()
    if df.empty:
        raise ValueError('No prediction rows remain after applying iteration/fidelity selection')
    weights = pd.to_numeric(df['n_samples'], errors='raise').to_numpy(dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('n_samples must be finite and positive')
    work = df.copy()
    work['_w'] = weights
    work['_y_cnp_w'] = work['y_cnp'].to_numpy(dtype=float) * weights
    work['_y_raw_w'] = work['y_raw'].to_numpy(dtype=float) * weights
    work['_err_num_sq'] = np.square(work['y_cnp_err'].to_numpy(dtype=float) * weights)
    group_cols = ['energy_bin', 'energy_low', 'energy_high', 'energy_center']
    aggregate = (
        work.groupby(group_cols, as_index=False, sort=True)
        .agg(
            n_samples=('_w', 'sum'),
            y_cnp_sum=('_y_cnp_w', 'sum'),
            y_raw_sum=('_y_raw_w', 'sum'),
            err_num_sq=('_err_num_sq', 'sum'),
        )
        .sort_values('energy_bin', kind='mergesort')
        .reset_index(drop=True)
    )
    aggregate['y_cnp'] = aggregate['y_cnp_sum'] / aggregate['n_samples']
    aggregate['y_raw'] = aggregate['y_raw_sum'] / aggregate['n_samples']
    aggregate['y_cnp_err'] = np.sqrt(aggregate['err_num_sq']) / aggregate['n_samples']
    aggregate['residual'] = aggregate['y_cnp'] - aggregate['y_raw']
    aggregate['absolute_error'] = np.abs(aggregate['residual'])
    return aggregate[group_cols + ['n_samples', 'y_raw', 'y_cnp', 'y_cnp_err', 'residual', 'absolute_error']]
