"""Pieces shared by the shell and energy targets: input columns, manifest loading, LF/HF splitting,
HDF5 block planning, CNP input construction and a few runner helpers.

Anything here must mean the same thing for every target. Target-specific labels, losses settings and
the CNP -> MF-GP collapse stay in shell.py / energy.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from xlzd.model import cnp, mfgp
from xlzd.shared.paths import MANIFEST_NAME

THETA_HEADERS = ["detector_R", "detector_Z"]
POSITION_HEADERS = ["s_r", "s_z_from_center"]
DIRECTION_HEADERS = ["dir_r", "dir_z"]
ENERGY_INPUT_HEADERS = ["E0"]
PHI_HEADERS = [*POSITION_HEADERS, *DIRECTION_HEADERS, *ENERGY_INPUT_HEADERS]
RAW_DIRECTION_COLUMNS = ["dirX", "dirY", "dirZ"]
SIM_INPUT_COLUMNS = [*RAW_DIRECTION_COLUMNS, "E0", "weight"]  # required in every simulation CSV
E0_REF = 2.5  # MeV; scale applied to the E0 input so it is O(1)
R_REF = 2200.0  # mm; geometry scale for cnp.build_cnp_features (pick above the largest radius explored)
Z_REF = 2200.0  # mm; same for half-height


@dataclass
class HFValidationSplitConfig:
    """Config for holding out a fraction of HF events for validation"""
    validation_fraction: float = 0.4
    random_seed: int = 42

    def validate(self) -> None:
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError(f"Validation Fraction must be between 0 and 1, got {self.validation_fraction}")


def _validate_fidelity_series(values: pd.Series, *, context: str) -> pd.Series:
    """Return integer fidelity values and reject anything other than 0 or 1"""
    numeric = pd.to_numeric(values, errors="coerce")
    invalid_numeric = numeric.isna() | ~np.isfinite(numeric.to_numpy(dtype=float))
    non_integer = numeric.notna() & ~np.isclose(
        numeric.to_numpy(dtype=float),
        np.rint(numeric.to_numpy(dtype=float)),
    )
    invalid_binary = numeric.notna() & ~numeric.isin({0, 1})
    invalid = invalid_numeric | non_integer | invalid_binary

    if invalid.any():
        bad_rows = values.index[invalid].tolist()
        bad_values = values.loc[invalid].tolist()
        raise ValueError(
            f"{context} contains invalid fidelity values at rows {bad_rows}: {bad_values}. "
            "Fidelity must be exactly 0 (low fidelity) or 1 (high fidelity)."
        )

    return numeric.astype(np.int32)


def _as_h5_array(value: object) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind in {"U", "O"}:
        arr = arr.astype("S")
    return arr


def block_range(blocks: Sequence[pd.DataFrame]) -> tuple[int, int]:
    if not blocks:
        return 0, 0
    sizes = [len(block) for block in blocks]
    return int(min(sizes)), int(max(sizes))


def _prediction_meta_array(meta: dict[str, np.ndarray], key: str, n_events: int, *, file_path: Path) -> np.ndarray:
    if key not in meta:
        raise ValueError(f"{file_path.name}: missing required metadata field {key!r}")

    values = np.asarray(meta[key]).reshape(-1)
    if len(values) == 1 and n_events != 1:
        values = np.repeat(values[0], n_events)
    if len(values) != n_events:
        raise ValueError(f"{file_path.name}: metadata {key!r} has {len(values)} values for {n_events} events")

    if values.dtype.kind == "S":
        values = np.char.decode(values, "utf-8")
    elif values.dtype.kind == "O":
        values = np.asarray([
            value.decode("utf-8")
            if isinstance(value, (bytes, np.bytes_))
            else value
            for value in values
        ])

    return values


def load_file_manifest(input_dir: Path, manifest_name: str = MANIFEST_NAME) -> pd.DataFrame:
    """
    Loads data manifest of input files

    Structure:
        filename   Name of file, extension included
        R          Maximum radius of the detector
        Z          Maximum Z (half-height) of the detector
        z_center   z of the detector center in the file's coordinates (the half-height: data are bottom-origin)
        fidelity   0 for LF, 1 for HF
    """
    manifest_path = input_dir / manifest_name
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest file {manifest_path}")
    manifest = pd.read_csv(manifest_path,
                           na_values=["", "None", "none", "NULL", "null", "NaN", "nan"],
                           keep_default_na=True)

    required = {"filename", "R", "Z", "z_center", "fidelity"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns {sorted(missing)}")

    manifest = manifest.copy()
    manifest["filename"] = manifest["filename"].astype(str).str.strip()
    for column in ("R", "Z", "z_center"):
        manifest[column] = pd.to_numeric(manifest[column], errors="coerce")
    manifest["fidelity"] = _validate_fidelity_series(
        manifest["fidelity"],
        context="file_manifest.csv",
    )
    if manifest[["R", "Z", "z_center"]].isna().any().any():
        raise ValueError("Manifest contains missing/non-numeric R, Z, or z_center values")
    if manifest["filename"].isna().any() or (manifest["filename"] == "").any():
        raise ValueError("Manifest contains missing filename values.")
    manifest["filename"] = manifest["filename"].astype(str)
    manifest["R"] = manifest["R"].astype(float)
    manifest["Z"] = manifest["Z"].astype(float)
    manifest["z_center"] = manifest["z_center"].astype(float)
    manifest["fidelity"] = manifest["fidelity"].astype(np.int32)

    return manifest


def get_manifest_file_path(input_dir: Path, file_name: str) -> Path:
    path = input_dir / file_name
    if not path.exists():
        raise FileNotFoundError(f"Manifest entry points to missing file {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Manifest entry is not a file {path}")

    return path


def split_hf_training_validation_indices(
    events: pd.DataFrame,
    *,
    validation_fraction: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index version of the LF/HF split: returns row positions into ``events`` instead of copies.

    Keeps every LF event for training and splits HF events with the same seeded
    permutation as before, so each pool holds exactly the same rows in the same order.
    Fidelity is read from the file manifest.
    """
    if "fidelity" not in events.columns:
        raise ValueError("Events are missing the fidelity column")
    fidelity = _validate_fidelity_series(events["fidelity"], context="Prepared events").to_numpy()
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError(f"Validation fraction must be between 0 and 1")

    lf_rows = np.flatnonzero(fidelity == 0)
    hf_rows = np.flatnonzero(fidelity == 1)
    if hf_rows.size == 0:
        raise ValueError("No HF events were found")

    n_hf = int(hf_rows.size)
    n_validation = int(round(n_hf * float(validation_fraction)))
    if n_hf < 2:
        raise ValueError(f"At least two HF points required")
    n_validation = min(max(1, n_validation), n_hf - 1)

    rng = np.random.default_rng(int(random_seed))
    order = rng.permutation(n_hf)
    hf_validation_rows = hf_rows[order[:n_validation]]
    hf_training_rows = hf_rows[order[n_validation:]]

    print(f"[split] LF training (fidelity=0): {len(lf_rows):,}")
    print(f"[split] HF training (fidelity=1): {len(hf_training_rows):,}")
    print(f"[split] HF validation (fidelity=1): {len(hf_validation_rows):,} ({validation_fraction:.2%} requested)")

    return lf_rows, hf_training_rows, hf_validation_rows


def split_hf_training_validation(
    events: pd.DataFrame,
    *,
    validation_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep every LF event for training and split on HF events (returns DataFrame copies).

    Kept for notebooks; the preparation pipeline uses the index version above to avoid the copies.
    """
    lf_rows, hf_training_rows, hf_validation_rows = split_hf_training_validation_indices(
        events, validation_fraction=validation_fraction, random_seed=random_seed,
    )
    return (
        events.iloc[lf_rows].reset_index(drop=True),
        events.iloc[hf_training_rows].reset_index(drop=True),
        events.iloc[hf_validation_rows].reset_index(drop=True),
    )


def plan_pool_blocks(n_rows: int, *, block_size: int) -> tuple[list[tuple[int, int]], int]:
    """Block boundaries (start, end) and leftover rows, using the same rule as split_pool_into_blocks.

    floor(n_rows / block_size) near-equal blocks, remainder spread so sizes differ by at most one.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    num_blocks = int(n_rows) // int(block_size)
    if num_blocks == 0:
        return [], int(n_rows)
    base_size = int(n_rows) // num_blocks
    remainder = int(n_rows) % num_blocks
    plan: list[tuple[int, int]] = []
    start = 0
    for block_index in range(num_blocks):
        end = start + base_size + (1 if block_index < remainder else 0)
        plan.append((start, end))
        start = end
    return plan, int(n_rows) - start


def iter_pool_blocks(table: pd.DataFrame, rows: np.ndarray, plan: Sequence[tuple[int, int]]) -> Iterator[pd.DataFrame]:
    """Yield one block at a time, gathered from the shared table by row position."""
    for start, end in plan:
        yield table.iloc[rows[start:end]].reset_index(drop=True)


def add_local_direction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rotate the lab-frame source direction into the detector's symmetry frame.

    dir_r: component along the source's outward radial direction (negative = pointing inward).
    dir_z: dirZ with its sign flipped for sources below z_center (negative = toward the midplane).
    The tangential component is fixed by the unit norm up to sign, so it is not an input.
    """
    sx, sy = (df[c].to_numpy(dtype=float) for c in ("sx", "sy"))
    dx, dy, dz = (df[c].to_numpy(dtype=float) for c in RAW_DIRECTION_COLUMNS)
    s_r = np.hypot(sx, sy)
    on_axis = s_r <= 1e-9
    radial = np.where(on_axis, np.hypot(dx, dy), (dx * sx + dy * sy) / np.where(on_axis, 1.0, s_r))
    side = np.where(df["s_z_signed"].to_numpy(dtype=float) < 0.0, -1.0, 1.0)
    out = df.copy()
    out["dir_r"] = radial
    out["dir_z"] = dz * side
    return out


def scale_extra_inputs(values: np.ndarray, headers: Sequence[str]) -> np.ndarray:
    """Scale non-position CNP inputs (direction cosines are already O(1); E0 is divided by E0_REF)."""
    out = np.asarray(values, dtype=np.float32).copy()
    for j, name in enumerate(headers):
        if name == "E0":
            out[:, j] /= np.float32(E0_REF)
    return out


def build_cnp_inputs(theta: np.ndarray, phi: np.ndarray, phi_headers: Sequence[str]) -> np.ndarray:
    """The CNP's x: scaled geometry + fractional source position, then direction and E0 / E0_REF.

    Used for training batches and for holdout prediction, so both see identical inputs.
    """
    n_pos = len(POSITION_HEADERS)
    if list(phi_headers[:n_pos]) != POSITION_HEADERS:
        raise ValueError(f"phi_headers must start with {POSITION_HEADERS}, got {list(phi_headers)}")
    x = cnp.build_cnp_features(theta, phi[:, :n_pos], r_ref=R_REF, z_ref=Z_REF)
    if phi.shape[1] > n_pos:
        x = np.concatenate([x, scale_extra_inputs(phi[:, n_pos:], list(phi_headers)[n_pos:])], axis=1)
    return x.astype(np.float32)


def plan_all_rows(n_rows: int, *, block_size: int) -> list[tuple[int, int]]:
    """Near-equal blocks of at most block_size that cover every row (used for holdout, where nothing may be dropped)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if n_rows <= 0:
        return []
    num_blocks = int(np.ceil(n_rows / block_size))
    edges = np.linspace(0, n_rows, num_blocks + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def resolve_device(run_cfg: dict) -> str | None:
    device = run_cfg.get("device", "auto")
    return None if device == "auto" else device


@dataclass(frozen=True)
class HoldoutResult:
    """predict_holdout output: CNP distribution per holdout geometry, then MF-GP scalar vs truth."""

    cnp_prediction_path: Path
    n_events: int
    n_geometries: int
    mfgp: mfgp.MFGPPredictionResults


def predict_mfgp_grid(
    model_path: Path,
    mfgp_config: dict,
    *,
    r_max: float,
    z_max: float,
    n: int = 120,
    output_path: Path | None = None,
) -> mfgp.MFGPPredictionResults:
    """MF-GP mean and uncertainty on an n x n (detector_R, detector_Z) grid from 0 to (r_max, z_max)."""
    R, Z = np.meshgrid(np.linspace(0, r_max, n), np.linspace(0, z_max, n))
    grid = pd.DataFrame({"detector_R": R.ravel(), "detector_Z": Z.ravel()})
    return mfgp.run_mfgp_prediction(mfgp_config, model_path=model_path, x=grid, output_path=output_path)


def cnp_training_kwargs(cnp_raw: dict) -> dict:
    """cnp.train_cnp keyword arguments from configs/<target>/cnp.toml (same keys for every target)."""
    run_cfg = cnp_raw.get("run", {})
    training_cfg = cnp_raw.get("training", {})
    context_cfg = cnp_raw.get("context", {})
    model_cfg = cnp_raw.get("model", {})
    optimizer_cfg = cnp_raw.get("optimizer", {})
    return dict(
        epochs=int(training_cfg.get("epochs", 15)),
        steps_per_epoch=int(training_cfg.get("steps_per_epoch", 5000)),
        batch_size=int(training_cfg.get("batch_size", 12000)),
        validation_batch_size=None if training_cfg.get("validation_batch_size") is None else int(training_cfg["validation_batch_size"]),
        context_ratio=float(context_cfg.get("ratio", 1.0 / 3.0)),
        context_mode=str(context_cfg.get("mode", "random")),
        inference_context_size=int(context_cfg.get("inference_size", 4096)),
        learning_rate=float(optimizer_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
        repr_dim=int(model_cfg.get("representation_dim", 32)),
        hidden=int(model_cfg.get("hidden_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        monitor_every=int(training_cfg.get("monitor_every", 1000)),
        seed=int(run_cfg.get("seed", 42)),
        device=resolve_device(run_cfg),
        warmup_steps=int(training_cfg.get("warmup_steps", 0)),
        warmup_pool_size=int(training_cfg.get("warmup_pool_size", 8)),
    )


def uses_full_epochs(cnp_raw: dict) -> bool:
    return bool(cnp_raw.get("training", {}).get("use_full_epochs", False))


@dataclass(frozen=True)
class CNPPredictionSettings:
    device: str | None
    mc_samples: int
    chunk_size: int
    seed: int


def cnp_prediction_settings(cnp_raw: dict) -> CNPPredictionSettings:
    run_cfg = cnp_raw.get("run", {})
    prediction_cfg = cnp_raw.get("prediction", {})
    return CNPPredictionSettings(
        device=resolve_device(run_cfg),
        mc_samples=int(prediction_cfg.get("mc_samples", 30)),
        chunk_size=int(prediction_cfg.get("chunk_size", 20000)),
        seed=int(run_cfg.get("seed", 42)),
    )
