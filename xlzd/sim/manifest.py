"""Simulation file names and the file_manifest.csv the model reads."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from xlzd.shared.paths import MANIFEST_NAME

MANIFEST_COLUMNS = ["filename", "R", "Z", "z_center", "fidelity"]
Z_CENTER = 0.0  # the simulated detector is centred on the origin


def file_name(radius: int, half_height: int, fidelity: int) -> str:
    """Name of one geometry's CSV, e.g. R1500_H1400_F1.csv."""
    return f"R{int(radius)}_H{int(half_height)}_F{int(fidelity)}.csv"


def read_manifest(data_dir: Path) -> pd.DataFrame:
    """The folder's manifest, or an empty one if it does not exist yet."""
    path = Path(data_dir) / MANIFEST_NAME
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(path)


def add_to_manifest(data_dir: Path, filename: str, radius: float, half_height: float, fidelity: int) -> Path:
    """Add or replace one file's row (geometry, z_center = 0, fidelity)."""
    data_dir = Path(data_dir)
    manifest = read_manifest(data_dir)
    manifest = manifest[manifest["filename"] != filename]
    row = pd.DataFrame([[filename, radius, half_height, Z_CENTER, int(fidelity)]], columns=MANIFEST_COLUMNS)
    manifest = pd.concat([manifest, row], ignore_index=True) if len(manifest) else row
    manifest = manifest.sort_values(["fidelity", "R", "Z"], kind="mergesort").reset_index(drop=True)
    path = data_dir / MANIFEST_NAME
    manifest.to_csv(path, index=False)
    return path
