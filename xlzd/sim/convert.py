"""Turn a clustered simulation CSV into the file the model reads, and record it in the manifest.

The simulation is centred on the origin. The model expects bottom-origin coordinates (z from 0 to 2H,
detector centre at z_center = H), so z and sz are shifted up by the half-height. Clusters outside the
detector (r > R, z < 0, z > 2H) or below the energy threshold are dropped. The file is rewritten in place:
only the converted version is kept.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from xlzd.shared.paths import MANIFEST_NAME

MANIFEST_COLUMNS = ["filename", "R", "Z", "z_center", "fidelity"]


def file_name(radius: int, half_height: int, fidelity: int) -> str:
    return f"R{int(radius)}_H{int(half_height)}_F{int(fidelity)}.csv"


def convert_cluster_csv(path: Path, radius: float, half_height: float, *, etpc_min: float = 0.01) -> dict:
    """Shift to bottom-origin and apply the detector and energy cuts, overwriting ``path``. Returns row counts."""
    path = Path(path)
    data = pd.read_csv(path)
    rows_before = len(data)
    if rows_before == 0:
        raise ValueError(f"{path.name} has no clusters")

    # Guard against converting twice: centred data must sit inside [-H, H] (small tolerance for cluster centroids).
    tolerance = 0.05 * half_height
    if data["z"].min() >= -tolerance and data["z"].max() > half_height + tolerance:
        raise ValueError(f"{path.name} already looks bottom-origin (z in [{data['z'].min():.1f}, {data['z'].max():.1f}]); not shifting again")

    data["z"] += half_height
    data["sz"] += half_height

    r = np.hypot(data["x"].to_numpy(), data["y"].to_numpy())
    keep = (r <= radius) & (data["z"] >= 0) & (data["z"] <= 2 * half_height) & (data["ETPC"] >= etpc_min)
    data = data.loc[keep]
    if data.empty:
        raise ValueError(f"{path.name}: no clusters survive the cuts")

    # Write next to the original, then swap, so an interrupted write never leaves a half-converted file
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".csv")
    os.close(fd)
    data.to_csv(tmp, index=False)
    os.replace(tmp, path)

    return {
        "rows_before": int(rows_before),
        "rows_after": int(len(data)),
        "dropped_fraction": float(1 - len(data) / rows_before),
    }


def read_manifest(data_dir: Path) -> pd.DataFrame:
    path = Path(data_dir) / MANIFEST_NAME
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(path)


def add_to_manifest(data_dir: Path, filename: str, radius: float, half_height: float, fidelity: int) -> Path:
    """Add (or replace) one file's row: geometry, z_center = half-height (bottom-origin data), fidelity."""
    data_dir = Path(data_dir)
    manifest = read_manifest(data_dir)
    manifest = manifest[manifest["filename"] != filename]
    row = pd.DataFrame([[filename, radius, half_height, half_height, int(fidelity)]], columns=MANIFEST_COLUMNS)
    manifest = pd.concat([manifest, row], ignore_index=True) if len(manifest) else row
    manifest = manifest.sort_values(["fidelity", "R", "Z"], kind="mergesort").reset_index(drop=True)
    path = data_dir / MANIFEST_NAME
    manifest.to_csv(path, index=False)
    return path
