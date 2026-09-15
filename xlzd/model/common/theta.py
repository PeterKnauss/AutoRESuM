"""Centered theta definitions and membership utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import ThetaSamplingConfig

Z_FROM_CENTER_COLUMN = "z_from_center"
INITIAL_Z_FROM_CENTER_COLUMN = "s_z_from_center"


def add_centered_z_coordinate(df: pd.DataFrame, z_center: float) -> pd.DataFrame:
    """Add centered axial distances for final and initial z coordinates."""

    out = df.copy()
    out[Z_FROM_CENTER_COLUMN] = np.abs(out["z"].to_numpy(dtype=float) - float(z_center))
    if "sz" in out.columns:
        out[INITIAL_Z_FROM_CENTER_COLUMN] = np.abs(out["sz"].to_numpy(dtype=float) - float(z_center))
    return out


