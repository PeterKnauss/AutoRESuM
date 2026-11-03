"""Input/output helpers for XLZD event files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .config import EVENT_ID_COLUMN, EXPECTED_COLUMNS, FileLoadConfig

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    def tqdm(iterable, **_: object):  # type: ignore[misc]
        return iterable


def _try_read_table(path: Path, nrows: Optional[int]) -> pd.DataFrame:
    """Read a tabular event file with a couple of delimiter/header strategies."""

    read_attempts = (
        {"sep": ",", "nrows": nrows, "low_memory": False},
        {"sep": None, "engine": "python", "nrows": nrows},
        {"sep": r"\s+", "engine": "python", "nrows": nrows},
        {"header": None, "sep": ",", "nrows": nrows, "low_memory": False},
        {"header": None, "sep": None, "engine": "python", "nrows": nrows},
        {"header": None, "sep": r"\s+", "engine": "python", "nrows": nrows},
    )

    errors: list[str] = []
    for kwargs in read_attempts:
        try:
            return pd.read_csv(path, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive path
            errors.append(f"{kwargs}: {exc}")

    joined_errors = "\n".join(errors)
    raise ValueError(f"Unable to parse tabular file {path}.\nTried:\n{joined_errors}")


def _normalize_columns(df: pd.DataFrame, path: Path, extra_columns: Sequence[str] = ()) -> pd.DataFrame:
    """Normalize column names while preserving the leading global event id column.

    ``extra_columns`` are additional numeric columns the caller requires (e.g. simulation E0/direction);
    they are kept and validated exactly like EXPECTED_COLUMNS.
    """

    normalized = df.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]

    rename_map = {
        "": EVENT_ID_COLUMN,
        "Unnamed: 0": EVENT_ID_COLUMN,
        "unnamed: 0": EVENT_ID_COLUMN,
        "eventid": EVENT_ID_COLUMN,
        "event_id": EVENT_ID_COLUMN,
        "global_event_id": EVENT_ID_COLUMN,
        "clusterID": EVENT_ID_COLUMN,
        "eTPC": "ETPC",
        "etpc": "ETPC",
        "Etpc": "ETPC",
    }
    normalized = normalized.rename(columns=rename_map)

    value_columns = [*EXPECTED_COLUMNS, *(c for c in extra_columns if c not in EXPECTED_COLUMNS)]
    expected_with_id = [EVENT_ID_COLUMN, *value_columns]
    expected_set = set(value_columns)
    current_set = set(normalized.columns)

    if set(expected_with_id).issubset(current_set):
        normalized = normalized.loc[:, expected_with_id]
    elif expected_set.issubset(current_set) and EVENT_ID_COLUMN not in current_set:
        normalized.insert(0, EVENT_ID_COLUMN, np.arange(len(normalized), dtype=np.int64))
        normalized = normalized.loc[:, expected_with_id]
    elif normalized.shape[1] == len(expected_with_id):
        normalized.columns = expected_with_id
    elif normalized.shape[1] == len(value_columns):
        normalized.columns = list(value_columns)
        normalized.insert(0, EVENT_ID_COLUMN, np.arange(len(normalized), dtype=np.int64))
        normalized = normalized.loc[:, expected_with_id]
    else:
        missing = [c for c in expected_with_id if c not in current_set]
        raise ValueError(
            f"{path} could not be mapped onto the expected event schema. "
            f"Missing columns: {missing}. Observed columns: {list(normalized.columns)}"
        )

    normalized[EVENT_ID_COLUMN] = pd.to_numeric(normalized[EVENT_ID_COLUMN], errors="coerce")
    for column in value_columns:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    required_columns = [EVENT_ID_COLUMN, *value_columns]
    invalid_mask = normalized[required_columns].isna().any(axis=1)
    invalid_count = int(invalid_mask.sum())
    if invalid_count:
        normalized = normalized.loc[~invalid_mask].copy()
        if normalized.empty:
            raise ValueError(
                f"{path} contains only non-numeric or malformed rows after parsing."
            )
        print(
            f"[warn] Dropped {invalid_count} malformed row(s) from {path.name} "
            f"after numeric conversion."
        )

    normalized[EVENT_ID_COLUMN] = normalized[EVENT_ID_COLUMN].astype(np.int64)

    return normalized


def infer_component_name(path: Path) -> str:
    """Infer detector component name from the file stem."""

    stem = path.stem
    marker = "_2447keVgamma"
    if marker in stem:
        return stem.split(marker, maxsplit=1)[0]
    return stem


def load_event_file(path: Path, *, max_rows: Optional[int] = None, extra_columns: Sequence[str] = ()) -> pd.DataFrame:
    """Load a single event file and append metadata columns.

    ``extra_columns`` are required in addition to EXPECTED_COLUMNS and are kept in the result.
    """

    raw = _try_read_table(path, nrows=max_rows)
    df = _normalize_columns(raw, path, extra_columns)
    df["r"] = np.sqrt(df["x"].to_numpy() ** 2 + df["y"].to_numpy() ** 2)
    df["s_r"] = np.sqrt(df["sx"].to_numpy() ** 2 + df["sy"].to_numpy() ** 2)
    df["source_component"] = infer_component_name(path)
    df["source_file"] = path.name
    return df

def save_dataframe(df: pd.DataFrame, path: Path, output_format: str) -> Path:
    """Persist a dataframe as CSV or Parquet and return the written path."""

    output_format = output_format.lower()
    if output_format not in {"csv", "parquet"}:
        raise ValueError("output_format must be 'csv' or 'parquet'.")

    path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "csv":
        final_path = path.with_suffix(".csv")
        df.to_csv(final_path, index=False)
        return final_path

    final_path = path.with_suffix(".parquet")
    try:
        df.to_parquet(final_path, index=False)
    except Exception as exc:  # pragma: no cover - depends on optional parquet engine
        raise RuntimeError(
            "Failed to write parquet output. Install a parquet engine such as pyarrow "
            "or switch --output-format to csv."
        ) from exc
    return final_path
