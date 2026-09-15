"""Dataset-building utilities for pool/block-based centered-theta sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    def tqdm(iterable, **_: object):  # type: ignore[misc]
        return iterable

from .config import SamplingConfig, SplitConfig, ThetaSamplingConfig
from .io_utils import save_dataframe
from .theta import ThetaRegion, infer_theta_bounds, sample_theta_region, theta_mask


@dataclass
class BlockSet:
    """Near-equal-size blocks created from one raw pool."""

    blocks: list[pd.DataFrame]
    block_size: int
    min_block_size: int
    max_block_size: int
    used_rows: int
    leftover_rows: int

def split_pool_into_blocks(pool_df: pd.DataFrame, *, block_size: int) -> BlockSet:
    """Split one pool into near-equal-size blocks while using as many rows as possible.

    The requested ``block_size`` is treated as the nominal target size. The function creates
    ``floor(len(pool_df) / block_size)`` blocks and distributes the remainder rows across those
    blocks so that block sizes differ by at most one row.
    """

    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if pool_df.empty:
        return BlockSet(
            blocks=[],
            block_size=block_size,
            min_block_size=0,
            max_block_size=0,
            used_rows=0,
            leftover_rows=0,
        )

    num_blocks = len(pool_df) // block_size
    if num_blocks == 0:
        return BlockSet(
            blocks=[],
            block_size=block_size,
            min_block_size=0,
            max_block_size=0,
            used_rows=0,
            leftover_rows=len(pool_df),
        )

    base_size = len(pool_df) // num_blocks
    remainder = len(pool_df) % num_blocks

    blocks: list[pd.DataFrame] = []
    start = 0
    for block_index in range(num_blocks):
        current_size = base_size + (1 if block_index < remainder else 0)
        end = start + current_size
        blocks.append(pool_df.iloc[start:end].reset_index(drop=True))
        start = end

    sizes = [len(block) for block in blocks]
    return BlockSet(
        blocks=blocks,
        block_size=block_size,
        min_block_size=min(sizes),
        max_block_size=max(sizes),
        used_rows=sum(sizes),
        leftover_rows=len(pool_df) - sum(sizes),
    )
