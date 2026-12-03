"""Losses for ordered categorical targets (shell index, energy bin).

Kept out of cnp.py on purpose: the CNP is class-agnostic, and the "neighbouring classes are similar"
assumption belongs to the target that defines the classes. Both targets inject these through
``cnp.train_cnp(..., loss_fn=...)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


def ordinal_classification_loss(logits, target, *, sigma: float = 1.25, hard_fraction: float = 0.5, class_weights=None):
    """Blend of hard cross entropy and cross entropy against a Gaussian centred on the true class.

    ``hard_fraction`` = 1 is plain cross entropy; lower values give partial credit to nearby classes.
    ``sigma`` is the Gaussian width in classes.
    """
    import torch
    import torch.nn.functional as F

    if sigma <= 0:
        raise ValueError("sigma must be greater than zero")
    if not 0.0 <= hard_fraction <= 1.0:
        raise ValueError("hard_fraction must be between 0 and 1")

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


def inverse_frequency_class_weights(
    files: Iterable[Path],
    *,
    target_column: str,
    n_classes: int,
    beta: float = 0.5,
    max_weight: float | None = 20.0,
):
    """Per-class weights ∝ count^-beta, normalised to mean 1 over the classes present, clipped at max_weight."""
    import torch

    counts = np.zeros(int(n_classes), dtype=np.float64)
    for file_path in files:
        with h5py.File(file_path, "r") as f:
            target = np.asarray(f[target_column], dtype=np.int64).reshape(-1)
        counts += np.bincount(target, minlength=int(n_classes))

    weights = np.maximum(counts, 1.0) ** (-float(beta))
    present = counts > 0
    if np.any(present):
        weights[present] /= weights[present].mean()
    weights[~present] = 0.0
    if max_weight is not None:
        weights = np.clip(weights, 0.0, float(max_weight))

    return torch.tensor(weights, dtype=torch.float32)
