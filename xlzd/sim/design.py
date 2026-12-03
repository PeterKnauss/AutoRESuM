"""Detector geometries to simulate: Latin hypercube samples in (LXe mass, aspect ratio).

Mass is sampled linearly, aspect ratio (half-height / radius) log-uniformly, then converted to radius and
half-height in whole millimetres. Each [[sets]] entry in configs/sim.toml is sampled with its own seed
(design.seed + its position in the list), so adding a set at the end leaves earlier sets unchanged.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc

DESIGN_COLUMNS = ["set", "radius", "half_height", "n_events", "fidelity", "holdout", "mass_t", "aspect"]


def sample_design(sim_cfg: dict) -> pd.DataFrame:
    """One row per geometry: radius and half_height (mm), events to simulate, fidelity, holdout flag."""
    design = sim_cfg["design"]
    mass_min, mass_max = float(design["mass_min_t"]), float(design["mass_max_t"])
    aspect_min, aspect_max = float(design["aspect_min"]), float(design["aspect_max"])
    density = float(design["lxe_density_t_per_m3"])
    seed = int(design.get("seed", 44))

    frames = []
    for i, spec in enumerate(sim_cfg["sets"]):
        n = int(spec["n_geometries"])
        if n <= 0:
            continue
        sample = qmc.LatinHypercube(d=2, seed=seed + i).random(n=n)
        mass = mass_min + sample[:, 0] * (mass_max - mass_min)
        aspect = np.exp(np.log(aspect_min) + sample[:, 1] * (np.log(aspect_max) - np.log(aspect_min)))
        radius = (mass / density * 1e9 / (2 * np.pi * aspect)) ** (1 / 3)  # V = 2 pi R^2 H, H = aspect R
        frames.append(pd.DataFrame({
            "set": str(spec["name"]),
            "radius": np.rint(radius).astype(int),
            "half_height": np.rint(aspect * radius).astype(int),
            "n_events": int(spec["n_events"]),
            "fidelity": int(spec["fidelity"]),
            "holdout": bool(spec.get("holdout", False)),
            "mass_t": mass,
            "aspect": aspect,
        }))

    if not frames:
        raise ValueError("configs/sim.toml defines no geometries ([[sets]] with n_geometries > 0)")
    out = pd.concat(frames, ignore_index=True)[DESIGN_COLUMNS]
    duplicated = out.duplicated(["radius", "half_height"], keep=False)
    if duplicated.any():
        raise RuntimeError(f"Two geometries round to the same radius and half-height:\n{out[duplicated]}")
    if not set(out["fidelity"]).issubset({0, 1}):
        raise ValueError("fidelity must be 0 (LF) or 1 (HF)")
    return out


def plot_design(design: pd.DataFrame, sim_cfg: dict | None = None, *, mass_curves=(60, 80), ax=None):
    """Radius vs half-height of every geometry, coloured by set, with constant-mass curves."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    styles = {"LF": ("tab:blue", "."), "HF": ("tab:red", "o"), "holdout": ("black", "^")}
    for name, group in design.groupby("set", sort=False):
        kind = "holdout" if group["holdout"].iloc[0] else ("HF" if group["fidelity"].iloc[0] == 1 else "LF")
        color, marker = styles[kind]
        ax.scatter(group["radius"], group["half_height"], color=color, marker=marker, s=28, label=f"{name} ({len(group)})")

    if sim_cfg is not None and mass_curves:
        density = float(sim_cfg["design"]["lxe_density_t_per_m3"])
        r = np.linspace(design["radius"].min() * 0.9, design["radius"].max() * 1.1, 200)
        y_top = design["half_height"].max() * 1.1
        for m in mass_curves:
            volume_mm3 = m / density * 1e9
            ax.plot(r, volume_mm3 / (2 * np.pi * r**2), "k--", lw=0.8)
            r_label = np.sqrt(volume_mm3 / (2 * np.pi * y_top * 0.97))  # where the curve crosses near the top edge
            ax.annotate(f"{m} t", (r_label, y_top * 0.97), fontsize=8, ha="right", va="top")
        ax.set_xlim(r[0], r[-1])
        ax.set_ylim(design["half_height"].min() * 0.9, y_top)

    ax.set_xlabel("Radius (mm)")
    ax.set_ylabel("Half-height (mm)")
    ax.legend(fontsize=8)
    return ax.figure, ax
