"""Figures of the simulated data: source positions and cluster topology (single-/multi-site events).

Input files are the converted CSVs in outputs/<run>/sim/{train,holdout}/ (bottom-origin, z in [0, 2H]).
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter, MaxNLocator
from tqdm.auto import tqdm

FILE_PATTERN = re.compile(r"R(\d+)_H(\d+)_F(\d+)")


def list_sim_files(folder: str | Path) -> pd.DataFrame:
    """Converted CSVs in a folder with their radius, half-height and fidelity (from the file name)."""
    rows = []
    for path in sorted(Path(folder).glob("R*_H*_F*.csv")):
        m = FILE_PATTERN.search(path.name)
        if m:
            rows.append({"path": path, "radius": int(m.group(1)), "half_height": int(m.group(2)), "fidelity": int(m.group(3))})
    return pd.DataFrame(rows, columns=["path", "radius", "half_height", "fidelity"])


def source_distribution(files: pd.DataFrame, *, r_bins: int = 46, z_bins: int = 46):
    """2D histogram of source positions over all files: (s_r / R)^2 vs (sz - H) / H (centre at 0)."""
    r_edges = np.linspace(0, 1.15, r_bins + 1)
    z_edges = np.linspace(-1.15, 1.15, z_bins + 1)
    counts = np.zeros((r_bins, z_bins), dtype=np.int64)
    for row in tqdm(files.itertuples(index=False), total=len(files), desc="Reading CSV files"):
        df = pd.read_csv(row.path, usecols=["sx", "sy", "sz"])
        r = ((df["sx"] ** 2 + df["sy"] ** 2) / row.radius**2).to_numpy()
        z = ((df["sz"] - row.half_height) / row.half_height).to_numpy()
        counts += np.histogram2d(r, z, bins=[r_edges, z_edges])[0].astype(np.int64)
    return counts, r_edges, z_edges


def plot_source_distribution(counts, r_edges, z_edges):
    """Heat map with marginal histograms, as in the paper draft."""
    r_counts, z_counts = counts.sum(axis=1), counts.sum(axis=0)
    thousands = FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x != 0 else "0")

    fig = plt.figure(figsize=(10, 9))
    gs = GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=0.02, wspace=0.02)
    ax_r = fig.add_subplot(gs[0, 0])
    ax_2d = fig.add_subplot(gs[1, 0], sharex=ax_r)
    ax_z = fig.add_subplot(gs[1, 1], sharey=ax_2d)

    mesh = ax_2d.pcolormesh(r_edges, z_edges, counts.T, shading="auto")
    ax_2d.set_xlabel("Normalized Squared Radius")
    ax_2d.set_ylabel("Normalized Height")

    ax_r.stairs(r_counts, r_edges, fill=True)
    ax_r.set_ylabel("Count")
    ax_r.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_r.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax_r.yaxis.set_major_formatter(thousands)

    ax_z.stairs(z_counts, z_edges, orientation="horizontal", fill=True)
    ax_z.set_xlabel("Count")
    ax_z.tick_params(axis="y", left=False, labelleft=False)
    ax_z.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax_z.xaxis.set_major_formatter(thousands)

    fig.colorbar(mesh, ax=[ax_r, ax_2d, ax_z], pad=0.02).set_label("Count")
    return fig


def plot_tpc_clusters(clusters, energy_threshold=0.01, event_id=None, bins=80):
    """Plot cluster energies, multiplicity, and event energies.

    Assumes energy in MeV and positions in mm.
    Returns fig, axes, visible_clusters, event_summary.
    """
    required = ["eventID", "clusterID", "x", "y", "z", "ETPC"]
    missing = set(required) - set(clusters.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if clusters.empty:
        raise ValueError("No clusters supplied")
    if not np.isfinite(energy_threshold) or energy_threshold < 0:
        raise ValueError("energy_threshold must be finite and nonnegative")
    if not np.isfinite(clusters[["x", "y", "z", "ETPC"]].to_numpy()).all():
        raise ValueError("Positions and energies must be finite")
    if (clusters["ETPC"] <= 0).any():
        raise ValueError("Cluster energies must be positive")

    visible = clusters.loc[clusters["ETPC"] >= energy_threshold].copy()
    if visible.empty:
        raise ValueError("No clusters survive the energy threshold")

    events = clusters.groupby("eventID").agg(
        total_energy=("ETPC", "sum"),
        original_clusters=("clusterID", "size"),
    )
    detected = visible.groupby("eventID").agg(
        visible_energy=("ETPC", "sum"),
        n_clusters=("clusterID", "size"),
        largest_cluster_energy=("ETPC", "max"),
    )
    events = events.join(detected).fillna(0)
    events["n_clusters"] = events["n_clusters"].astype(int)
    events["topology"] = np.select(
        [events["n_clusters"] == 1, events["n_clusters"] >= 2],
        ["SS-like", "MS-like"],
        default="Below threshold",
    )
    events["largest_fraction"] = (
        events["largest_cluster_energy"] / events["visible_energy"].replace(0, np.nan)
    )

    ss = events["topology"] == "SS-like"
    ms = events["topology"] == "MS-like"
    n_detected = int((ss | ms).sum())

    if event_id is None:
        candidates = events.loc[ms] if ms.any() else events.loc[ss]
        event_id = (candidates["n_clusters"] - candidates["n_clusters"].median()).abs().idxmin()

    selected = visible.loc[visible["eventID"] == event_id]
    if selected.empty:
        raise ValueError(f"Event {event_id} has no clusters above threshold")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

    ax = axes[0]
    energy_edges = np.linspace(0, clusters["ETPC"].max() * 1.01, bins + 1)
    ax.hist(clusters["ETPC"], bins=energy_edges, histtype="step", color="0.6", label="All clusters")
    ax.hist(visible["ETPC"], bins=energy_edges, histtype="step", color="black", label="Above threshold")
    ax.axvline(energy_threshold, color="tab:red", linestyle="--", label="Threshold")
    ax.set(
        xlabel="Cluster energy [MeV]",
        ylabel="Clusters",
        title="Cluster energy spectrum",
        yscale="log",
    )
    ax.legend(fontsize=9)

    ax = axes[1]
    counts = events["n_clusters"].value_counts().sort_index()
    colors = ["0.7" if n == 0 else "tab:blue" if n == 1 else "tab:orange" for n in counts.index]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set(
        xlabel="Clusters above threshold per event",
        ylabel="Events",
        title="Observed cluster multiplicity",
    )
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    ax = axes[2]
    event_edges = np.linspace(0, events["visible_energy"].max() * 1.01, bins + 1)

    for mask, label, color in [(ss, "SS-like", "tab:blue"), (ms, "MS-like", "tab:orange")]:
        if not mask.any():
            continue
        ax.hist(
            events.loc[mask, "visible_energy"], bins=event_edges,
            histtype="step", color=color, label=f"{label}: {mask.sum()}",
        )

    ax.set(
        xlabel="Summed energy above threshold [MeV]",
        ylabel="Events",
        title="Event energy by topology",
        yscale="log",
    )
    ax.legend(fontsize=9)

    fig.suptitle(
        f"Cluster topology above {energy_threshold * 1000:g} keV"
        f" | SS-like: {ss.sum() / n_detected:.1%}"
        f" | MS-like: {ms.sum() / n_detected:.1%}"
        f" | Below threshold: {(events['n_clusters'] == 0).sum()}"
        f"{len(selected)} clusters, ",
        fontsize=13,
    )

    return fig, axes, visible, events.reset_index()


# --- Paper figure: cluster energy, multiplicity and SS/MS event spectra --------------------------------

Q_BB = 2.458  # MeV, 136Xe

PAPER_RC = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


# --- histogramming ---------------------------------------------------

def topology_hists(cluster_E, n_above, event_E, threshold=0.05, e_max=None, bin_width=0.02, n_max=10):
    """Bin raw arrays (energies in MeV) into the small set of histograms the figure needs.

    cluster_E : energy of every cluster, including those below threshold
    n_above   : clusters above threshold, per event
    event_E   : summed cluster energy above threshold, per event
    """
    cluster_E = np.asarray(cluster_E)
    n_above = np.asarray(n_above)
    event_E = np.asarray(event_E)
    if e_max is None:
        e_max = max(3.2, np.ceil(10 * cluster_E.max()) / 10)
    edges = np.arange(0.0, e_max + bin_width / 2, bin_width)
    above = cluster_E >= threshold
    ss = n_above == 1
    ms = n_above >= 2
    return {
        "edges": edges,
        "threshold": threshold,
        "cluster_counts": np.histogram(cluster_E[above], edges)[0],
        "n_below": int((~above).sum()),
        "multiplicity": np.bincount(np.clip(n_above, 0, n_max), minlength=n_max + 1),
        "n_max": n_max,
        "ss_counts": np.histogram(event_E[ss], edges)[0],
        "ms_counts": np.histogram(event_E[ms], edges)[0],
    }


def hists_from_csv(filename, threshold=0.05, **kw):
    """Read a cluster CSV (eventID, ETPC in MeV) and return the figure histograms."""
    clusters = pd.read_csv(filename, usecols=["eventID", "ETPC"])
    above = clusters["ETPC"] >= threshold
    grouped = clusters.loc[above].groupby("eventID")["ETPC"]
    events = pd.DataFrame(index=pd.Index(clusters["eventID"].unique(), name="eventID"))
    events["n_above"] = grouped.size().reindex(events.index, fill_value=0).astype(int)
    events["event_E"] = grouped.sum().reindex(events.index, fill_value=0.0)
    return topology_hists(clusters["ETPC"].to_numpy(), events["n_above"].to_numpy(),
                          events["event_E"].to_numpy(), threshold=threshold, **kw)


def topology_summary(hists):
    """Numbers quoted in the caption."""
    mult = np.asarray(hists["multiplicity"])
    n_ss = int(mult[1])
    n_ms = int(mult[2:].sum())
    return {
        "threshold_keV": 1000 * float(hists["threshold"]),
        "clusters_below_threshold": int(hists["n_below"]),
        "events_with_no_cluster_above": int(mult[0]),
        "n_ss": n_ss,
        "n_ms": n_ms,
        "ss_fraction": n_ss / (n_ss + n_ms),
        "ms_fraction": n_ms / (n_ss + n_ms),
    }


def save_hists(path, hists):
    np.savez_compressed(path, **hists)


def load_hists(path):
    with np.load(path) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}


# --- plotting --------------------------------------------------------

def _step(ax, edges, counts, **kw):
    ax.stairs(counts, edges, **kw)


def _label(ax, text):
    ax.text(0.04, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=9)


def _qbb(ax, y=0.97):
    ax.axvline(Q_BB, color="0.35", lw=0.6, ls=":", zorder=0)
    ax.text(Q_BB - 0.03, y, r"$Q_{\beta\beta}$", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=7, color="0.25")


def plot_cluster_topology(hists, path=None, width=9.0, height=3, show_qbb=True):
    """Three-panel figure: (a) cluster spectrum, (b) multiplicity, (c) SS/MS event spectra."""
    edges = hists["edges"]
    thr = float(hists["threshold"])
    mult = np.asarray(hists["multiplicity"])
    n_max = int(hists["n_max"])
    ss_col = "#0072B2"
    ms_col = "#E69F00"

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(width, height), gridspec_kw={"width_ratios": [1.15, 0.85, 1.15]})
        ax_a, ax_b, ax_c = axes

        # (a) cluster energy spectrum
        _step(ax_a, edges, hists["cluster_counts"], color="black", lw=0.7)
        ax_a.axvspan(0, thr, color="0.88", lw=0, zorder=0)
        ax_a.set_yscale("log")
        ax_a.set_xlim(0, edges[-1])
        ax_a.set_xlabel("Cluster energy [MeV]")
        ax_a.set_ylabel("Clusters / %d keV" % round(1000 * (edges[1] - edges[0])))
        if show_qbb:
            _qbb(ax_a)
        _label(ax_a, "(a)")

        # (b) multiplicity
        n = np.arange(n_max + 1)
        colors = ["white"] + [ss_col] + [ms_col] * (n_max - 1)
        ax_b.bar(n, mult, width=0.75, color=colors, edgecolor="black", lw=0.5)
        ax_b.set_yscale("log")
        ax_b.set_ylim(0.5, mult.max() * 40)
        ax_b.set_xlim(-0.6, n_max + 0.6)
        ax_b.set_xticks(n)
        ax_b.set_xticklabels([str(i) for i in n[:-1]] + [r"$\geq$%d" % n_max])
        ax_b.tick_params(axis="x", which="both", top=False, labelsize=6.5)
        ax_b.minorticks_off()
        ax_b.set_xlabel("Clusters above threshold")
        ax_b.set_ylabel("Events")
        n_ss = mult[1]
        n_ms = mult[2:].sum()
        tot = n_ss + n_ms
        ax_b.text(0.96, 0.95, "SS %.1f%%\nMS %.1f%%" % (100 * n_ss / tot, 100 * n_ms / tot),
                  transform=ax_b.transAxes, ha="right", va="top", fontsize=7, linespacing=1.3)
        _label(ax_b, "(b)")

        # (c) event energy by topology
        _step(ax_c, edges, hists["ms_counts"], color=ms_col, lw=0.9, label="MS")
        _step(ax_c, edges, hists["ss_counts"], color=ss_col, lw=0.7, label="SS")
        ax_c.set_yscale("log")
        ax_c.set_xlim(0, edges[-1])
        ax_c.set_xlabel("Summed energy above threshold [MeV]")
        ax_c.set_ylabel("Events / %d keV" % round(1000 * (edges[1] - edges[0])))
        if show_qbb:
            _qbb(ax_c)
        ax_c.legend(loc="center right", handlelength=1.4, borderaxespad=0.3)
        _label(ax_c, "(c)")

        for ax in (ax_a, ax_c):
            lo, hi = ax.get_ylim()
            ax.set_ylim(0.5, hi * 12)

        fig.tight_layout(w_pad=1.2)
        if path is not None:
            fig.savefig(path)
    return fig


def plot_cluster_topology_csv(filename, path=None, threshold=0.05, npz=None, **kw):
    """CSV of clusters -> paper figure. Optionally saves the binned histograms to `npz`.

    Returns fig, summary (the numbers quoted in the caption).
    """
    hists = hists_from_csv(filename, threshold=threshold)
    if npz is not None:
        save_hists(npz, hists)
    fig = plot_cluster_topology(hists, path=path, **kw)
    return fig, topology_summary(hists)
