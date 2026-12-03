"""Simulate every geometry in the design and leave model-ready CSVs + manifests in the run folder.

Per geometry: write a macro -> run Geant4 in a scratch folder -> cluster deposits (5 mm) -> shift to
bottom-origin and apply cuts -> move the CSV into sim/train or sim/holdout -> add its manifest row.
The ROOT file and scratch folder are deleted afterwards. A geometry already in its manifest is skipped, so
an interrupted sweep resumes where it stopped.

    outputs/<run>/sim/
    ├── design.csv          every geometry and its settings
    ├── sweep_log.csv       one row per finished geometry (events, clusters kept, timing, seeds)
    ├── train/              R<r>_H<h>_F<f>.csv + file_manifest.csv  (LF and HF training geometries)
    └── holdout/            same, for the held-out HF geometries
"""

from __future__ import annotations

import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from xlzd.shared.paths import Run
from xlzd.sim import g4
from xlzd.sim.clustering import cluster_lxe_csv
from xlzd.sim.convert import add_to_manifest, convert_cluster_csv, file_name, read_manifest
from xlzd.sim.design import sample_design


@dataclass(frozen=True)
class SweepJob:
    index: int
    radius: int
    half_height: int
    n_events: int
    fidelity: int
    holdout: bool
    seed1: int
    seed2: int
    out_dir: str
    work_dir: str
    macro_text: str
    cluster_distance_mm: float
    etpc_min: float
    setup: str | None

    @property
    def filename(self) -> str:
        return file_name(self.radius, self.half_height, self.fidelity)


def geometry_seeds(base_seed: int, index: int) -> tuple[int, int]:
    """Two positive 31-bit seeds per geometry, so no two geometries share a random stream."""
    state = np.random.SeedSequence(int(base_seed), spawn_key=(int(index),)).generate_state(2)
    return tuple(int(x) & 0x7FFFFFFF or 1 for x in state)


def build_macro(geant4_cfg: dict, *, radius: int, half_height: int, n_events: int, seeds: tuple[int, int]) -> str:
    """Batch macro for one geometry. The detector and the source surface always get the same size."""
    mode = str(geant4_cfg.get("source_mode", "lines"))
    lines = [
        "/run/initialize",
        f"/detector/radius {radius} mm",
        f"/detector/halfHeight {half_height} mm",
        f"/detector/energyCut {float(geant4_cfg.get('energy_cut_keV', 0.05))} keV",
        f"/generator/radius {radius} mm",
        f"/generator/halfHeight {half_height} mm",
        f"/generator/mode {mode}",
    ]
    if mode == "lines":
        lines.append(f"/generator/spectrumFile {g4.line_table_path(geant4_cfg.get('line_table', 'Bi214_lines.txt'))}")
    elif mode == "ion":
        lines.append(f"/generator/isotope {geant4_cfg.get('isotope', 'Bi214')}")
    lines += [str(c) for c in geant4_cfg.get("extra_macro", [])]
    lines += [
        "/run/reinitializeGeometry",
        f"/random/setSeeds {seeds[0]} {seeds[1]}",
        f"/run/beamOn {int(n_events)}",
    ]
    return "\n".join(lines) + "\n"


def _run_job(job: SweepJob) -> dict:
    """Simulate, cluster and convert one geometry. Runs in a worker process."""
    start = time.perf_counter()
    work = Path(job.work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    macro = work / "run.mac"
    macro.write_text(job.macro_text)

    root_file = g4.run_macro(macro, cwd=work, setup=Path(job.setup) if job.setup else None, log_path=work / "geant4.log")
    sim_seconds = time.perf_counter() - start

    staged = work / job.filename
    clusters = cluster_lxe_csv(root_file, staged, distance=job.cluster_distance_mm, write_meta=False)
    root_file.unlink()
    cuts = convert_cluster_csv(staged, job.radius, job.half_height, etpc_min=job.etpc_min)

    out_dir = Path(job.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staged), out_dir / job.filename)
    shutil.rmtree(work)

    return {
        "filename": job.filename,
        "set": "holdout" if job.holdout else "train",
        "radius": job.radius,
        "half_height": job.half_height,
        "fidelity": job.fidelity,
        "n_events": job.n_events,
        "n_events_emitted": clusters["nEventsEmitted"],
        "n_events_with_deposit": clusters["nEvents"],
        "clusters": cuts["rows_before"],
        "clusters_kept": cuts["rows_after"],
        "dropped_fraction": cuts["dropped_fraction"],
        "sim_seconds": round(sim_seconds, 1),
        "total_seconds": round(time.perf_counter() - start, 1),
        "seed1": job.seed1,
        "seed2": job.seed2,
    }


def plan_jobs(run: Run, design: pd.DataFrame, sim_cfg: dict, *, overwrite: bool = False) -> list[SweepJob]:
    geant4_cfg = sim_cfg.get("geant4", {})
    convert_cfg = sim_cfg.get("convert", {})
    done = {
        str(run.train_data): set(read_manifest(run.train_data)["filename"]),
        str(run.holdout_data): set(read_manifest(run.holdout_data)["filename"]),
    }
    setup = run.geant4_setup
    jobs = []
    for index, row in design.reset_index(drop=True).iterrows():
        out_dir = run.holdout_data if bool(row["holdout"]) else run.train_data
        name = file_name(row["radius"], row["half_height"], row["fidelity"])
        if not overwrite and name in done[str(out_dir)] and (out_dir / name).exists():
            continue
        seeds = geometry_seeds(int(geant4_cfg.get("random_seed", 2026)), int(index))
        jobs.append(SweepJob(
            index=int(index),
            radius=int(row["radius"]),
            half_height=int(row["half_height"]),
            n_events=int(row["n_events"]),
            fidelity=int(row["fidelity"]),
            holdout=bool(row["holdout"]),
            seed1=seeds[0],
            seed2=seeds[1],
            out_dir=str(out_dir),
            work_dir=str(run.sim_dir / "_work" / Path(name).stem),
            macro_text=build_macro(geant4_cfg, radius=int(row["radius"]), half_height=int(row["half_height"]),
                                   n_events=int(row["n_events"]), seeds=seeds),
            cluster_distance_mm=float(convert_cfg.get("cluster_distance_mm", 5.0)),
            etpc_min=float(convert_cfg.get("etpc_min", 0.01)),
            setup=str(setup) if setup else None,
        ))
    return jobs


def _record(run: Run, job: SweepJob, result: dict) -> None:
    """Manifest row + log row, written by the main process only (one writer, no races)."""
    add_to_manifest(Path(job.out_dir), job.filename, job.radius, job.half_height, job.fidelity)
    log_path = run.sim_dir / "sweep_log.csv"
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    if len(log):
        log = log[log["filename"] != job.filename]
    pd.concat([log, pd.DataFrame([result])], ignore_index=True).to_csv(log_path, index=False)


def run_sweep(run: Run, design: pd.DataFrame | None = None, *, n_workers: int = 1, overwrite: bool = False) -> pd.DataFrame:
    """Simulate the design (default: sampled from configs/sim.toml). Returns the sweep log.

    n_workers > 1 runs that many geometries at once (each Geant4 run is single-threaded).
    overwrite=True re-simulates geometries that are already in a manifest.
    """
    sim_cfg = run.config("sim.toml")
    design = sample_design(sim_cfg) if design is None else design
    g4.require_executable()

    run.sim_dir.mkdir(parents=True, exist_ok=True)
    design.to_csv(run.sim_dir / "design.csv", index=False)
    jobs = plan_jobs(run, design, sim_cfg, overwrite=overwrite)
    print(f"{len(design)} geometries in the design, {len(design) - len(jobs)} already done, {len(jobs)} to simulate")

    failures: list[tuple[SweepJob, Exception]] = []
    if n_workers <= 1:
        for k, job in enumerate(jobs, 1):
            print(f"[{k}/{len(jobs)}] R={job.radius} H={job.half_height} events={job.n_events:,} "
                  f"fidelity={job.fidelity}{' holdout' if job.holdout else ''}", flush=True)
            try:
                result = _run_job(job)
            except Exception as error:  # keep going; report at the end
                failures.append((job, error))
                print(f"    FAILED: {error}", flush=True)
                continue
            _record(run, job, result)
            print(f"    kept {result['clusters_kept']:,} clusters in {result['total_seconds']:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_run_job, job): job for job in jobs}
            for k, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    failures.append((job, error))
                    print(f"[{k}/{len(jobs)}] {job.filename} FAILED: {error}", flush=True)
                    continue
                _record(run, job, result)
                print(f"[{k}/{len(jobs)}] {job.filename}: kept {result['clusters_kept']:,} clusters "
                      f"in {result['total_seconds']:.0f}s", flush=True)

    if failures:
        names = ", ".join(job.filename for job, _ in failures)
        raise RuntimeError(f"{len(failures)} geometries failed: {names}. Their scratch folders are in {run.sim_dir / '_work'}; "
                           "re-run run_sweep to retry just those.")
    work = run.sim_dir / "_work"
    if work.exists() and not any(work.iterdir()):
        work.rmdir()
    log_path = run.sim_dir / "sweep_log.csv"
    return pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()

