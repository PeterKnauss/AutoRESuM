# XLZD simulation + CNP/MF-GP surrogate

One pipeline from Geant4 to surrogate model. A Geant4 sweep simulates gammas in liquid-xenon
detectors of many sizes. A Conditional Neural Process (CNP) learns the event-level distribution, and a
two-fidelity Gaussian Process (MF-GP) turns that into one number per detector geometry.

```
configs/sim.toml ──► 01_sim ──► outputs/<run>/sim/{train,holdout}/  (CSVs + file_manifest.csv)
                                           │
configs/shell/   ──► 02_shell  ──► prepare → CNP → MF-GP → holdout ──► outputs/<run>/shell/
configs/energy/  ──► 03_energy ──► prepare → CNP → MF-GP → holdout ──► outputs/<run>/energy/
```

## Layout

```
configs/            every setting, one file per stage
  paths.toml          machine paths (outputs folder, geant4.sh); override per machine in paths.local.toml
  sim.toml            geometry design, events per set, source, clustering
  shell/, energy/     target.toml (labels, split, blocks, loss), cnp.toml, mfgp.toml
xlzd/               the package (pip install -e .)
  sim/                Geant4 source (geant4/), line tables, build, design, sweep, clustering, manifests
  model/              cnp.py, mfgp.py (physics-agnostic), losses.py, plotting.py
    targets/          shell.py, energy.py (physics layers) + common.py (what they share)
  shared/             paths and run layout, config, I/O, coordinates
notebooks/          00_run_all, 01_sim, 02_shell, 03_energy, line_tables, figures/
smoke_test/         self-contained end-to-end test with its own configs
outputs/            run folders (gitignored)
```

## Setup

```bash
pip install -e .                  # Python ≥ 3.10
```

Geant4 11.x (developed with 11.4.1) with its radioactive-decay data, CMake and a C++17 compiler. Either start
Jupyter from a shell that has sourced `geant4.sh`, or set `geant4_setup` in `configs/paths.local.toml`:

```toml
outputs_root = "/home/klz/Data/pknauss/XLZD_outputs"   # run folders are large; put them on the data disk
geant4_setup = "/path/to/geant4/bin/geant4.sh"
```

`XLZD_OUTPUTS=/some/folder` overrides `outputs_root` for one session.

## Running

Every notebook starts with `RUN_NAME = "..."`. Everything it makes goes to `outputs/<RUN_NAME>/`, including a
copy of every config it used (`outputs/<RUN_NAME>/configs/`). A new name starts a clean run.

1. **`01_sim`** builds Geant4 for this machine (once, into `xlzd/sim/build/`), samples the geometries, and runs the
   sweep. The sweep resumes: geometries already in a manifest are skipped.
2. **`02_shell`**, **`03_energy`**: prepare → train CNP → predict CNP → train/validate MF-GP → `predict_holdout`.
   Each section reads its inputs from disk, so after a restart you can run Setup and jump to any section.
3. **`00_run_all`** does all of the above without plots and writes `summary.csv`.

The same stages from Python:

```python
from xlzd import Run
from xlzd.sim.sweep import run_sweep
from xlzd.model.targets import shell

run = Run("band_v1")
run_sweep(run, n_workers=4)
shell.prepare(run); shell.train_cnp(run)
shell.predict_cnp(run, "training"); shell.predict_cnp(run, "validation")
shell.train_mfgp(run); shell.validate_mfgp(run)
shell.predict_holdout(run)
```

## Simulation data

For each geometry the sweep runs Geant4 and clusters deposits within 5 mm. Clusters below `min_energy_MeV`
(0.01) are not written. The CSV `R<r>_H<h>_F<fidelity>.csv` goes straight to `sim/train/` or `sim/holdout/`,
and its row (`filename, R, Z, z_center, fidelity`) is added to that folder's `file_manifest.csv`. The ROOT file
is deleted.

Coordinates stay as simulated: centred on the origin, so `z_center = 0`. The model only uses distances from
`z_center`, so no conversion is needed. Older bottom-origin data also works, provided its manifest says
`z_center = H`.

`sim/design.csv` lists every geometry, and `sim/sweep_log.csv` records events, clusters, timing and seeds
for each one. Holdout geometries are never trained on.

**Source.** `source_mode` in `sim.toml`: `lines` (default; one gamma per event drawn from a line table),
`mono` (2.447 MeV), or `ion` (Geant4 decays a nucleus). Line tables live in `xlzd/sim/line_tables/`, and
`notebooks/line_tables.ipynb` makes new ones for any isotope.

## Model

`cnp.py` and `mfgp.py` know nothing about detectors. Each **target** defines the labels, the loss, and how CNP
output collapses to the MF-GP scalar:

| target | CNP class | MF-GP scalar (per geometry) |
|---|---|---|
| `shell` | which of 100 nested cylindrical shells an interaction lands in | P(shells 1..`n_shell`), `shell/mfgp.toml` |
| `energy` | energy deposited inside the inner `inner_fraction` of the volume | P(energy in `target_energy ± target_half_width`) |

CNP inputs: geometry (R, H), source position (fractional), source direction, E0. The LF points come from the
CNP and the HF points from the simulation truth. `predict_holdout` labels the holdout files the same way as the
training data and compares the CNP and MF-GP with their truth.

To add a target, copy the structure of `targets/shell.py`. You need a labelling function, an HDF5 pool, the
CNP → MF-GP collapse, and the stage functions (`prepare`, `train_cnp`, `predict_cnp`, `train_mfgp`,
`validate_mfgp`, `predict_holdout`). Add its folder under `configs/` and its name to `TARGETS` in
`xlzd/shared/paths.py`.

## Outputs

```
outputs/<run>/
  configs/                      configs as used
  sim/  design.csv  sweep_log.csv  train/  holdout/
  <target>/prepared/            HDF5 blocks (training/{lf,hf}, validation/hf)
  <target>/cnp/                 cnp_<target>_model.pth, predictions, training curves
  <target>/mfgp/                mfgp_<target>_model.joblib, metrics, validation and grid predictions
  <target>/holdout/             holdout blocks, CNP and MF-GP predictions vs truth, plots
```

## Smoke test

```bash
python smoke_test/run_smoke_test.py                  # 12 small geometries with real Geant4, a few minutes
python smoke_test/run_smoke_test.py --fake-geant4    # no Geant4: toy ROOT files, checks the Python side
```

It has its own configs (`smoke_test/configs/`) and run folder (`outputs/smoke_test/`), and rebuilds both from
scratch each time. It checks that every stage runs, not that the model is good.

## History

This repo combines [apatnaik0/XLZD](https://github.com/apatnaik0/XLZD) (model) and
[letsgoseb388-glitch/XLZD_LXe](https://github.com/letsgoseb388-glitch/XLZD_LXe) (simulation). Both
histories are kept: use `git log --follow <file>` to trace a file back through the move.
