#!/usr/bin/env python3
"""End-to-end test on a few small geometries. Usage: python smoke_test/run_smoke_test.py [--fake-geant4] [--targets shell energy]"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

SMOKE_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake-geant4", action="store_true", help="use smoke_test/fake_geant4.py instead of the real binary")
    parser.add_argument("--targets", nargs="+", default=["shell", "energy"], choices=["shell", "energy"])
    parser.add_argument("--workers", type=int, default=2, help="geometries simulated at once")
    args = parser.parse_args()

    if args.fake_geant4:
        fake = SMOKE_DIR / "fake_geant4.py"
        fake.chmod(fake.stat().st_mode | 0o111)
        os.environ["AUTORESUM_G4_EXECUTABLE"] = str(fake)

    from autoresum import Run
    from autoresum.model.targets import energy, shell
    from autoresum.sim import g4
    from autoresum.sim.sweep import run_sweep

    run = Run("smoke_test_fake" if args.fake_geant4 else "smoke_test", configs_dir=SMOKE_DIR / "configs")
    if run.root.exists():
        shutil.rmtree(run.root)
    print(run)

    timings: dict[str, float] = {}

    def stage(name, fn, *a, **kw):
        print(f"\n===== {name} =====", flush=True)
        start = time.perf_counter()
        out = fn(*a, **kw)
        timings[name] = time.perf_counter() - start
        return out

    if not g4.executable().exists():
        stage("build Geant4", g4.build, setup=run.geant4_setup, cmake_args=run.machine.get("cmake_args", []))
    log = stage("sweep", run_sweep, run, n_workers=args.workers)
    assert (run.train_data / "file_manifest.csv").exists() and (run.holdout_data / "file_manifest.csv").exists()
    print(log[["filename", "n_events", "clusters", "clusters_below_min_energy"]].to_string(index=False))

    modules = {"shell": shell, "energy": energy}
    summary = {}
    for name in args.targets:
        target = modules[name]
        stage(f"{name}: prepare", target.prepare, run)
        stage(f"{name}: train CNP", target.train_cnp, run)
        stage(f"{name}: predict CNP (training)", target.predict_cnp, run, "training")
        stage(f"{name}: predict CNP (validation)", target.predict_cnp, run, "validation")
        stage(f"{name}: train MF-GP", target.train_mfgp, run)
        validation = stage(f"{name}: validate MF-GP", target.validate_mfgp, run)
        holdout = stage(f"{name}: predict holdout", target.predict_holdout, run)
        stage(f"{name}: MF-GP grid", target.mfgp_grid, run, n=20)

        p = run.target(name)
        for path in (p.cnp_model, p.mfgp_model, p.cnp_predictions("holdout"), holdout.mfgp.output_path):
            assert Path(path).exists(), f"missing output {path}"
        summary[name] = {"validation R2": validation.metrics["r2"], "holdout R2": holdout.mfgp.metrics["r2"],
                         "holdout geometries": holdout.n_geometries}

    print("\n===== smoke test passed =====")
    for name, seconds in timings.items():
        print(f"  {name:<34} {seconds:7.1f} s")
    for name, values in summary.items():
        print(f"  {name}: " + ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in values.items()))
    print(f"Outputs: {run.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
