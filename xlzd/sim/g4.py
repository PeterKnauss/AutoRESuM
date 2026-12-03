"""Build the Geant4 executable and run macros with it.

The binary is architecture-specific, so each machine builds its own copy into
``xlzd/sim/build/<os>_<arch>/XLZD_LXe`` (gitignored). Geant4 needs its environment (geant4-config on PATH,
G4*DATA variables). Either start Jupyter from a shell that sourced geant4.sh, or set ``geant4_setup`` in
configs/paths.toml (or paths.local.toml) and every command here sources it first.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

SIM_DIR = Path(__file__).resolve().parent
GEANT4_DIR = SIM_DIR / "geant4"
BUILD_ROOT = SIM_DIR / "build"
LINE_TABLES_DIR = SIM_DIR / "line_tables"
EXECUTABLE_NAME = "XLZD_LXe"
ROOT_OUTPUT_NAME = "LXe_output.root"  # written by the simulation into its working directory (src/run.cc)


def platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    return f"{system}_{machine}"


def build_dir() -> Path:
    return BUILD_ROOT / platform_tag()


def executable() -> Path:
    """The simulation binary for this machine. $XLZD_G4_EXECUTABLE overrides it (the smoke test uses this)."""
    override = os.environ.get("XLZD_G4_EXECUTABLE")
    return Path(override) if override else build_dir() / EXECUTABLE_NAME


def require_executable() -> Path:
    path = executable()
    if not path.exists():
        raise FileNotFoundError(
            f"No Geant4 build for this machine ({platform_tag()}) at {path}. "
            "Run xlzd.sim.g4.build(...) first (notebooks/01_sim.ipynb, 'Build')."
        )
    return path


def _with_setup(cmd: Sequence[str], setup: Path | None) -> tuple[list[str], dict]:
    """Prefix a command so it runs after sourcing geant4.sh (if one is given)."""
    env = dict(os.environ)
    if setup is None:
        return [str(c) for c in cmd], env
    setup = Path(setup)
    if not setup.exists():
        raise FileNotFoundError(f"geant4_setup does not exist: {setup}")
    env["XLZD_GEANT4_SETUP"] = str(setup)
    wrapped = ["bash", "-c", 'source "$XLZD_GEANT4_SETUP" >/dev/null 2>&1 && exec "$@"', "bash", *map(str, cmd)]
    return wrapped, env


def _run(cmd: Sequence[str], *, cwd: Path, setup: Path | None, log_path: Path | None = None) -> None:
    full, env = _with_setup(cmd, setup)
    if log_path is None:
        subprocess.run(full, cwd=cwd, env=env, check=True)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        result = subprocess.run(full, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-30:])
        raise RuntimeError(f"{Path(cmd[0]).name} failed (exit {result.returncode}). Last lines of {log_path}:\n{tail}")


def build(*, setup: Path | None = None, cmake_args: Sequence[str] = (), jobs: int | None = None, clean: bool = False) -> Path:
    """Configure and compile the simulation for this machine. Returns the executable path.

    clean=True deletes the build folder first (needed after adding or removing .cc files, since
    CMakeLists.txt collects sources with a glob at configure time).
    """
    out = build_dir()
    if clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs or os.cpu_count() or 4
    _run(["cmake", *cmake_args, str(GEANT4_DIR)], cwd=out, setup=setup)
    _run(["make", f"-j{jobs}"], cwd=out, setup=setup)
    path = require_executable()
    print(f"Built {path}")
    return path


def run_macro(macro: Path, *, cwd: Path, setup: Path | None = None, log_path: Path | None = None) -> Path:
    """Run the simulation in batch mode on one macro. Returns the ROOT file it wrote in cwd."""
    exe = require_executable()
    root_file = Path(cwd) / ROOT_OUTPUT_NAME
    if root_file.exists():
        root_file.unlink()
    _run([str(exe), Path(macro).name], cwd=Path(cwd), setup=setup, log_path=log_path)
    if not root_file.exists():
        raise RuntimeError(f"Geant4 finished but wrote no {ROOT_OUTPUT_NAME} in {cwd}")
    return root_file


def line_table_path(name: str | Path) -> Path:
    """A line table by file name (looked up in xlzd/sim/line_tables/) or by path."""
    path = Path(name)
    if path.is_absolute() or path.exists():
        return path.resolve()
    candidate = LINE_TABLES_DIR / path
    if not candidate.exists():
        available = sorted(p.name for p in LINE_TABLES_DIR.glob("*.txt"))
        raise FileNotFoundError(f"Line table {name!r} not found in {LINE_TABLES_DIR}. Available: {available}")
    return candidate
