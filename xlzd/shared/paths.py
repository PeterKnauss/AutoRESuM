"""Repo paths, config loading, and the per-run output layout.

Every stage reads its settings from ``configs/`` and writes under ``outputs/<run name>/``::

    outputs/<run>/
    ├── configs/            copies of every config a stage loaded (what the run actually used)
    ├── sim/train/          converted CSVs + file_manifest.csv (LF + HF training geometries)
    ├── sim/holdout/        converted CSVs + file_manifest.csv (held-out HF geometries)
    ├── shell/{prepared,cnp,mfgp,holdout}/
    └── energy/{prepared,cnp,mfgp,holdout}/
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
OUTPUTS_ENV = "XLZD_OUTPUTS"
MANIFEST_NAME = "file_manifest.csv"
TARGETS = ("shell", "energy")


def load_toml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    with path.open("rb") as f:
        return tomllib.load(f)


def _resolve(path: str | Path) -> Path:
    """Expand ~ and make relative paths relative to the repo root (not the notebook's folder)."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


@dataclass(frozen=True)
class TargetPaths:
    """Where one target (shell or energy) reads configs and writes results inside a run."""

    name: str
    configs: Path
    prepared: Path
    cnp: Path
    mfgp: Path
    holdout: Path

    @property
    def target_config(self) -> Path:
        return self.configs / "target.toml"

    @property
    def cnp_config(self) -> Path:
        return self.configs / "cnp.toml"

    @property
    def mfgp_config(self) -> Path:
        return self.configs / "mfgp.toml"

    @property
    def cnp_model(self) -> Path:
        return self.cnp / f"cnp_{self.name}_model.pth"

    @property
    def mfgp_model(self) -> Path:
        return self.mfgp / f"mfgp_{self.name}_model.joblib"

    def cnp_predictions(self, split: str) -> Path:
        """CNP output per split: training, validation, or holdout."""
        if split == "holdout":
            return self.holdout / f"cnp_{self.name}_holdout_predictions.csv"
        suffix = "" if split == "training" else f"_{split}"
        return self.cnp / f"cnp_{self.name}_output{suffix}.csv"


class Run:
    """One named pipeline run. Everything it produces lives in ``outputs/<name>/``.

    Args:
        name: run name, used as the output folder name.
        configs_dir: folder holding ``sim.toml``, ``shell/`` and ``energy/`` (default: ``configs/``).
        outputs_root: parent of the run folder. If not given: $XLZD_OUTPUTS, then ``outputs_root`` in
            ``configs/paths.local.toml`` / ``configs/paths.toml``, then ``outputs/`` in the repo.
    """

    def __init__(self, name: str, *, configs_dir: str | Path | None = None, outputs_root: str | Path | None = None):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", str(name)):
            raise ValueError(f"Run name may only use letters, digits, '.', '_' and '-': {name!r}")
        self.name = str(name)
        self.configs_dir = _resolve(configs_dir) if configs_dir is not None else CONFIGS_DIR
        if not self.configs_dir.is_dir():
            raise FileNotFoundError(
                f"Config folder not found: {self.configs_dir}. Install the repo in editable mode "
                "(pip install -e . from the repo root) so the package can find configs/."
            )
        self.machine = self._machine_settings()

        if outputs_root is None:
            outputs_root = os.environ.get(OUTPUTS_ENV) or self.machine.get("outputs_root") or "outputs"
        self.outputs_root = _resolve(outputs_root)
        self.root = self.outputs_root / self.name

    def _machine_settings(self) -> dict:
        """Machine-specific paths: configs/paths.toml, overridden key by key by configs/paths.local.toml (gitignored).

        Always read from the main configs/ folder, so a smoke test or other configs_dir uses the same machine.
        """
        settings: dict = {}
        for name in ("paths.toml", "paths.local.toml"):
            if (CONFIGS_DIR / name).exists():
                settings.update(load_toml(CONFIGS_DIR / name))
        return settings

    # --- sim -----------------------------------------------------------------------------------------------
    @property
    def sim_dir(self) -> Path:
        return self.root / "sim"

    @property
    def train_data(self) -> Path:
        return self.sim_dir / "train"

    @property
    def holdout_data(self) -> Path:
        return self.sim_dir / "holdout"

    @property
    def geant4_setup(self) -> Path | None:
        """geant4.sh to source before building or running Geant4 (None: the environment is already set)."""
        value = str(self.machine.get("geant4_setup", "")).strip()
        return _resolve(value) if value else None

    # --- model ---------------------------------------------------------------------------------------------
    def target(self, name: str) -> TargetPaths:
        if name not in TARGETS:
            raise ValueError(f"Unknown target {name!r}; expected one of {TARGETS}")
        base = self.root / name
        return TargetPaths(
            name=name,
            configs=self.configs_dir / name,
            prepared=base / "prepared",
            cnp=base / "cnp",
            mfgp=base / "mfgp",
            holdout=base / "holdout",
        )

    # --- configs -------------------------------------------------------------------------------------------
    def config_path(self, relative: str | Path) -> Path:
        return self.configs_dir / relative

    def config(self, relative: str | Path) -> dict:
        """Load ``configs/<relative>`` and keep a copy in ``outputs/<run>/configs/`` as a record of the run."""
        source = self.config_path(relative)
        raw = load_toml(source)
        snapshot = self.root / "configs" / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, snapshot)
        return raw

    def __repr__(self) -> str:
        return f"Run({self.name!r}, root={str(self.root)!r}, configs={str(self.configs_dir)!r})"
