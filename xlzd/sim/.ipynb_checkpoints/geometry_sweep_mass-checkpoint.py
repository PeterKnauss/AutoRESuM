import subprocess
import platform, sys
from pathlib import Path
import argparse
import numpy as np
from scipy.stats import qmc
import matplotlib.pyplot as plt
from root_to_csv import cluster_lxe_csv
""" 
Geometry configurations in mm
(radius, half_height, num_events, fidelity, holdout)

Fidelity
0: LF ~ 50,000 run events
1: HF ~ 1,500,000 run events

Sets
LF train:   100 geometries, fidelity 0
HF train:    20 geometries, fidelity 1
HF holdout:  10 geometries, fidelity 1, written to <output>/holdout/ so they never enter a training manifest
"""
n_points_lf = 100
n_points_hf = 20
n_points_holdout = 10
mass_min, mass_max = 55, 85            # tonnes of LXe
aspect_min, aspect_max = 0.7, 1.4      # half_height / radius
density = 2.953                        # tonnes per m^3
energycut = 0.05

fig, ax = plt.subplots(figsize=(6, 5))
all_points = []
# (number of points, plot color, plot marker, label, fidelity, run events, holdout flag)
sets = [(n_points_lf, 'blue', '.', 'LF train', 0, 5e4, 0),
        (n_points_hf, 'red', 'o', 'HF train', 1, 1.5e6, 0),
        (n_points_holdout, 'black', '^', 'HF holdout', 1, 1.5e6, 1)]
for i, (n_points, color, marker, label, fidelity, n_events, holdout) in enumerate(sets):
    # base seed 44 (was 42) keeps every holdout geometry at least 0.03 (in the unit design box) from any training one
    sampler = qmc.LatinHypercube(d=2, seed=44+i)
    sample = sampler.random(n=n_points)

    # Convert [0, 1) samples to mass (linear) and aspect ratio (log), then to radius and half-height in mm
    mass = mass_min + sample[:, 0] * (mass_max - mass_min)
    aspect = np.exp(np.log(aspect_min) + sample[:, 1] * (np.log(aspect_max) - np.log(aspect_min)))
    r_float = (mass / density * 1e9 / (2 * np.pi * aspect)) ** (1 / 3)
    r = np.rint(r_float).astype(int)
    z = np.rint(aspect * r_float).astype(int)
    points = np.column_stack((r, z, 
                              np.full(n_points, n_events), 
                              np.full(n_points, fidelity),
                              np.full(n_points, holdout)
                             ))
    all_points.append(points)
    ax.scatter(points[:, 0], points[:, 1], color=color, marker=marker, s=28, label=f"{label} ({n_points})")

# Finish building geometries and plot
geometries = np.vstack(all_points)
if len({(g[0], g[1]) for g in geometries}) != len(geometries):
    raise RuntimeError("Two geometries have the same radius and half-height")
# Dashed curves: 60 t and 80 t of LXe, to show where the band sits
r_curve = np.linspace(800, 2200, 200)
for m in (60, 80):
    ax.plot(r_curve, m / density * 1e9 / (2 * np.pi * r_curve ** 2), 'k--', lw=0.8)
    r_label = np.sqrt(m / density * 1e9 / (2 * np.pi * 2100.0))  # where the curve reaches half-height 2100 mm
    ax.annotate(f"{m} t", (r_label, 2100), fontsize=8, ha="right")
ax.set_xlim(800, 2250)
ax.set_ylim(800, 2250)
ax.set_xlabel("Radius (mm)")
ax.set_ylabel("Half-Height (mm)")
handles, labels = ax.get_legend_handles_labels()
order = [1, 0, 2]  # HF train, LF train, HF holdout
ax.legend([handles[k] for k in order], [labels[k] for k in order], fontsize=8)
fig.tight_layout()
fig.savefig("./points_plot.png", dpi=150)

# Build up input Arguments
parser = argparse.ArgumentParser(
    description="Starting script for running XLZD RESuM simulations"
)
parser.add_argument(
    "--dir",
    type=str,
    default=None,
    help="Main simulation directory. Includes builds, src, runtime, etc.",
)
parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output file directory for simulation data."
)
args = parser.parse_args()

# Create main sim directory
if args.dir is None:
    sim_dir = Path(__file__).resolve().parent
else:
    sim_dir = Path(args.dir).resolve()

# Find machine and system and pick right build
system = platform.system()
machine = platform.machine()
if system == "Linux" and machine in ("x86_64", "AMD64"):
    build_dir = sim_dir / "builds" / "linux_x86_64"
elif system == "Darwin" and machine == "arm64":
    build_dir = sim_dir / "builds" / "macos_arm64"
else:
    raise RuntimeError(f"No prebuild executable for {system} {machine}")

# Find executable file and output and make them
executable =  build_dir / "XLZD_LXe"
if not executable.exists():
    raise FileNotFoundError(f"Prebuild executable not found for {system} {machine}: {executable}")
if args.output is None:
    output_dir = sim_dir / "simulation_data"
else:
    output_dir = Path(args.output).resolve()
output_dir.mkdir(parents=True, exist_ok=True)

for i, (radius, halfheight, nevents, fidelity, holdout) in enumerate(geometries):
    radius = int(radius)
    halfheight = int(halfheight)
    nevents = int(nevents)
    fidelity = int(fidelity)
    holdout = int(holdout)
    # Each run gets its own random seeds so no two geometries share a random stream
    seed1, seed2 = (int(x) & 0x7FFFFFFF or 1 for x in np.random.SeedSequence(2026, spawn_key=(i,)).generate_state(2))
    
    print(f"\n=== Running R={radius}mm H={halfheight}mm events={nevents} fidelity={fidelity} holdout={holdout} ===")
    
    # Write run.mac
    mac_content = f"""
/run/initialize
/detector/radius {radius} mm
/detector/halfHeight {halfheight} mm
/detector/energyCut {energycut} keV
/generator/radius {radius} mm
/generator/halfHeight {halfheight} mm
/generator/mode lines
/generator/spectrumFile ../line_tables/Bi214_lines.txt
/run/reinitializeGeometry
/random/setSeeds {seed1} {seed2}
/run/beamOn {nevents}
"""
    # Setup runtime and root files/output path
    runtime = sim_dir / "runtime"
    mac_path = runtime / "run_sweep.mac"
    mac_path.write_text(mac_content)
    root_file = runtime / "LXe_output.root"
    if root_file.exists(): root_file.unlink()
    set_dir = output_dir / "holdout" if holdout else output_dir
    set_dir.mkdir(parents=True, exist_ok=True)
    output_file = set_dir / f"R{radius}_H{halfheight}_F{fidelity}.csv"
    
    # Run simulation
    subprocess.run([str(executable), "run_sweep.mac"], cwd=runtime, check=True)

    # Convert to CSV
    cluster_lxe_csv(root_file, output_file, write_meta=False)
    
    print(f"Done: {output_file.name} saved to {set_dir}")

print("\n=== Sweep complete ===")
