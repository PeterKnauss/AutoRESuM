#!/usr/bin/env python3
"""Stand-in for the XLZD_LXe binary, for testing the Python pipeline on a machine without Geant4.

Reads the same macro the real binary gets and writes LXe_output.root with the same trees
(LXeDeposits, LXeEvents, and LXeGammas in ion mode). The physics is a toy: gammas start on the skin,
interact after an exponential path length and deposit part or all of E0 in a few nearby steps. The numbers
mean nothing; the file layout matches, so sweep -> clustering -> conversion -> model runs end to end.

Used by run_smoke_test.py --fake-geant4 (through $XLZD_G4_EXECUTABLE). Never used for real data.
"""

import re
import sys
from pathlib import Path

import numpy as np
import uproot

ATTENUATION_MM = 90.0


def parse_macro(text):
    def value(pattern, cast, default=None):
        m = re.search(pattern, text, re.M)
        return cast(m.group(1)) if m else default
    return {
        "radius": value(r"^/detector/radius\s+([\d.]+)", float),
        "half_height": value(r"^/detector/halfHeight\s+([\d.]+)", float),
        "n_events": value(r"^/run/beamOn\s+(\d+)", int),
        "mode": value(r"^/generator/mode\s+(\w+)", str, "lines"),
        "spectrum": value(r"^/generator/spectrumFile\s+(\S+)", str),
        "seed": value(r"^/random/setSeeds\s+(\d+)", int, 1),
        "ion": value(r"^/generator/isotope\s+(\w+)", str) or value(r"^/generator/ionZ\s+(\d+)", str),
    }


def read_lines(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split("#", 1)[0].split()
        if parts:
            rows.append([float(v) for v in parts[:3]])
    rows = np.array(rows)
    sampling = rows[:, 2] if rows.shape[1] > 2 else rows[:, 1]
    return rows[:, 0], rows[:, 1], sampling


def inside(p, R, H):
    return (np.hypot(p[..., 0], p[..., 1]) <= R) & (np.abs(p[..., 2]) <= H)


def skin_points(rng, n, R, H):
    side, cap = 2 * np.pi * R * 2 * H, np.pi * R**2
    choice = rng.choice(3, size=n, p=np.array([side, cap, cap]) / (side + 2 * cap))
    phi = rng.uniform(0, 2 * np.pi, n)
    r = np.where(choice == 0, R, R * np.sqrt(rng.uniform(0, 1, n)))
    z = np.select([choice == 0, choice == 1], [rng.uniform(-H, H, n), H], -H)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def isotropic(rng, n):
    cos_t = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    sin_t = np.sqrt(1 - cos_t**2)
    return np.column_stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])


def main():
    macro = Path(sys.argv[1])
    cfg = parse_macro(macro.read_text())
    R, H, n = cfg["radius"], cfg["half_height"], cfg["n_events"]
    rng = np.random.default_rng(cfg["seed"])
    out = Path.cwd() / "LXe_output.root"

    if cfg["mode"] == "ion":
        # Toy decay: a few fixed lines per "isotope", 1-3 gammas per decay
        lines = np.array([0.2386, 0.5832, 0.8606, 2.6145])
        k = rng.integers(1, 4, n)
        energies = rng.choice(lines, size=int(k.sum()), p=[0.4, 0.3, 0.05, 0.25])
        with uproot.recreate(out) as f:
            f["LXeGammas"] = {"eventID": np.repeat(np.arange(n), k).astype(np.int32), "E": energies}
            f["LXeEvents"] = {"eventID": np.arange(n, dtype=np.int32), "E0": np.zeros(n), "dirX": np.zeros(n), "dirY": np.zeros(n),
                              "dirZ": np.zeros(n), "weight": np.ones(n), "nGamma": k.astype(np.int32), "eGammaSum": np.zeros(n)}
        return

    if cfg["mode"] == "lines" and cfg["spectrum"]:
        e_lines, intensity, sampling = read_lines(cfg["spectrum"])
        idx = rng.choice(len(e_lines), size=n, p=sampling / sampling.sum())
        e0 = e_lines[idx]
        weight = (intensity[idx] / intensity.sum()) / (sampling[idx] / sampling.sum())
    else:
        e0 = np.full(n, 2.447)
        weight = np.ones(n)

    source = skin_points(rng, n, R, H)
    direction = isotropic(rng, n)
    first = source + rng.exponential(ATTENUATION_MM, n)[:, None] * direction

    cols = {k: [] for k in ("eventID", "sx", "sy", "sz", "x", "y", "z", "ETPC", "trackID", "E0")}
    for i in np.flatnonzero(inside(first, R, H)):
        n_int = 1 + rng.poisson(1.5)
        points = [first[i]]
        for _ in range(n_int - 1):
            points.append(points[-1] + rng.exponential(40.0) * isotropic(rng, 1)[0])
        points = np.array(points)
        points = points[inside(points, R, H)]
        absorbed = e0[i] * (1.0 if rng.random() < 0.4 else rng.uniform(0.1, 0.9))
        shares = rng.dirichlet(np.ones(len(points))) * absorbed
        for p, e in zip(points, shares):
            for step in range(2):  # two steps < 1 mm apart, merged by the 5 mm clustering
                q = p + rng.normal(0, 0.3, 3)
                cols["eventID"].append(i)
                cols["sx"].append(source[i, 0]); cols["sy"].append(source[i, 1]); cols["sz"].append(source[i, 2])
                cols["x"].append(q[0]); cols["y"].append(q[1]); cols["z"].append(q[2])
                cols["ETPC"].append(e / 2); cols["trackID"].append(1 + step); cols["E0"].append(e0[i])

    deposits = {k: np.asarray(v, dtype=np.int32 if k in ("eventID", "trackID") else np.float64) for k, v in cols.items()}
    with uproot.recreate(out) as f:
        f["LXeDeposits"] = deposits
        f["LXeEvents"] = {
            "eventID": np.arange(n, dtype=np.int32), "E0": e0, "dirX": direction[:, 0], "dirY": direction[:, 1],
            "dirZ": direction[:, 2], "weight": weight, "nGamma": np.zeros(n, dtype=np.int32), "eGammaSum": np.zeros(n),
        }
    print(f"fake_geant4: R={R} H={H} events={n} deposits={len(deposits['ETPC'])}")


if __name__ == "__main__":
    main()
