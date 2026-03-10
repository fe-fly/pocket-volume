#!/usr/bin/env python
"""Pocket volume tracking over MD trajectories using convex hull of Ca atoms."""

import argparse
import os
import sys
import warnings

import MDAnalysis as mda
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull


def parse_residue_ranges(range_str: str) -> list[int]:
    """Parse residue range string like '50-80,120-140' into a list of resids."""
    resids = []
    for part in range_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            resids.extend(range(int(start), int(end) + 1))
        else:
            resids.append(int(part))
    return sorted(set(resids))


def detect_pocket_residues(universe: mda.Universe, ligand_resname: str, cutoff: float) -> list[int]:
    """Auto-detect pocket residues within cutoff of ligand (first frame)."""
    ligand = universe.select_atoms(f"resname {ligand_resname}")
    if len(ligand) == 0:
        raise ValueError(f"No atoms found with resname '{ligand_resname}'")
    protein = universe.select_atoms("protein")
    if len(protein) == 0:
        protein = universe.select_atoms("all") - ligand
    nearby = protein.select_atoms(f"around {cutoff} group lig", lig=ligand)
    resids = sorted(set(nearby.resids))
    if not resids:
        raise ValueError(f"No residues found within {cutoff} A of ligand '{ligand_resname}'")
    return resids


def compute_pocket_volumes(universe: mda.Universe, resids: list[int]) -> list[dict]:
    """Compute convex hull volume of pocket Ca atoms for each frame."""
    sel_str = "name CA and resid " + " ".join(str(r) for r in resids)
    pocket_ca = universe.select_atoms(sel_str)

    if len(pocket_ca) == 0:
        warnings.warn("No CA atoms found for given pocket residues. Trying all atoms in those residues.")
        sel_str = "resid " + " ".join(str(r) for r in resids)
        pocket_ca = universe.select_atoms(sel_str)

    if len(pocket_ca) == 0:
        raise ValueError("No atoms selected for pocket residues.")

    results = []
    for ts in universe.trajectory:
        positions = pocket_ca.positions
        if len(positions) < 4:
            warnings.warn(f"Frame {ts.frame}: fewer than 4 pocket atoms ({len(positions)}), skipping.")
            continue
        try:
            hull = ConvexHull(positions)
            volume = hull.volume
        except Exception as e:
            warnings.warn(f"Frame {ts.frame}: ConvexHull failed ({e}), skipping.")
            continue
        results.append({
            "frame": ts.frame,
            "time": ts.time,
            "volume_A3": volume,
        })
    return results


def write_csv(results: list[dict], path: str) -> None:
    """Write results to CSV."""
    with open(path, "w") as f:
        f.write("frame,time,volume_A3\n")
        for row in results:
            f.write(f"{row['frame']},{row['time']:.4f},{row['volume_A3']:.4f}\n")


def write_plot(results: list[dict], path: str) -> None:
    """Write volume vs time plot."""
    frames = [r["frame"] for r in results]
    times = [r["time"] for r in results]
    volumes = [r["volume_A3"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times, volumes, "-o", markersize=3, linewidth=1)
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Pocket Volume ($\\AA^3$)")
    ax.set_title("Binding Pocket Volume over Trajectory")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_pipeline(universe: mda.Universe, resids: list[int], output_dir: str) -> list[dict]:
    """Run the full pipeline: compute volumes, write CSV and plot."""
    os.makedirs(output_dir, exist_ok=True)
    results = compute_pocket_volumes(universe, resids)
    if not results:
        raise RuntimeError("No frames produced valid convex hull volumes.")
    csv_path = os.path.join(output_dir, "volume_vs_time.csv")
    plot_path = os.path.join(output_dir, "volume_plot.png")
    write_csv(results, csv_path)
    write_plot(results, plot_path)
    print(f"Wrote {len(results)} frames to {csv_path}")
    print(f"Plot saved to {plot_path}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track binding pocket volume over an MD trajectory using convex hull of Ca atoms."
    )
    parser.add_argument("trajectory", help="Trajectory file (e.g. traj.xtc)")
    parser.add_argument("topology", help="Topology file (e.g. top.tpr)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--pocket-residues",
        type=str,
        help='Explicit pocket residue ranges, e.g. "50-80,120-140"',
    )
    group.add_argument(
        "--ligand-resname",
        type=str,
        help="Ligand residue name for auto-detection (e.g. LIG)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=6.0,
        help="Cutoff distance (A) for ligand-based pocket detection (default: 6.0)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="pocket_vol",
        help="Output directory (default: pocket_vol/)",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    u = mda.Universe(args.topology, args.trajectory)

    if args.pocket_residues:
        resids = parse_residue_ranges(args.pocket_residues)
        print(f"Using explicit pocket residues: {len(resids)} residues")
    else:
        resids = detect_pocket_residues(u, args.ligand_resname, args.cutoff)
        print(f"Auto-detected {len(resids)} pocket residues within {args.cutoff} A of {args.ligand_resname}")

    run_pipeline(u, resids, args.output)


if __name__ == "__main__":
    main()
