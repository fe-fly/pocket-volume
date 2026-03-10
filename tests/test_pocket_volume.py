"""Tests for pocket_volume pipeline using synthetic trajectories."""

import csv
import os
import tempfile

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader

# Add parent to path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pocket_volume


def make_synthetic_universe(n_frames=10, n_residues=10, atoms_per_res=3, seed=42):
    """Create a synthetic MDAnalysis Universe with multiple frames."""
    rng = np.random.default_rng(seed)
    n_atoms = n_residues * atoms_per_res
    atom_resindex = np.repeat(range(n_residues), atoms_per_res)

    u = mda.Universe.empty(
        n_atoms,
        n_residues=n_residues,
        atom_resindex=atom_resindex,
        trajectory=True,
    )

    # Set atom attributes
    atom_names = []
    for i in range(n_residues):
        atom_names.extend(["CA", "CB", "C"] if atoms_per_res == 3 else ["CA"] * atoms_per_res)
    u.add_TopologyAttr("name", atom_names)
    u.add_TopologyAttr("resid", list(range(1, n_residues + 1)))
    u.add_TopologyAttr("resname", ["ALA"] * n_residues)

    # Generate coordinates: spread residues in space so convex hull is non-degenerate
    coords = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
    for f in range(n_frames):
        for r in range(n_residues):
            # Each residue gets a base position + noise
            base = rng.uniform(5, 45, size=3)
            for a in range(atoms_per_res):
                idx = r * atoms_per_res + a
                coords[f, idx] = base + rng.normal(0, 1, size=3)

    u.load_new(coords, format=MemoryReader)
    return u


class TestParseResidueRanges:
    def test_simple_range(self):
        assert pocket_volume.parse_residue_ranges("1-5") == [1, 2, 3, 4, 5]

    def test_multiple_ranges(self):
        result = pocket_volume.parse_residue_ranges("1-3,7-9")
        assert result == [1, 2, 3, 7, 8, 9]

    def test_single_values(self):
        result = pocket_volume.parse_residue_ranges("1,5,10")
        assert result == [1, 5, 10]

    def test_mixed(self):
        result = pocket_volume.parse_residue_ranges("1-3,5,8-10")
        assert result == [1, 2, 3, 5, 8, 9, 10]

    def test_dedup(self):
        result = pocket_volume.parse_residue_ranges("1-5,3-7")
        assert result == [1, 2, 3, 4, 5, 6, 7]


class TestComputePocketVolumes:
    def test_basic_volumes(self):
        u = make_synthetic_universe(n_frames=10, n_residues=10)
        resids = list(range(1, 7))  # 6 residues -> 6 CA atoms -> valid for hull
        results = pocket_volume.compute_pocket_volumes(u, resids)
        assert len(results) == 10
        for r in results:
            assert r["volume_A3"] > 0
            assert "frame" in r
            assert "time" in r

    def test_too_few_atoms_skipped(self):
        """If pocket has < 4 CA atoms, frames should be skipped with warning."""
        u = make_synthetic_universe(n_frames=5, n_residues=10)
        resids = [1, 2]  # Only 2 CA atoms -> < 4
        with pytest.warns(UserWarning, match="fewer than 4"):
            results = pocket_volume.compute_pocket_volumes(u, resids)
        assert len(results) == 0


class TestPipeline:
    def test_full_pipeline_pocket_residues(self):
        u = make_synthetic_universe(n_frames=10, n_residues=10)
        resids = list(range(1, 8))  # 7 pocket residues

        with tempfile.TemporaryDirectory() as tmpdir:
            results = pocket_volume.run_pipeline(u, resids, tmpdir)

            csv_path = os.path.join(tmpdir, "volume_vs_time.csv")
            plot_path = os.path.join(tmpdir, "volume_plot.png")

            # CSV exists and has 10 data rows
            assert os.path.isfile(csv_path)
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            assert len(rows) == 10
            for row in rows:
                assert float(row["volume_A3"]) > 0

            # Plot exists
            assert os.path.isfile(plot_path)
            assert os.path.getsize(plot_path) > 0

            # Return values
            assert len(results) == 10
            for r in results:
                assert r["volume_A3"] > 0

    def test_volumes_are_positive(self):
        u = make_synthetic_universe(n_frames=10, n_residues=10)
        resids = list(range(1, 11))
        results = pocket_volume.compute_pocket_volumes(u, resids)
        assert all(r["volume_A3"] > 0 for r in results)


class TestCLIParser:
    def test_pocket_residues_mode(self):
        parser = pocket_volume.build_parser()
        args = parser.parse_args(["traj.xtc", "top.tpr", "--pocket-residues", "50-80,120-140"])
        assert args.trajectory == "traj.xtc"
        assert args.topology == "top.tpr"
        assert args.pocket_residues == "50-80,120-140"
        assert args.ligand_resname is None

    def test_ligand_mode(self):
        parser = pocket_volume.build_parser()
        args = parser.parse_args(["traj.xtc", "top.tpr", "--ligand-resname", "LIG", "--cutoff", "5.0"])
        assert args.ligand_resname == "LIG"
        assert args.cutoff == 5.0
        assert args.pocket_residues is None

    def test_mutually_exclusive(self):
        parser = pocket_volume.build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["traj.xtc", "top.tpr"])  # neither provided
