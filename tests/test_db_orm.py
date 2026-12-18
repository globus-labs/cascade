"""Tests for the TrajectoryDB ORM layer."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.db import connect
from ase.build import molecule
from sqlalchemy.exc import IntegrityError

from ase.calculators.singlepoint import SinglePointCalculator

from cascade.agents.db_orm import TrajectoryDB, DBTrajectory, DBTrajectoryChunk, DBTrainingFrame
from cascade.model import AuditStatus


@pytest.fixture
def temp_db_url(tmpdir) -> str:
    """Create a temporary SQLite database for testing."""
    db_path = Path(tmpdir) / "test.db"
    return f"sqlite:///{db_path}"


@pytest.fixture
def traj_db(temp_db_url) -> TrajectoryDB:
    """Create a TrajectoryDB instance with a temporary database."""
    db = TrajectoryDB(temp_db_url)
    db.create_tables()
    return db


def test_engine_shared_per_url(temp_db_url, tmpdir):
    """TrajectoryDB objects for the same URL share one engine; a different URL gets its own"""
    a, b = TrajectoryDB(temp_db_url), TrajectoryDB(temp_db_url)
    assert a.engine is b.engine
    other = TrajectoryDB(f"sqlite:///{Path(tmpdir) / 'other.db'}")
    assert other.engine is not a.engine


@pytest.fixture
def ase_db(temp_db_url) -> connect:
    """Create an ASE database connection."""
    return connect(temp_db_url.replace("sqlite:///", ""))


@pytest.fixture
def example_atoms() -> Atoms:
    """Create example atoms for testing."""
    water = molecule('H2O')
    water.cell = [4.] * 3
    water.pbc = True
    return water


@pytest.fixture
def labeled_atoms(example_atoms) -> Atoms:
    """Atoms with energy and forces attached via SinglePointCalculator, as produced by label_frame."""
    atoms = example_atoms.copy()
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=-10.5,
        forces=np.ones((len(atoms), 3)) * 0.1,
    )
    return atoms


class TestTrajectoryDB:
    """Test suite for TrajectoryDB class."""

    def test_initialize_trajectory(self, traj_db, example_atoms):
        """Test initializing a trajectory."""
        run_id = "test_run"
        traj_id = 0
        target_length = 100

        traj_db.initialize_trajectory(
            run_id=run_id,
            traj_id=traj_id,
            target_length=target_length,
            init_atoms=example_atoms
        )

        # Query to verify using get_trajectory
        db_traj = traj_db.get_trajectory(run_id, traj_id)
        assert db_traj is not None
        assert db_traj['run_id'] == run_id
        assert db_traj['traj_id'] == traj_id
        assert db_traj['target_length'] == target_length
        assert db_traj['chunks_completed'] == 0
        assert db_traj['init_atoms_json'] is not None
        assert 'positions' in db_traj['init_atoms_json']
        assert 'numbers' in db_traj['init_atoms_json']
    
    def test_get_initial_atoms(self, traj_db, example_atoms):
        """Test getting initial atoms for a trajectory."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )
        
        # Get initial atoms
        init_atoms = traj_db.get_initial_atoms("test_run", 0)
        assert init_atoms is not None
        assert len(init_atoms) == len(example_atoms)
        assert np.allclose(init_atoms.get_positions(), example_atoms.get_positions())
        assert np.allclose(init_atoms.get_atomic_numbers(), example_atoms.get_atomic_numbers())
        assert np.allclose(init_atoms.cell, example_atoms.cell)
        assert np.allclose(init_atoms.pbc, example_atoms.pbc)

    def test_initialize_trajectory_idempotent(self, traj_db, example_atoms):
        """Test that initializing the same trajectory twice returns the same object."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Verify only one trajectory exists
        traj = traj_db.get_trajectory("test_run", 0)
        assert traj is not None

    def test_add_chunk_attempt(self, traj_db, example_atoms):
        """Test adding a chunk attempt."""
        # First initialize trajectory
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add a chunk attempt
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        # Query to verify
        chunk = traj_db.get_chunk_attempt("test_run", 0, 0, 0)
        assert chunk is not None
        assert chunk['run_id'] == "test_run"
        assert chunk['traj_id'] == 0
        assert chunk['chunk_id'] == 0
        assert chunk['model_version'] == 0
        assert chunk['n_frames'] == 10
        assert chunk['audit_status'] == AuditStatus.PENDING
        assert chunk['attempt_index'] == 0

    def test_add_chunk_attempt_multiple_attempts(self, traj_db, example_atoms):
        """Test adding multiple attempts for the same chunk."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add first attempt
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.FAILED
        )

        # Add second attempt
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=1,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        # Query to verify
        chunk1 = traj_db.get_chunk_attempt("test_run", 0, 0, 0)
        chunk2 = traj_db.get_chunk_attempt("test_run", 0, 0, 1)
        assert chunk1 is not None
        assert chunk2 is not None
        assert chunk1['attempt_index'] == 0
        assert chunk2['attempt_index'] == 1

    def test_add_chunk_attempt_manual_attempt_index(self, traj_db, example_atoms):
        """Test adding chunk with manual attempt index."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING,
            attempt_index=5
        )

        # Query to verify
        chunk = traj_db.get_chunk_attempt("test_run", 0, 0, 5)
        assert chunk is not None
        assert chunk['attempt_index'] == 5

    def test_update_chunk_audit_status(self, traj_db, example_atoms):
        """Test updating chunk audit status."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        chunk = traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        # Verify the update
        updated_chunk = traj_db.get_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0
        )

        assert updated_chunk['audit_status'] == AuditStatus.PASSED

    def test_update_chunk_audit_status_increments_completed(self, traj_db, example_atoms):
        """Test that updating to PASSED increments chunks_completed."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add and pass chunk 0
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        traj = traj_db.get_trajectory("test_run", 0)
        assert traj['chunks_completed'] == 1

    def test_get_passed_chunks(self, traj_db, example_atoms):
        """Test getting all passed chunks."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add some chunks with different statuses
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=1,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=2,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        # Pass chunks 0 and 2
        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=2,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        passed_chunks = traj_db.get_passed_chunks("test_run", 0)

        # Extract chunk_id values
        chunk_ids = [chunk['chunk_id'] for chunk in passed_chunks]
        assert len(chunk_ids) == 2
        assert set(chunk_ids) == {0, 2}

    def test_get_trajectory_atoms(self, traj_db, example_atoms):
        """Test getting all atoms from passed chunks."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add and pass some chunks with frames
        n_chunks = 3
        for chunk_id in range(n_chunks):
            attempt_idx = traj_db.get_next_attempt_index("test_run", 0, chunk_id)
            
            chunk_size = 5
            # Write some frames using write_frame
            for frame_idx in range(chunk_size+1):  # one more for duplicated first/last frame
                atoms = example_atoms.copy()
                atoms.positions += 0.1 * frame_idx
                traj_db.write_frame(
                    run_id="test_run",
                    traj_id=0,
                    chunk_id=chunk_id,
                    attempt_index=attempt_idx,
                    frame_index=frame_idx,
                    atoms=atoms
                )

            traj_db.add_chunk_attempt(
                run_id="test_run",
                traj_id=0,
                chunk_id=chunk_id,
                model_version=0,
                n_frames=5,
                audit_status=AuditStatus.PENDING,
                attempt_index=attempt_idx
            )

            traj_db.update_chunk_audit_status(
                run_id="test_run",
                traj_id=0,
                chunk_id=chunk_id,
                attempt_index=attempt_idx,
                audit_status=AuditStatus.PASSED
            )

        # Get all atoms
        all_atoms = traj_db.get_trajectory_atoms("test_run", 0)
        assert len(all_atoms) == chunk_size * n_chunks + 1 # 3 chunks * 5 frames + initial frame

        assert np.allclose(all_atoms[0].get_positions(), example_atoms.get_positions())
    
    def test_get_latest_chunk_attempt(self, traj_db, example_atoms):
        """Test getting the latest chunk attempt."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add multiple attempts for same chunk
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.FAILED
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=1,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        latest = traj_db.get_latest_chunk_attempt("test_run", 0, 0)

        assert latest is not None
        assert latest['attempt_index'] == 1
        assert latest['model_version'] == 1
        assert latest['audit_status'] == AuditStatus.PENDING

    def test_get_latest_passed_chunk(self, traj_db, example_atoms):
        """Test getting the latest passed chunk."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add chunks and pass some
        for chunk_id in range(5):
            traj_db.add_chunk_attempt(
                run_id="test_run",
                traj_id=0,
                chunk_id=chunk_id,
                model_version=0,
                n_frames=10,
                audit_status=AuditStatus.PENDING
            )

            if chunk_id in [1, 3, 4]:
                traj_db.update_chunk_audit_status(
                    run_id="test_run",
                    traj_id=0,
                    chunk_id=chunk_id,
                    attempt_index=0,
                    audit_status=AuditStatus.PASSED
                )

        latest_passed = traj_db.get_latest_passed_chunk("test_run", 0)

        assert latest_passed is not None
        assert latest_passed['chunk_id'] == 4

    def test_get_latest_chunk_id(self, traj_db, example_atoms):
        """Test getting the latest chunk ID."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add chunks in different order
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=2,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=1,
            model_version=0,
            n_frames=10,
            audit_status=AuditStatus.PENDING
        )

        latest_id = traj_db.get_latest_chunk_id("test_run", 0)

        assert latest_id == 2

    def test_is_trajectory_done(self, traj_db, example_atoms):
        """Test checking if trajectory is done."""
        target_length = 50
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=target_length,
            init_atoms=example_atoms
        )

        # Not done yet
        assert not traj_db.is_trajectory_done("test_run", 0)

        # Add chunks with total frames less than target
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            model_version=0,
            n_frames=20,
            audit_status=AuditStatus.PENDING
        )
        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        assert not traj_db.is_trajectory_done("test_run", 0)

        # Add more chunks to exceed target
        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=1,
            model_version=0,
            n_frames=20,
            audit_status=AuditStatus.PENDING
        )
        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=1,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        traj_db.add_chunk_attempt(
            run_id="test_run",
            traj_id=0,
            chunk_id=2,
            model_version=0,
            n_frames=20,
            audit_status=AuditStatus.PENDING
        )
        traj_db.update_chunk_audit_status(
            run_id="test_run",
            traj_id=0,
            chunk_id=2,
            attempt_index=0,
            audit_status=AuditStatus.PASSED
        )

        assert traj_db.is_trajectory_done("test_run", 0)

    def test_add_training_frame(self, traj_db, example_atoms, labeled_atoms):
        """Test adding a training frame."""
        # First create a trajectory frame
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )
        frame_id = traj_db.write_frame(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            frame_index=0,
            atoms=example_atoms
        )

        traj_db.add_training_frame(
            run_id="test_run",
            trajectory_frame_id=frame_id,
            model_version_sampled_from=5,
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            atoms_labeled=labeled_atoms,
        )

        # Verify by counting
        count = traj_db.count_training_frames("test_run")
        assert count == 1

    def test_add_training_frame_idempotent(self, traj_db, example_atoms, labeled_atoms):
        """Test that adding the same training frame twice returns the same object."""
        # First create a trajectory frame
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )
        frame_id = traj_db.write_frame(
            run_id="test_run",
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            frame_index=0,
            atoms=example_atoms
        )

        traj_db.add_training_frame(
            run_id="test_run",
            trajectory_frame_id=frame_id,
            model_version_sampled_from=5,
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            atoms_labeled=labeled_atoms,
        )

        traj_db.add_training_frame(
            run_id="test_run",
            trajectory_frame_id=frame_id,
            model_version_sampled_from=5,
            traj_id=0,
            chunk_id=0,
            attempt_index=0,
            atoms_labeled=labeled_atoms,
        )

        # Should still only have one frame
        count = traj_db.count_training_frames("test_run")
        assert count == 1

    def test_count_training_frames(self, traj_db, example_atoms, labeled_atoms):
        """Test counting training frames."""
        # Initialize trajectories and create frames
        traj_db.initialize_trajectory("test_run", 0, 100, example_atoms)
        traj_db.initialize_trajectory("test_run", 1, 100, example_atoms)

        frame_id1 = traj_db.write_frame("test_run", 0, 0, 0, 0, example_atoms)
        frame_id2 = traj_db.write_frame("test_run", 0, 0, 1, 0, example_atoms)
        frame_id3 = traj_db.write_frame("test_run", 1, 0, 2, 0, example_atoms)

        count = traj_db.count_training_frames("test_run")
        assert count == 0

        # Add some training frames
        traj_db.add_training_frame("test_run", frame_id1, 0, 0, 0, 0, labeled_atoms)
        traj_db.add_training_frame("test_run", frame_id2, 0, 0, 1, 0, labeled_atoms)
        traj_db.add_training_frame("test_run", frame_id3, 1, 0, 2, 0, labeled_atoms)

        count = traj_db.count_training_frames("test_run")
        assert count == 3

    def test_get_sampled_traj_ids(self, traj_db, example_atoms, labeled_atoms):
        """Test getting sampled trajectory IDs from training frames."""
        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=0,
            target_length=100,
            init_atoms=example_atoms
        )

        traj_db.initialize_trajectory(
            run_id="test_run",
            traj_id=1,
            target_length=100,
            init_atoms=example_atoms
        )

        # Add some frames using write_frame
        atoms1 = example_atoms.copy()
        atoms2 = example_atoms.copy()
        atoms3 = example_atoms.copy()

        frame_id1 = traj_db.write_frame("test_run", 0, 0, 0, 0, atoms1)
        frame_id2 = traj_db.write_frame("test_run", 0, 0, 0, 1, atoms2)
        frame_id3 = traj_db.write_frame("test_run", 1, 0, 0, 0, atoms3)

        # Add training frames
        traj_db.add_training_frame("test_run", frame_id1, 0, 0, 0, 0, labeled_atoms)  # traj_id=0, chunk_id=0, attempt_index=0
        traj_db.add_training_frame("test_run", frame_id2, 0, 0, 0, 0, labeled_atoms)  # traj_id=0, chunk_id=0, attempt_index=0
        traj_db.add_training_frame("test_run", frame_id3, 0, 1, 0, 0, labeled_atoms)  # traj_id=1, chunk_id=0, attempt_index=0

        sampled_ids = traj_db.get_sampled_traj_ids("test_run")

        assert sampled_ids == {0, 1}
    
    def test_count_active_trajs_with_samples(self, traj_db, example_atoms, labeled_atoms):
        """Test counting active trajectories with samples."""
        # Initialize 3 trajectories
        traj_db.initialize_trajectory("test_run", 0, 100, example_atoms)
        traj_db.initialize_trajectory("test_run", 1, 100, example_atoms)
        traj_db.initialize_trajectory("test_run", 2, 100, example_atoms)

        # Add some atoms using write_frame
        atoms0 = Atoms(positions=[[0, 0, 0], [1, 1, 1]], numbers=[1, 1])
        atoms1 = Atoms(positions=[[2, 2, 2], [3, 3, 3]], numbers=[2, 2])

        frame_id0 = traj_db.write_frame("test_run", 0, 0, 0, 0, atoms0)
        frame_id1 = traj_db.write_frame("test_run", 1, 0, 0, 0, atoms1)

        # Initially, no samples
        total_active, with_samples = traj_db.count_active_trajs_with_samples("test_run")
        assert total_active == 3
        assert with_samples == 0

        # Add training frames from trajectories 0 and 1
        traj_db.add_training_frame("test_run", frame_id0, 0, 0, 0, 0, labeled_atoms)  # traj_id=0, chunk_id=0, attempt_index=0
        traj_db.add_training_frame("test_run", frame_id1, 0, 1, 0, 0, labeled_atoms)  # traj_id=1, chunk_id=0, attempt_index=0
        
        total_active, with_samples = traj_db.count_active_trajs_with_samples("test_run")
        assert total_active == 3
        assert with_samples == 2

        # Mark frames for training round 1 so they should no longer count
        marked = traj_db.mark_training_frames_for_round("test_run", training_round=1)
        assert marked == 2

        total_active, with_samples = traj_db.count_active_trajs_with_samples("test_run")
        assert total_active == 3
        assert with_samples == 0

        # Add new training frames (round remains None) for trajectories 0 and 1
        frame_id0_round2 = traj_db.write_frame("test_run", 0, 0, 1, 0, atoms0.copy())
        frame_id1_round2 = traj_db.write_frame("test_run", 1, 0, 1, 0, atoms1.copy())
        traj_db.add_training_frame("test_run", frame_id0_round2, 0, 0, 0, 0, labeled_atoms)
        traj_db.add_training_frame("test_run", frame_id1_round2, 0, 1, 0, 0, labeled_atoms)
        
        total_active, with_samples = traj_db.count_active_trajs_with_samples("test_run")
        assert total_active == 3
        assert with_samples == 2
        
        # Mark trajectory 2 as done by completing target_length frames
        traj_db.add_chunk_attempt("test_run", 2, 0, 0, 100, AuditStatus.PENDING)
        traj_db.update_chunk_audit_status("test_run", 2, 0, 0, AuditStatus.PASSED)
        
        # Now only 2 active trajectories
        total_active, with_samples = traj_db.count_active_trajs_with_samples("test_run")
        assert total_active == 2
        assert with_samples == 2
        
        # Mark trajectory 1 as done
        traj_db.add_chunk_attempt("test_run", 1, 1, 0, 100, AuditStatus.PENDING)
        traj_db.update_chunk_audit_status("test_run", 1, 1, 0, AuditStatus.PASSED)
        
        # Now only 1 active trajectory (trajectory 0)
        total_active, with_samples = traj_db.count_active_trajs_with_samples("test_run")
        assert total_active == 1
        assert with_samples == 1
    
    def test_list_runs(self, traj_db, example_atoms):
        """Test listing all runs in the database."""
        # Create multiple runs
        traj_db.initialize_trajectory("run1", 0, 100, example_atoms)
        traj_db.initialize_trajectory("run1", 1, 100, example_atoms)
        traj_db.initialize_trajectory("run2", 0, 100, example_atoms)
        
        runs = traj_db.list_runs()
        
        # Should have 2 runs
        assert len(runs) == 2
        
        # Check run1
        run1 = next(r for r in runs if r['run_id'] == 'run1')
        assert run1['n_trajectories'] == 2
        assert run1['n_done_trajectories'] == 0
        assert run1['first_created'] is not None
        assert run1['last_updated'] is not None
        
        # Check run2
        run2 = next(r for r in runs if r['run_id'] == 'run2')
        assert run2['n_trajectories'] == 1
        assert run2['n_done_trajectories'] == 0
    
    def test_list_runs_empty(self, traj_db):
        """Test listing runs when database is empty."""
        runs = traj_db.list_runs()
        assert runs == []
    
    def test_list_run_summary(self, traj_db, example_atoms, labeled_atoms):
        """Test getting run summary statistics."""
        run_id = "test_run"
        
        # Create trajectories
        traj_db.initialize_trajectory(run_id, 0, 100, example_atoms)
        traj_db.initialize_trajectory(run_id, 1, 100, example_atoms)
        
        # Add chunks with different statuses
        traj_db.add_chunk_attempt(run_id, 0, 0, 0, 10, AuditStatus.PENDING)
        traj_db.add_chunk_attempt(run_id, 0, 0, 0, 10, AuditStatus.FAILED, attempt_index=1)  # Second attempt
        traj_db.add_chunk_attempt(run_id, 0, 1, 0, 10, AuditStatus.PASSED)
        traj_db.add_chunk_attempt(run_id, 1, 0, 0, 10, AuditStatus.PENDING)
        
        # Create trajectory frames first
        frame_id1 = traj_db.write_frame(run_id, 0, 0, 0, 0, example_atoms)
        frame_id2 = traj_db.write_frame(run_id, 0, 1, 0, 0, example_atoms)
        
        # Add training frames
        traj_db.add_training_frame(run_id, frame_id1, 0, 0, 0, 0, labeled_atoms)  # traj_id=0, chunk_id=0, attempt_index=0
        traj_db.add_training_frame(run_id, frame_id2, 0, 0, 1, 0, labeled_atoms)  # traj_id=0, chunk_id=1, attempt_index=0
        
        # Mark chunk 1 as passed for trajectory 0
        traj_db.update_chunk_audit_status(run_id, 0, 1, 0, AuditStatus.PASSED)
        
        # To mark trajectory as done, we need to pass enough chunks to reach target_length
        # Since target_length is 100 and each chunk has 10 frames, we need 10 passed chunks
        # Let's just check that the trajectory is not done yet (since we only have 1 passed chunk)
        
        summary = traj_db.list_run_summary(run_id)
        
        assert summary is not None
        assert summary['run_id'] == run_id
        assert summary['n_trajectories'] == 2
        assert summary['n_done'] == 0  # Not done yet, only 1 chunk passed
        assert summary['n_active'] == 2
        assert summary['total_chunks'] == 4
        assert summary['total_passed_chunks'] == 1
        assert summary['total_failed_chunks'] == 1
        assert summary['total_pending_chunks'] == 2
        assert summary['total_training_frames'] == 2
        assert summary['first_created'] is not None
        assert summary['last_updated'] is not None
    
    def test_list_run_summary_nonexistent(self, traj_db):
        """Test getting summary for non-existent run."""
        summary = traj_db.list_run_summary("nonexistent")
        assert summary is None
    
    def test_list_trajectory_summary(self, traj_db, example_atoms):
        """Test getting trajectory summary with chunk breakdown."""
        run_id = "test_run"
        traj_id = 0
        
        traj_db.initialize_trajectory(run_id, traj_id, 100, example_atoms)
        
        # Add multiple attempts for chunk 0
        traj_db.add_chunk_attempt(run_id, traj_id, 0, 0, 10, AuditStatus.PENDING)
        traj_db.add_chunk_attempt(run_id, traj_id, 0, 0, 10, AuditStatus.FAILED, attempt_index=1)  # attempt 1
        traj_db.add_chunk_attempt(run_id, traj_id, 0, 0, 10, AuditStatus.PASSED, attempt_index=2)  # attempt 2
        
        # Add chunk 1
        traj_db.add_chunk_attempt(run_id, traj_id, 1, 0, 10, AuditStatus.PENDING)
        
        # Mark chunk 0, attempt 2 as passed
        traj_db.update_chunk_audit_status(run_id, traj_id, 0, 2, AuditStatus.PASSED)
        
        summary = traj_db.list_trajectory_summary(run_id, traj_id)
        
        assert summary is not None
        assert summary['run_id'] == run_id
        assert summary['traj_id'] == traj_id
        assert summary['target_length'] == 100
        assert summary['chunks_completed'] == 1  # chunk 0 passed, so chunks_completed = 0 + 1 = 1
        assert summary['done'] == False  # Not done, only 10 frames (need 100)
        assert summary['n_chunk_attempts'] == 4
        assert summary['n_unique_chunks'] == 2
        
        # Check chunk breakdown
        assert 0 in summary['chunk_breakdown']
        assert 1 in summary['chunk_breakdown']
        
        chunk0 = summary['chunk_breakdown'][0]
        assert chunk0['n_attempts'] == 3
        assert chunk0['latest_status'] == 'PASSED'
        assert chunk0['latest_attempt_index'] == 2
        
        chunk1 = summary['chunk_breakdown'][1]
        assert chunk1['n_attempts'] == 1
        assert chunk1['latest_status'] == 'PENDING'
        assert chunk1['latest_attempt_index'] == 0
        
        # Check status counts
        assert summary['status_counts']['PENDING'] == 2
        assert summary['status_counts']['PASSED'] == 1
        assert summary['status_counts']['FAILED'] == 1
    
    def test_list_trajectory_summary_nonexistent(self, traj_db):
        """Test getting summary for non-existent trajectory."""
        summary = traj_db.list_trajectory_summary("test_run", 999)
        assert summary is None
    
    def test_list_trajectories_in_run(self, traj_db, example_atoms):
        """Test listing all trajectories in a run."""
        run_id = "test_run"
        
        # Create multiple trajectories
        traj_db.initialize_trajectory(run_id, 0, 100, example_atoms)
        traj_db.initialize_trajectory(run_id, 2, 200, example_atoms)  # Skip 1 to test ordering
        traj_db.initialize_trajectory(run_id, 1, 150, example_atoms)
        
        # Add chunk for trajectory 2 with 100 frames (target_length is 200)
        traj_db.add_chunk_attempt(run_id, 2, 0, 0, 100, AuditStatus.PENDING)
        traj_db.update_chunk_audit_status(run_id, 2, 0, 0, AuditStatus.PASSED)
        
        # Add another chunk with 100 frames to reach target_length of 200
        traj_db.add_chunk_attempt(run_id, 2, 1, 0, 100, AuditStatus.PENDING)
        traj_db.update_chunk_audit_status(run_id, 2, 1, 0, AuditStatus.PASSED)
        
        trajectories = traj_db.list_trajectories_in_run(run_id)
        
        # Should be sorted by traj_id
        assert len(trajectories) == 3
        assert trajectories[0]['traj_id'] == 0
        assert trajectories[1]['traj_id'] == 1
        assert trajectories[2]['traj_id'] == 2
        
        # Check trajectory 0
        assert trajectories[0]['target_length'] == 100
        assert trajectories[0]['chunks_completed'] == 0
        assert trajectories[0]['done'] == False
        
        # Check trajectory 2 (done - has 200 frames from 2 chunks of 100 each)
        assert trajectories[2]['target_length'] == 200
        assert trajectories[2]['chunks_completed'] == 2  # chunks 0 and 1 passed
        assert trajectories[2]['done'] == True
        
        # All should have timestamps
        for traj in trajectories:
            assert traj['created_at'] is not None
            assert traj['updated_at'] is not None
    
    def test_list_trajectories_in_run_empty(self, traj_db):
        """Test listing trajectories in non-existent run."""
        trajectories = traj_db.list_trajectories_in_run("nonexistent")
        assert trajectories == []


class TestLabeledTrainingFrames:
    """Tests for writing and reading labeled training frames."""

    def _write_frame(self, traj_db, example_atoms, labeled_atoms, *, run_id="run", traj_id=0, chunk_id=0, attempt_index=0, frame_index=0):
        """Helper: initialize a trajectory, write a raw frame, add the labeled training frame."""
        traj_db.initialize_trajectory(run_id, traj_id, 100, example_atoms)
        frame_id = traj_db.write_frame(run_id, traj_id, chunk_id, attempt_index, frame_index, example_atoms)
        traj_db.add_training_frame(
            run_id=run_id,
            trajectory_frame_id=frame_id,
            model_version_sampled_from=0,
            traj_id=traj_id,
            chunk_id=chunk_id,
            attempt_index=attempt_index,
            atoms_labeled=labeled_atoms,
        )
        return frame_id

    def test_energy_roundtrip(self, traj_db, example_atoms, labeled_atoms):
        self._write_frame(traj_db, example_atoms, labeled_atoms)
        result = traj_db.get_training_frames("run", training_round=0)
        assert len(result) == 1
        assert np.isclose(result[0].get_potential_energy(), labeled_atoms.get_potential_energy())

    def test_forces_roundtrip(self, traj_db, example_atoms, labeled_atoms):
        self._write_frame(traj_db, example_atoms, labeled_atoms)
        result = traj_db.get_training_frames("run", training_round=0)
        assert np.allclose(result[0].get_forces(), labeled_atoms.get_forces())

    def test_filters_by_round(self, traj_db, example_atoms, labeled_atoms):
        """Only frames from the requested round are returned."""
        self._write_frame(traj_db, example_atoms, labeled_atoms)
        assert len(traj_db.get_training_frames("run", training_round=0)) == 1
        assert traj_db.get_training_frames("run", training_round=1) == []

    def test_empty_when_no_frames(self, traj_db):
        assert traj_db.get_training_frames("run", training_round=0) == []

    def test_multiple_frames_same_round(self, traj_db, example_atoms, labeled_atoms):
        """All frames for the same round come back."""
        traj_db.initialize_trajectory("run", 0, 100, example_atoms)
        for frame_index in range(3):
            frame_id = traj_db.write_frame("run", 0, 0, 0, frame_index, example_atoms)
            atoms = example_atoms.copy()
            atoms.calc = SinglePointCalculator(atoms, energy=float(frame_index))
            traj_db.add_training_frame(
                run_id="run",
                trajectory_frame_id=frame_id,
                model_version_sampled_from=0,
                traj_id=0, chunk_id=0, attempt_index=0,
                atoms_labeled=atoms,
            )
        result = traj_db.get_training_frames("run", training_round=0)
        assert len(result) == 3


class TestTrainingLogs:
    """Tests for writing and reading per-round (and per-ensemble-member) training logs."""

    def _log(self, losses: list[float]) -> pd.DataFrame:
        return pd.DataFrame({"epoch": range(len(losses)), "loss": losses})

    def test_default_member_index_is_zero(self, traj_db):
        """Non-ensemble callers that don't pass member_index still work as before."""
        traj_db.write_training_log("run", training_round=0, log=self._log([1.0, 0.5]))
        result = traj_db.get_training_logs("run")
        assert len(result) == 2
        assert (result["member_index"] == 0).all()
        assert list(result["training_round"]) == [0, 0]

    def test_multiple_members_same_round(self, traj_db):
        """Multiple ensemble members can log against the same (run_id, training_round)."""
        traj_db.write_training_log("run", training_round=0, log=self._log([1.0]), member_index=0)
        traj_db.write_training_log("run", training_round=0, log=self._log([1.2]), member_index=1)

        result = traj_db.get_training_logs("run")
        assert len(result) == 2
        assert sorted(result["member_index"]) == [0, 1]
        assert (result["training_round"] == 0).all()

    def test_duplicate_member_index_rejected(self, traj_db):
        """The (run_id, training_round, member_index) constraint still catches true duplicates."""
        traj_db.write_training_log("run", training_round=0, log=self._log([1.0]), member_index=0)
        with pytest.raises(IntegrityError):
            traj_db.write_training_log("run", training_round=0, log=self._log([1.1]), member_index=0)

    def test_filters_by_run_id(self, traj_db):
        traj_db.write_training_log("run-a", training_round=0, log=self._log([1.0]))
        traj_db.write_training_log("run-b", training_round=0, log=self._log([2.0]))
        result = traj_db.get_training_logs("run-a")
        assert len(result) == 1
        assert np.isclose(result["loss"].iloc[0], 1.0)

    def test_empty_when_no_logs(self, traj_db):
        result = traj_db.get_training_logs("run")
        assert result.empty