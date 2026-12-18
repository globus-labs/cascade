from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ase.calculators.calculator import Calculator

if TYPE_CHECKING:
    from ase import Atoms
    from ase.optimize.optimize import Dynamics
    from cascade.model import Trajectory
    from cascade.learning.base import BaseLearnableForcefield
    from concurrent.futures import Executor
    from typing import Callable
    from cascade.model import (
        AdvanceSpec,
        AuditResult,
        TrainingFrame,
        Chunk
    )
    import pandas as pd
    import pathlib
    from proxystore.store import Store
    from cascade.learning.finetuning import MultiHeadConfig, ReplaySampler

@dataclass
class CascadeAgentConfig:
    """Base configuration for all cascade agents"""
    run_id: str
    """Run ID"""
    db_url: str
    """Database URL"""


@dataclass
class DatabaseConfig(CascadeAgentConfig):
    """Configuration for DummyDatabase agent"""
    trajectories: list[Trajectory]
    chunk_size: int
    retrain_len: int


@dataclass
class DynamicsRunnerConfig(CascadeAgentConfig):
    """Configuration for DynamicsEngine agent"""
    atoms: Atoms
    """Initial configuration for dynamics"""
    traj_id: int
    """Trajectory ID"""
    chunk_size: int
    """how many steps to run at a time before audit"""
    n_steps: int
    """Total number of steps to run"""
    run_dir: str
    """For MD logging"""
    executor: Executor
    """Where tasks get run"""
    advance_dynamics_task: Callable[[AdvanceSpec], None]
    """Task to run dynamics"""
    learner: BaseLearnableForcefield
    """Learner to be used for dynamics"""
    weights: list[bytes]
    """Initial weights for dynamics, one entry per ensemble member"""
    dyn_cls: type[Dynamics]
    """ASE dynamics integrator"""
    dyn_kws: dict[str, object] | None
    """Passed to dynamics constructor"""
    run_kws: dict[str, object] | None
    """Passed to dynamics.run"""
    device: str = 'cpu'
    """Device to run learner for dynamics"""
    model_version: int = 0  # todo: I am not so sure this belongs here
    uq_hook: Callable[[Atoms], tuple[dict, dict]] | None = None
    """Optional hook called on each frame to compute UQ from an ensemble calculator's results"""
    uq_kws: dict[str, object] = field(default_factory=dict)
    """Keyword arguments passed to uq_hook"""
    gpu_flush_interval: int = 10
    """How often advance_dynamics releases PyTorch's CUDA caching allocator"""
    max_audit_retries: int | None = None
    """Max consecutive audit failures a single chunk may accumulate before the
    trajectory is marked FAILED. None (default) means retry indefinitely"""
    uq_field: str = 'uq_force_std_max'
    """atoms.info key checked against the early-stop threshold each step"""
    early_stop_enabled: bool = False
    """If True, pull the Auditor's current threshold for this trajectory before each
    chunk and stop dynamics the first step whose atoms.info[uq_field] crosses it,
    instead of always running the full chunk_size steps"""
    catch_crashes: bool = True
    """If True (default), advance_dynamics also catches a hard crash (e.g. LinAlgError
    from the NPT barostat) and treats it like a controlled early stop. If False, only
    the UQ-threshold stop is caught; a hard crash fails the trajectory as before this
    feature existed -- set False to test whether early_stop_enabled alone prevents a
    crash, without this safety net masking the result."""


@dataclass
class AuditorConfig(CascadeAgentConfig):
    """Configuration for DummyAuditor agent"""
    audit_task: Callable[[Chunk], AuditResult]
    """Function to audit a chunk"""
    audit_kws: dict
    """Keyword arguments to audit_task"""
    executor: Executor
    """Where to run audit task"""
    error_fn: Callable[[Atoms, Atoms], float]
    """(predicted_atoms, labeled_atoms) -> observed error, recorded for frames the audit labeled"""
    uq_field: str = 'uq_force_std_max'
    """atoms.info key holding the UQ scalar recorded for frames the audit labeled"""
    random_fail_rate: float = 0.0
    """If > 0, the Auditor wraps audit_task so a PASSED result is randomly downgraded
    to FAILED at this frequency, independent of audit_task's own pass/fail logic"""


@dataclass
class SamplerConfig(CascadeAgentConfig):
    """Configuration for Sampler agent"""
    n_frames: int
    """How many frames to sample given a trajectory chunk"""
    executor: Executor
    """Where to run sample_task"""
    sample_task: Callable[..., list[TrainingFrame]]
    """Method that returns unlabled training frames given a trajectory chunk"""
    burn_in_model_versions: int = 0
    """Chunks with model_version below this count use burn_in_n_frames instead of n_frames"""
    burn_in_n_frames: int | None = None
    """Frames to sample per chunk while model_version < burn_in_model_versions (falls back to n_frames if unset)"""


@dataclass
class LabelerConfig(CascadeAgentConfig):
    """Configuration for Labeler agent"""
    executor: Executor
    """Where to run label_task"""
    calc_factory: Callable[..., Calculator]
    """Create the calculator to use for labeling"""
    label_task: Callable[[TrainingFrame, Callable[..., Calculator]], TrainingFrame]
    """Adds labels to training frames"""
    error_fn: Callable[[Atoms, Atoms], float]
    """(predicted_atoms, labeled_atoms) -> observed error, recorded for Controller calibration"""
    uq_field: str = 'uq_force_std_max'
    """atoms.info key holding the UQ scalar recorded at sample time"""


@dataclass
class ControllerConfig(CascadeAgentConfig):
    """Configuration for Controller agent"""
    target_ferr: float
    """Target observed error (Eq. 1/3 of the proxima paper)"""
    history_length: int = 8
    """Max number of observations pulled per calibration window"""
    burn_in_model_versions: int = 0
    """Ignore calibration observations sampled below this model version"""
    per_trajectory_threshold: bool = False
    """If set, calibrate each trajectory's alpha/threshold independently
    instead of pooling all trajectories into one shared threshold"""

@dataclass
class TrainerConfig(CascadeAgentConfig):
    """Configuration for Trainer agent"""
    weights: list[bytes]
    """Current weights for each ensemble member"""
    training_task: Callable[..., tuple[bytes, pd.DataFrame]]
    """Returns trained model weights"""
    training_args: list | tuple
    """passed to training_task"""
    training_kws: dict
    """Passed to training_task"""
    learner: BaseLearnableForcefield
    executor: Executor
    """Where to run training_task"""
    bootstrap_fraction: float = 1.0
    """Fraction of available training frames to resample (with replacement) per ensemble member"""
    replay: MultiHeadConfig | None = None
    """Multi-head replay config (see cascade.learning.finetuning.MultiHeadConfig), passed through
    to learner.train to prevent catastrophic forgetting. Only meaningful for learners whose train()
    accepts a `replay` kwarg (currently MACEInterface)."""
    replay_sampler: ReplaySampler | None = None
    """If set, each training round replaces `replay.original_dataset` with a fresh sample from this
    sampler, so only the sampled frames are sent to the training tasks."""
    min_interatomic_distance: float = 0.5
    """Training frames with a labeled-atoms minimum interatomic distance below this (Angstrom) are
    dropped before training -- guards against training on unphysical/collided sampled structures"""
    max_training_retries: int = 1
    """If a member's training run diverges (non-finite validation loss), retry it with a fresh
    bootstrap draw up to this many times before giving up and keeping its previous weights"""


@dataclass
class DatabaseMonitorConfig(CascadeAgentConfig):
    """Configuration for DatabaseMonitor agent"""
    retrain_len: int
    """How many labeled frames to trigger retraining"""
    retrain_fraction: float = 0.5
    """What fraction of trajectories with labeled frames to retrain"""
    weights_store: Store | None = None
    """If set, each new model version is put in this store once and the dynamics runners receive a
    proxy, so dynamics tasks carry a small reference instead of a full copy of the weights"""
    model_dir: pathlib.Path | None = None
    """If set, each new model version's ensemble members are written to ``model_dir/v{N}/member{i}.pt``
    (N matches model_version), so every model version can be evaluated later"""