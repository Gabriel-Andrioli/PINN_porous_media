"""
Configuration dataclasses and execution environment helpers.

Defines physical reservoir parameters for the CO2-brine Buckley-Leverett
displacement problem and training hyperparameters for both the Vanilla PINN
and the PIANN (GRU + Attention) architectures.
"""

from dataclasses import dataclass
import math
import random
from typing import Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class ReservoirParams:
    """
    Physical properties of the porous medium and fluid pair (CO2 / brine).

    Attributes:
        mu_g: Supercritical CO2 (displacing gas) viscosity [Pa.s].
        mu_w: Brine (displaced wetting phase) viscosity [Pa.s].
        phi: Rock porosity [-].
        k: Absolute permeability [m^2].
        L: Core plug length [m].
        D: Core plug diameter [m].
        n_g: Corey exponent for gas relative permeability [-].
        n_w: Corey exponent for brine relative permeability [-].
        S_wc: Connate water saturation [-].
        c_krg: Gas relative permeability endpoint coefficient [-].
        c_krw: Brine relative permeability endpoint coefficient [-].
        Q_t: Total volumetric injection rate [m^3/s].
        f_w_in: Injected brine fractional flow at x = 0 [-].
    """

    mu_g: float = 6.15e-5
    mu_w: float = 7.16e-4
    phi: float = 0.156
    k: float = 5.23e-14
    L: float = 0.609
    D: float = 0.0715
    n_g: float = 1.60
    n_w: float = 4.31
    S_wc: float = 0.237
    c_krg: float = 1.00
    c_krw: float = 1.00
    Q_t: float = 6.67e-8
    f_w_in: float = 0.0

    @property
    def mobility_ratio(self) -> float:
        """End-point mobility ratio M = (mu_w / mu_g) * (c_krg / c_krw)."""
        return (self.mu_w / self.mu_g) * (self.c_krg / self.c_krw)

    @property
    def cross_section_area(self) -> float:
        """Circular cross-sectional area of the core sample [m^2]."""
        return 0.25 * math.pi * (self.D ** 2)

    @property
    def total_velocity(self) -> float:
        """Darcy total superficial velocity u_t = Q_t / A_sec [m/s]."""
        return self.Q_t / self.cross_section_area


@dataclass
class TrainingConfig:
    """
    Hyperparameters controlling network architecture and optimization.
    """

    seed: int = 42
    layers: Tuple[int, ...] = (2, 64, 64, 64, 64, 1)

    # First-order (Adam) optimization
    n_epochs: int = 3000
    lr: float = 1.0e-3
    lr_min: float = 5.0e-5
    grad_clip_norm: float = 1.0

    # Sample counts per iteration
    n_collocation: int = 2400
    n_initial: int = 300
    n_boundary: int = 300

    # Artificial diffusion regularization in the strong-form PDE
    viscosity: float = 5.0e-4

    # Loss weights
    w_pde: float = 1.0
    w_ic: float = 20.0
    w_bc: float = 20.0

    # Second-order (L-BFGS) refinement
    lbfgs_max_iter: int = 200
    lbfgs_lr: float = 0.1
    lbfgs_history_size: int = 50

    log_interval: int = 500


@dataclass
class PIANNConfig:
    """
    Hyperparameters for the upwind Attention-GRU PIANN solver on a discrete grid.
    """

    seed: int = 42
    n_spatial: int = 65
    n_time: int = 101
    hidden_dim: int = 48

    # Adam optimization + cosine schedule
    n_epochs: int = 800
    lr: float = 3.0e-3
    lr_min: float = 1.0e-4
    grad_clip_norm: float = 1.0

    log_interval: int = 200


@dataclass
class TimeMarchingConfig:
    """
    Hyperparameters for the decoupled warm-started Multi-Window Time-Marching strategy.
    """

    n_spatial: int = 81
    n_time_per_window: int = 51
    hidden_dim: int = 48
    window_bounds: Tuple[float, ...] = (0.0, 0.12, 0.25, 0.45, 0.70, 1.00)
    window_epochs: Tuple[int, ...] = (600, 450, 400, 250, 250)
    lr_initial: float = 3.0e-3
    lr_warmstart: float = 2.0e-3
    lr_min: float = 1.0e-4
    early_stop_loss: float = 5.0e-4
    early_stop_min_epochs: int = 150
    grad_clip_norm: float = 1.0


@dataclass
class SymbolicConfig:
    """
    Hyperparameters for PySR symbolic regression distillation of trained PINNs.
    """

    grid_nx: int = 65
    grid_nt: int = 65
    niterations: int = 200
    populations: int = 24
    maxsize: int = 30
    parsimony: float = 1.0e-4
    model_selection: str = "best"
    verbosity: int = 0
    random_state: int = 42


def set_global_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA GPU when available and enable cuDNN autotuning."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return device
