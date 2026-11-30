"""
Modular Buckley-Leverett PINN / PIANN + Symbolic Regression package.

Trains Vanilla PINN and upwind Attention-GRU PIANN without analytical leakage
and distills each into closed-form symbolic formulas.
"""

from .config import (
    PIANNConfig,
    ReservoirParams,
    SymbolicConfig,
    TrainingConfig,
    get_device,
    set_global_seed,
)
from .losses import compute_piann_residual_loss
from .models import PIANN, VanillaPINN
from .physics import (
    compute_co2_volume_and_pressure_drop,
    fractional_flow_derivative_np,
    fractional_flow_derivative_torch,
    fractional_flow_np,
    fractional_flow_torch,
    inlet_saturation,
)
from .reference import WelgeSolution, solve_upwind_buckley_leverett
from .symbolic import (
    SymbolicResult,
    fit_symbolic_regression,
    predict_symbolic_frames,
    predict_symbolic_profile,
    sample_piann_surface,
)
from .trainers import TrainingResult, train_piann, train_vanilla_pinn
from .visualization import (
    EvaluationMetrics,
    evaluate_model,
    evaluate_predictions,
    save_co2_and_pressure_plot,
    save_comparison_gif,
    save_loss_comparison_plot,
    save_profile_snapshots_plot,
    save_simulation_frames,
)

__all__ = [
    "ReservoirParams",
    "TrainingConfig",
    "PIANNConfig",
    "SymbolicConfig",
    "get_device",
    "set_global_seed",
    "VanillaPINN",
    "PIANN",
    "compute_piann_residual_loss",
    "fractional_flow_np",
    "fractional_flow_derivative_np",
    "fractional_flow_torch",
    "fractional_flow_derivative_torch",
    "inlet_saturation",
    "compute_co2_volume_and_pressure_drop",
    "WelgeSolution",
    "solve_upwind_buckley_leverett",
    "SymbolicResult",
    "fit_symbolic_regression",
    "predict_symbolic_profile",
    "predict_symbolic_frames",
    "sample_piann_surface",
    "TrainingResult",
    "train_vanilla_pinn",
    "train_piann",
    "EvaluationMetrics",
    "evaluate_model",
    "evaluate_predictions",
    "save_loss_comparison_plot",
    "save_profile_snapshots_plot",
    "save_co2_and_pressure_plot",
    "save_comparison_gif",
    "save_simulation_frames",
]
