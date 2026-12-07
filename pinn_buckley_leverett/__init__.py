"""
Modular Buckley-Leverett PINN / PIANN + Symbolic Regression package.

Trains Vanilla PINN, upwind Attention-GRU PIANN, and the Multi-Window Time-Marching
strategy without analytical leakage, distilling each into closed-form symbolic formulas.
"""

from .config import (
    PIANNConfig,
    ReservoirParams,
    SymbolicConfig,
    TimeMarchingConfig,
    TrainingConfig,
    get_device,
    set_global_seed,
)
from .losses import (
    compute_crank_nicolson_flux,
    compute_piann_cn_residual_map,
    compute_piann_residual_loss,
    compute_piann_residual_map,
)
from .models import MultiWindowPIANN, PIANN, VanillaPINN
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
    NormalizedShockSymbolicResult,
    SymbolicResult,
    fit_symbolic_regression,
    normalize_symbolic_shock_width,
    predict_symbolic_frames,
    predict_symbolic_profile,
    sample_piann_surface,
)
from .trainers import (
    TrainingResult,
    train_piann,
    train_piann_time_marching,
    train_vanilla_pinn,
)
from .visualization import (
    EvaluationMetrics,
    evaluate_model,
    evaluate_predictions,
    save_co2_and_pressure_plot,
    save_comparison_gif,
    save_loss_comparison_plot,
    save_profile_snapshots_plot,
    save_simulation_frames,
    save_strategy_plot,
    save_window_convergence_plot,
)

__all__ = [
    "ReservoirParams",
    "TrainingConfig",
    "PIANNConfig",
    "TimeMarchingConfig",
    "SymbolicConfig",
    "get_device",
    "set_global_seed",
    "VanillaPINN",
    "PIANN",
    "MultiWindowPIANN",
    "compute_piann_residual_map",
    "compute_crank_nicolson_flux",
    "compute_piann_cn_residual_map",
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
    "NormalizedShockSymbolicResult",
    "fit_symbolic_regression",
    "normalize_symbolic_shock_width",
    "predict_symbolic_profile",
    "predict_symbolic_frames",
    "sample_piann_surface",
    "TrainingResult",
    "train_vanilla_pinn",
    "train_piann",
    "train_piann_time_marching",
    "EvaluationMetrics",
    "evaluate_model",
    "evaluate_predictions",
    "save_loss_comparison_plot",
    "save_profile_snapshots_plot",
    "save_co2_and_pressure_plot",
    "save_comparison_gif",
    "save_simulation_frames",
    "save_strategy_plot",
    "save_window_convergence_plot",
]
