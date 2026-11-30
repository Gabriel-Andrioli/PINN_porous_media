"""
Symbolic regression (PySR) distillation of trained PINN saturation fields.

IMPORTANT:
    This module samples only the trained neural network across (x, t) in [0, 1]^2.
    It does NOT import reference.py or use any analytical shock speed/saturation.
"""

from dataclasses import dataclass
import time
from typing import Any, List, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn

from .config import SymbolicConfig
from .models import PIANN


@dataclass
class SymbolicResult:
    """Container holding the distilled symbolic model and its expressions."""

    name: str
    source_pinn_name: str
    regressor: Any
    sympy_expr: sp.Expr
    latex_expr: str
    equation_str: str
    distillation_mse: float
    elapsed_seconds: float


def sample_pinn_surface(
    model: nn.Module,
    n_x: int,
    n_t: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate a trained PINN on a uniform space-time grid in [0, 1]^2.

    Returns:
        Tuple (X_surface, y_surface) with shapes (n_x * n_t, 2) and (n_x * n_t,).
    """
    x_vals = np.linspace(0.0, 1.0, n_x)
    t_vals = np.linspace(0.0, 1.0, n_t)
    x_grid, t_grid = np.meshgrid(x_vals, t_vals)
    x_flat = x_grid.ravel()[:, None]
    t_flat = t_grid.ravel()[:, None]

    x_tensor = torch.tensor(x_flat, dtype=torch.float32, device=device)
    t_tensor = torch.tensor(t_flat, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        s_pred = model(x_tensor, t_tensor).cpu().numpy().ravel()

    x_surface = np.hstack([x_flat, t_flat])
    return x_surface, s_pred


def sample_piann_surface(
    model: PIANN,
    n_x: int,
    n_t: int,
    s_entry: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate a trained PIANN on a uniform space-time grid in [0, 1]^2.

    Returns:
        Tuple (X_surface, y_surface) with shapes (n_x * n_t, 2) and (n_x * n_t,).
    """
    x_vals = np.linspace(0.0, 1.0, n_x)
    t_vals = np.linspace(0.0, 1.0, n_t)
    x_grid, t_grid = np.meshgrid(x_vals, t_vals)

    x_tensor = torch.tensor(x_vals, dtype=torch.float32, device=device)
    t_tensor = torch.tensor(t_vals[:, None], dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        u_pred = model(t_tensor, x_tensor, s_inlet=s_entry).cpu().numpy()

    x_surface = np.hstack([x_grid.ravel()[:, None], t_grid.ravel()[:, None]])
    return x_surface, u_pred.ravel()


def fit_symbolic_regression(
    pinn_model: nn.Module,
    source_name: str,
    sr_config: SymbolicConfig,
    device: torch.device,
    s_entry: float = 0.0,
) -> SymbolicResult:
    """
    Distill a trained PINN or PIANN into an explicit closed-form equation via PySR.
    """
    from pysr import PySRRegressor

    start_time = time.time()
    if isinstance(pinn_model, PIANN):
        x_surface, y_surface = sample_piann_surface(
            pinn_model,
            sr_config.grid_nx,
            sr_config.grid_nt,
            s_entry,
            device,
        )
    else:
        x_surface, y_surface = sample_pinn_surface(
            pinn_model,
            sr_config.grid_nx,
            sr_config.grid_nt,
            device,
        )

    print(
        f"=== Fitting Symbolic Regression for {source_name} "
        f"({len(y_surface)} points, {sr_config.niterations} iterations) ==="
    )

    regressor = PySRRegressor(
        niterations=sr_config.niterations,
        populations=sr_config.populations,
        binary_operators=["+", "*", "-", "/", "min"],
        unary_operators=[
            "exp",
            "tanh",
            "sqrt",
            "inv(x) = one(x) / x",
            "relu(x) = max(zero(x), x)",
            "heaviside(x) = ifelse(x > zero(x), one(x), zero(x))",
        ],
        extra_sympy_mappings={
            "inv": lambda x: 1.0 / x,
            "relu": lambda x: sp.Max(0, x),
            "heaviside": lambda x: sp.Heaviside(x, 0),
            "min": sp.Min,
        },
        nested_constraints={
            "relu": {"relu": 0},
            "heaviside": {"heaviside": 0, "relu": 0, "tanh": 0},
            "tanh": {"tanh": 1},
            "exp": {"exp": 0},
            "sqrt": {"sqrt": 1},
        },
        maxsize=sr_config.maxsize,
        parsimony=sr_config.parsimony,
        verbosity=sr_config.verbosity,
        random_state=sr_config.random_state,
        temp_equation_file=True,
        delete_tempfiles=True,
    )
    regressor.fit(x_surface, y_surface, variable_names=["x", "t"])

    sympy_expr = regressor.sympy()
    latex_expr = sp.latex(sympy_expr)
    equation_str = str(sympy_expr)

    y_distilled = np.nan_to_num(
        regressor.predict(x_surface),
        nan=1.0,
        posinf=1.0,
        neginf=0.0,
    )
    distillation_mse = float(np.mean((y_distilled - y_surface) ** 2))
    elapsed = time.time() - start_time

    print(
        f"Symbolic ({source_name}) finished in {elapsed:.1f}s | "
        f"distillation MSE={distillation_mse:.6e}\n"
        f"  Equation: S(x, t) = {equation_str}\n"
    )

    return SymbolicResult(
        name=f"Symbolic ({source_name})",
        source_pinn_name=source_name,
        regressor=regressor,
        sympy_expr=sympy_expr,
        latex_expr=latex_expr,
        equation_str=equation_str,
        distillation_mse=distillation_mse,
        elapsed_seconds=elapsed,
    )


def predict_symbolic_profile(
    sr_result: SymbolicResult,
    x_grid: np.ndarray,
    t_val: float,
) -> np.ndarray:
    """
    Evaluate the distilled symbolic expression along x_grid at fixed time t_val.
    """
    x_inputs = np.column_stack([x_grid, np.full(len(x_grid), float(t_val))])
    y_pred = sr_result.regressor.predict(x_inputs)
    return np.nan_to_num(y_pred, nan=1.0, posinf=1.0, neginf=0.0).ravel()


def predict_symbolic_frames(
    sr_result: SymbolicResult,
    x_grid: np.ndarray,
    t_frames: np.ndarray,
) -> List[np.ndarray]:
    """
    Evaluate the distilled symbolic expression across all animation frames.
    """
    return [predict_symbolic_profile(sr_result, x_grid, float(tv)) for tv in t_frames]
