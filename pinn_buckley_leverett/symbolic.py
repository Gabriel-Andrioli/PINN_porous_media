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
from scipy.integrate import quad
from scipy.optimize import brentq
import sympy as sp
import torch
import torch.nn as nn

from .config import ReservoirParams, SymbolicConfig
from .models import MultiWindowPIANN, PIANN
from .physics import fractional_flow_np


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


@dataclass(frozen=True)
class NormalizedShockSymbolicResult:
    """Distilled symbolic model with shock width normalized to the 2nd time step."""

    name: str
    equation_str: str
    latex_expr: str
    t_ref: float
    xi_start: float
    xi_end: float
    xi_center: float
    width_coeff: float
    w_ref: float
    frames: List[np.ndarray]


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
    model: PIANN | MultiWindowPIANN,
    n_x: int,
    n_t: int,
    s_entry: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate a trained PIANN or MultiWindowPIANN on a uniform space-time grid in [0, 1]^2.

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
    Distill a trained PINN, PIANN, or MultiWindowPIANN into a closed-form equation.
    """
    from pysr import PySRRegressor

    start_time = time.time()
    if isinstance(pinn_model, (PIANN, MultiWindowPIANN)):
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
        f"({len(y_surface)} points, {sr_config.niterations} iterations, "
        f"selection={sr_config.model_selection}) ==="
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
        model_selection=sr_config.model_selection,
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


def _lambdify_xt(expr: sp.Expr) -> Any:
    """Compile a SymPy (x, t) expression into a NumPy callable."""
    x_sym, t_sym = sp.symbols("x t")
    return sp.lambdify(
        (x_sym, t_sym),
        expr,
        modules=[
            {
                "Min": np.minimum,
                "Max": np.maximum,
                "Heaviside": lambda a, b=0: np.heaviside(a, b),
            },
            "numpy",
        ],
    )


def normalize_symbolic_shock_width(
    equation_str: str,
    x_grid: np.ndarray,
    t_frames: np.ndarray,
    params: ReservoirParams,
    ref_frame_index: int = 1,
) -> NormalizedShockSymbolicResult:
    """
    Normalize the shock-ramp width of a discovered symbolic Buckley-Leverett equation
    using only the symbolic expression itself and global PDE mass conservation
    (strictly zero analytical Welge data).

    For t > t_ref = t_frames[ref_frame_index], the shock branch x-coordinate is
    rescaled by gamma(t) = W(t) / W(t_ref) = t / t_ref around the mass-balanced
    self-similar front xi_center * t while keeping the rarefaction branch unchanged.
    """
    x_sym, t_sym = sp.symbols("x t")
    expr = sp.sympify(equation_str)

    if not isinstance(expr, sp.Min):
        raise ValueError("Expected outer Min(...) in symbolic equation.")

    const_args = [arg for arg in expr.args if not arg.free_symbols]
    var_args = [arg for arg in expr.args if arg.free_symbols]
    if len(const_args) != 1 or len(var_args) != 1:
        raise ValueError("Could not separate outer saturation bound and body expression.")

    s_max = float(const_args[0])
    inner_expr = var_args[0]

    inner_mins = [
        node
        for node in sp.preorder_traversal(inner_expr)
        if isinstance(node, sp.Min)
        and len(node.args) == 2
        and all({x_sym, t_sym}.issubset(a.free_symbols) for a in node.args)
    ]
    if not inner_mins:
        raise ValueError("Expected inner Min(branch_a, branch_b) switching rarefaction/shock.")

    inner_min = inner_mins[0]
    branch_a, branch_b = inner_min.args
    fn_a = _lambdify_xt(branch_a)
    fn_b = _lambdify_xt(branch_b)

    t_scale = 100.0
    if float(fn_a(0.5 * t_scale, t_scale)) <= float(fn_b(0.5 * t_scale, t_scale)):
        b_raref, b_shock, b_raref_fn, b_shock_fn = branch_a, branch_b, fn_a, fn_b
    else:
        b_raref, b_shock, b_raref_fn, b_shock_fn = branch_b, branch_a, fn_b, fn_a

    s_raref_expr = inner_expr.xreplace({inner_min: b_raref})
    s_shock_expr = inner_expr.xreplace({inner_min: b_shock})
    orig_fn = _lambdify_xt(expr)
    s_raref_fn = _lambdify_xt(s_raref_expr)
    s_shock_fn = _lambdify_xt(s_shock_expr)

    xi_start = float(
        brentq(
            lambda xi: float(b_shock_fn(t_scale * xi, t_scale))
            - float(b_raref_fn(t_scale * xi, t_scale)),
            0.5,
            10.0,
        )
    )
    xi_end = float(
        brentq(
            lambda xi: float(s_shock_fn(t_scale * xi, t_scale)) - s_max,
            xi_start,
            20.0,
        )
    )
    width_coeff = xi_end - xi_start
    t_ref = float(t_frames[ref_frame_index])
    w_ref = width_coeff * t_ref

    flux_span = float(
        fractional_flow_np(np.array([1.0]), params)[0]
        - fractional_flow_np(np.array([0.0]), params)[0]
    )
    xi_center = float(
        brentq(
            lambda xm: quad(
                lambda z: 1.0 - float(s_raref_fn(t_scale * z, t_scale)),
                0.0,
                xm,
            )[0]
            - flux_span,
            0.5,
            6.0,
        )
    )

    frames: List[np.ndarray] = []
    for t_val_raw in t_frames:
        t_val = float(t_val_raw)
        if t_val <= t_ref:
            raw = orig_fn(x_grid, np.full_like(x_grid, t_val))
            arr = np.broadcast_to(np.asarray(raw, dtype=float), x_grid.shape).copy()
            frames.append(np.nan_to_num(arr, nan=1.0, posinf=1.0, neginf=0.0))
            continue

        gamma = t_val / t_ref
        x_eff = xi_center * t_val + gamma * (x_grid - xi_center * t_val)
        t_vec = np.full_like(x_grid, t_val)

        with np.errstate(divide="ignore", invalid="ignore"):
            s_raref_vals = np.asarray(s_raref_fn(x_grid, t_vec), dtype=float)
            b_shock_vals = np.asarray(b_shock_fn(x_eff, t_vec), dtype=float)

        valid = (x_eff > 0.0) & np.isfinite(b_shock_vals) & (b_shock_vals > 0.0)
        s_shock_vals = np.zeros_like(x_grid, dtype=float)
        if np.any(valid):
            with np.errstate(divide="ignore", invalid="ignore"):
                s_shock_vals[valid] = np.asarray(
                    s_shock_fn(x_eff[valid], np.full(int(np.sum(valid)), t_val)),
                    dtype=float,
                )

        raw = np.minimum(s_max, np.maximum(s_raref_vals, s_shock_vals))
        frames.append(np.nan_to_num(raw, nan=1.0, posinf=1.0, neginf=0.0))

    x_eff_sym = sp.Symbol("x_eff")
    shock_eff_expr = s_shock_expr.xreplace({x_sym: x_eff_sym})
    norm_eq_str = (
        f"Min({s_max:.6g}, Max({s_raref_expr}, {shock_eff_expr})) "
        f"[x_eff = {xi_center:.4f}*t + Max(1, t/{t_ref:.6f})*(x - {xi_center:.4f}*t)]"
    )

    x_eff_tex_sym = sp.Symbol(r"x_{\mathrm{eff}}")
    shock_eff_tex = sp.latex(s_shock_expr.xreplace({x_sym: x_eff_tex_sym}))
    raref_tex = sp.latex(s_raref_expr)
    norm_latex = (
        rf"\min\!\left({s_max:.5f},\; \max\!\left({raref_tex},\; {shock_eff_tex}\right)\right)"
        rf",\quad x_{{\mathrm{{eff}}}} = {xi_center:.4f}t + \max\!\left(1, \frac{{t}}{{{t_ref:.4f}}}\right)(x - {xi_center:.4f}t)"
    )

    return NormalizedShockSymbolicResult(
        name="Symbolic (PIANN Estratégia Normalizada)",
        equation_str=norm_eq_str,
        latex_expr=norm_latex,
        t_ref=t_ref,
        xi_start=xi_start,
        xi_end=xi_end,
        xi_center=xi_center,
        width_coeff=width_coeff,
        w_ref=w_ref,
        frames=frames,
    )
