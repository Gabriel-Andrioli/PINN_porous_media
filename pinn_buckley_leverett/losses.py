"""
Loss terms for the Buckley-Leverett Vanilla PINN.

All loss terms rely strictly on the strong-form PDE, constitutive
fractional-flow curve, and initial/boundary conditions.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ReservoirParams
from .physics import fractional_flow_derivative_torch, fractional_flow_torch


def compute_pde_derivatives(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute prediction u(x, t) and its partial derivatives u_t, u_x, u_xx.
    """
    x_req = x.clone().detach().requires_grad_(True)
    t_req = t.clone().detach().requires_grad_(True)

    u = model(x_req, t_req)
    ones = torch.ones_like(u)

    u_t = torch.autograd.grad(u, t_req, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x_req, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_req, ones, create_graph=True)[0]
    return u, u_t, u_x, u_xx


def compute_strong_pde_loss(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    params: ReservoirParams,
    viscosity: float,
) -> torch.Tensor:
    """
    Standard strong-form Buckley-Leverett PDE residual MSE (for Vanilla PINN).
    """
    u, u_t, u_x, u_xx = compute_pde_derivatives(model, x, t)
    dfw_dS = fractional_flow_derivative_torch(u, params)
    residual = u_t + dfw_dS * u_x - viscosity * u_xx
    return torch.mean(residual ** 2)


def compute_ic_bc_losses(
    model: nn.Module,
    x_ic: torch.Tensor,
    t_ic: torch.Tensor,
    x_bc: torch.Tensor,
    t_bc: torch.Tensor,
    s_entry: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute initial condition S(x, 0) = 1 and inlet boundary S(0, t) = S_E losses.
    """
    loss_ic = torch.mean((model(x_ic, t_ic) - 1.0) ** 2)
    loss_bc = torch.mean((model(x_bc, t_bc) - s_entry) ** 2)
    return loss_ic, loss_bc


def compute_piann_residual_map(
    u_grid: torch.Tensor,
    params: ReservoirParams,
    dx: float,
    dt: float,
) -> torch.Tensor:
    """
    Compute the 2D upwind conservative PDE residual tensor of shape (n_t - 1, n_x - 1).

    Since df_w/dS >= 0 on [0, 1], characteristics propagate strictly left-to-right,
    relying purely on f_w(S) without any analytical shock information.
    """
    fw = fractional_flow_torch(u_grid, params)
    du_dt = (u_grid[1:, 1:] - u_grid[:-1, 1:]) / dt
    df_dx = (fw[1:, 1:] - fw[1:, :-1]) / dx
    return du_dt + df_dx


def compute_piann_residual_loss(
    u_grid: torch.Tensor,
    params: ReservoirParams,
    dx: float,
    dt: float,
) -> torch.Tensor:
    """Compute global upwind finite-difference PDE residual MSE for PIANN."""
    residual_map = compute_piann_residual_map(u_grid, params, dx, dt)
    return torch.mean(residual_map ** 2)


def compute_sliding_window_map(
    residual_map: torch.Tensor,
    window_t: int = 5,
    window_x: int = 5,
) -> torch.Tensor:
    """
    Aggregate squared PDE residuals over a sliding space-time window via 2D average pooling.
    """
    sq_map = (residual_map ** 2).unsqueeze(0).unsqueeze(0)
    pooled = F.avg_pool2d(sq_map, kernel_size=(window_t, window_x), stride=1)
    return pooled.squeeze(0).squeeze(0)


def compute_piann_sliding_window_loss(
    u_grid: torch.Tensor,
    params: ReservoirParams,
    dx: float,
    dt: float,
    window_t: int = 5,
    window_x: int = 5,
    top_k_fraction: float = 0.15,
    window_weight: float = 1.0,
) -> torch.Tensor:
    """
    Compute global residual MSE augmented with the worst Top-k sliding windows.
    """
    residual_map = compute_piann_residual_map(u_grid, params, dx, dt)
    global_mse = torch.mean(residual_map ** 2)
    window_map = compute_sliding_window_map(residual_map, window_t=window_t, window_x=window_x)
    k = max(1, int(top_k_fraction * window_map.numel()))
    topk_mse = torch.topk(window_map.reshape(-1), k=k).values.mean()
    return global_mse + window_weight * topk_mse
