"""
Training pipeline for the Buckley-Leverett Vanilla PINN.

Uses only the strong-form PDE residual and initial/boundary conditions,
with Adam followed by L-BFGS refinement.
"""

from dataclasses import dataclass
import time
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from .config import (
    PIANNConfig,
    ReservoirParams,
    TimeMarchingConfig,
    TrainingConfig,
)
from .losses import (
    compute_ic_bc_losses,
    compute_piann_cn_residual_map,
    compute_piann_residual_loss,
    compute_strong_pde_loss,
)
from .models import MultiWindowPIANN, PIANN
from .physics import inlet_saturation


@dataclass
class TrainingResult:
    """Container holding a trained PINN/PIANN model and its optimization history."""

    name: str
    model: nn.Module
    loss_history: List[float]
    elapsed_seconds: float
    final_loss: float
    stage_epochs_used: Optional[List[int]] = None


def train_vanilla_pinn(
    model: nn.Module,
    params: ReservoirParams,
    config: TrainingConfig,
    device: torch.device,
) -> TrainingResult:
    """
    Train a standard PINN using strong-form PDE + IC + BC (Adam + L-BFGS).
    """
    start_time = time.time()
    s_entry = inlet_saturation(params)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.n_epochs,
        eta_min=config.lr_min,
    )
    loss_history: List[float] = []

    print("=== Training Vanilla PINN (strong PDE + IC + BC) ===")
    for epoch in range(config.n_epochs):
        optimizer.zero_grad()

        x_pde = torch.rand(config.n_collocation, 1, device=device)
        t_pde = torch.rand(config.n_collocation, 1, device=device)
        x_ic = torch.rand(config.n_initial, 1, device=device)
        t_ic = torch.zeros(config.n_initial, 1, device=device)
        x_bc = torch.zeros(config.n_boundary, 1, device=device)
        t_bc = torch.rand(config.n_boundary, 1, device=device)

        loss_pde = compute_strong_pde_loss(model, x_pde, t_pde, params, config.viscosity)
        loss_ic, loss_bc = compute_ic_bc_losses(model, x_ic, t_ic, x_bc, t_bc, s_entry)

        total_loss = config.w_pde * loss_pde + config.w_ic * loss_ic + config.w_bc * loss_bc
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
        optimizer.step()
        scheduler.step()

        loss_history.append(float(total_loss.item()))
        if (epoch + 1) % config.log_interval == 0:
            print(
                f"Epoch [{epoch + 1}/{config.n_epochs}]  "
                f"loss={total_loss.item():.6f}  "
                f"pde={loss_pde.item():.6f}  "
                f"ic={loss_ic.item():.6f}  "
                f"bc={loss_bc.item():.6f}"
            )

    # Second-stage L-BFGS refinement on a fixed collocation set
    x_lbfgs = torch.rand(4000, 1, device=device)
    t_lbfgs = torch.rand(4000, 1, device=device)
    x_ic_l = torch.rand(400, 1, device=device)
    t_ic_l = torch.zeros(400, 1, device=device)
    x_bc_l = torch.zeros(400, 1, device=device)
    t_bc_l = torch.rand(400, 1, device=device)

    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=config.lbfgs_lr,
        max_iter=config.lbfgs_max_iter,
        history_size=config.lbfgs_history_size,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer_lbfgs.zero_grad()
        lp = compute_strong_pde_loss(model, x_lbfgs, t_lbfgs, params, config.viscosity)
        li, lb = compute_ic_bc_losses(model, x_ic_l, t_ic_l, x_bc_l, t_bc_l, s_entry)
        total = config.w_pde * lp + config.w_ic * li + config.w_bc * lb
        total.backward()
        loss_history.append(float(total.item()))
        return total

    optimizer_lbfgs.step(closure)
    elapsed = time.time() - start_time
    print(f"Vanilla PINN finished in {elapsed:.1f}s | final loss={loss_history[-1]:.6f}\n")

    return TrainingResult(
        name="Vanilla PINN",
        model=model,
        loss_history=loss_history,
        elapsed_seconds=elapsed,
        final_loss=loss_history[-1],
    )


def _run_piann_loop(
    model: PIANN,
    model_name: str,
    params: ReservoirParams,
    config: PIANNConfig,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, float, float], torch.Tensor],
) -> TrainingResult:
    """Shared Adam + CosineAnnealingLR optimization loop for discrete-grid PIANNs."""
    start_time = time.time()
    if model.n_spatial != config.n_spatial:
        raise ValueError(
            f"PIANN model n_spatial ({model.n_spatial}) != config.n_spatial ({config.n_spatial})."
        )

    s_entry = inlet_saturation(params)
    x_grid = model.x_grid
    t_grid = torch.linspace(0.0, 1.0, config.n_time, device=device)[:, None]
    dx = 1.0 / (config.n_spatial - 1)
    dt = 1.0 / (config.n_time - 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.n_epochs,
        eta_min=config.lr_min,
    )
    loss_history: List[float] = []

    print(
        f"=== Training {model_name} "
        f"(grid {config.n_time}x{config.n_spatial}, {config.n_epochs} epochs) ==="
    )
    for epoch in range(config.n_epochs):
        optimizer.zero_grad()

        u_grid = model(t_grid, x_grid, s_inlet=s_entry)
        loss = loss_fn(u_grid, dx, dt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
        optimizer.step()
        scheduler.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if (epoch + 1) % config.log_interval == 0:
            print(f"Epoch [{epoch + 1}/{config.n_epochs}]  loss={loss_val:.6f}")

    elapsed = time.time() - start_time
    print(f"{model_name} finished in {elapsed:.1f}s | final loss={loss_history[-1]:.6f}\n")

    return TrainingResult(
        name=model_name,
        model=model,
        loss_history=loss_history,
        elapsed_seconds=elapsed,
        final_loss=loss_history[-1],
    )


def train_piann(
    model: PIANN,
    params: ReservoirParams,
    config: PIANNConfig,
    device: torch.device,
) -> TrainingResult:
    """
    Train an Attention-GRU PIANN using global upwind finite-difference PDE residuals.
    """
    return _run_piann_loop(
        model=model,
        model_name="PIANN (Upwind)",
        params=params,
        config=config,
        device=device,
        loss_fn=lambda u_grid, dx, dt: compute_piann_residual_loss(u_grid, params, dx, dt),
    )


def train_piann_time_marching(
    params: ReservoirParams,
    tm_config: TimeMarchingConfig,
    device: torch.device,
) -> TrainingResult:
    """
    Train the decoupled Multi-Window Time-Marching PIANN with chained hard ICs,
    warm-starting across windows, and Crank-Nicolson upwind residuals.
    """
    start_time = time.time()
    n_windows = len(tm_config.window_bounds) - 1
    if len(tm_config.window_epochs) != n_windows:
        raise ValueError("window_epochs length must equal len(window_bounds) - 1.")

    s_entry = inlet_saturation(params)
    dx = 1.0 / (tm_config.n_spatial - 1)
    tau_grid = torch.linspace(0.0, 1.0, tm_config.n_time_per_window, device=device)[:, None]

    ic_curr = torch.ones(tm_config.n_spatial, device=device)
    ic_curr[0] = s_entry

    trained_windows: List[PIANN] = []
    ic_profiles: List[torch.Tensor] = []
    loss_history: List[float] = []
    stage_epochs_used: List[int] = []
    prev_state: Optional[Dict[str, torch.Tensor]] = None

    print(
        f"=== Training Estratégia Multi-Window Time-Marching "
        f"(n_x={tm_config.n_spatial}, windows={tm_config.window_bounds}) ==="
    )
    for k in range(n_windows):
        t_a = tm_config.window_bounds[k]
        t_b = tm_config.window_bounds[k + 1]
        n_ep_budget = tm_config.window_epochs[k]
        dt = (t_b - t_a) / (tm_config.n_time_per_window - 1)

        win_model = PIANN(
            hidden_dim=tm_config.hidden_dim,
            n_spatial=tm_config.n_spatial,
        ).to(device)
        if prev_state is not None:
            win_model.load_state_dict(prev_state)

        lr = tm_config.lr_initial if k == 0 else tm_config.lr_warmstart
        optimizer = torch.optim.Adam(win_model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=n_ep_budget,
            eta_min=tm_config.lr_min,
        )

        win_start = time.time()
        epochs_ran = 0
        for ep in range(n_ep_budget):
            optimizer.zero_grad()
            u_grid = win_model.forward_with_ic(tau_grid, ic_curr, s_inlet=s_entry)
            res_map = compute_piann_cn_residual_map(u_grid, params, dx, dt)
            loss = torch.mean(res_map ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(win_model.parameters(), tm_config.grad_clip_norm)
            optimizer.step()
            scheduler.step()

            loss_val = float(loss.item())
            loss_history.append(loss_val)
            epochs_ran = ep + 1
            if (
                loss_val < tm_config.early_stop_loss
                and epochs_ran >= tm_config.early_stop_min_epochs
            ):
                break

        win_model.eval()
        with torch.no_grad():
            u_end = win_model.forward_with_ic(tau_grid[-1:], ic_curr, s_inlet=s_entry)[0].detach()

        print(
            f"Janela {k + 1}/{n_windows} [{t_a:.2f}, {t_b:.2f}]  "
            f"ep={epochs_ran}/{n_ep_budget}  dt={dt:.4f}  "
            f"loss={loss_history[-1]:.6f}  ({time.time() - win_start:.1f}s)"
        )

        trained_windows.append(win_model)
        ic_profiles.append(ic_curr.clone())
        stage_epochs_used.append(epochs_ran)
        prev_state = {key: val.detach().clone() for key, val in win_model.state_dict().items()}
        ic_curr = u_end

    stitched_model = MultiWindowPIANN(
        window_bounds=tm_config.window_bounds,
        windows=trained_windows,
        ic_profiles=torch.stack(ic_profiles, dim=0),
    ).to(device)

    elapsed = time.time() - start_time
    print(f"Estratégia finished in {elapsed:.1f}s | final window loss={loss_history[-1]:.6f}\n")

    return TrainingResult(
        name="Estratégia",
        model=stitched_model,
        loss_history=loss_history,
        elapsed_seconds=elapsed,
        final_loss=loss_history[-1],
        stage_epochs_used=stage_epochs_used,
    )
