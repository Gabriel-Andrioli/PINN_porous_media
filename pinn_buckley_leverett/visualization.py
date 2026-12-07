"""
Evaluation metrics and visualization generators (PNG charts, NPZ frames, and GIF).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from .config import ReservoirParams
from .models import MultiWindowPIANN, PIANN
from .physics import compute_co2_volume_and_pressure_drop
from .reference import WelgeSolution
from .trainers import TrainingResult

_MODEL_STYLES: Dict[str, Tuple[str, str, float]] = {
    "Vanilla PINN": ("#d62728", "--", 1.8),
    "Symbolic (Vanilla PINN)": ("#d62728", "--", 1.8),
    "PINN Baseline (Vanilla)": ("#d62728", "--", 1.8),
    "Symbolic (PINN Baseline)": ("#d62728", "--", 1.8),
    "PIANN (Upwind)": ("#ff7f0e", "--", 2.0),
    "Symbolic (PIANN (Upwind))": ("#ff7f0e", "--", 2.0),
    "PIANN Baseline (Upwind)": ("#ff7f0e", "--", 2.0),
    "Symbolic (PIANN Baseline)": ("#ff7f0e", "--", 2.0),
    "Estratégia": ("#c2185b", "--", 2.1),
    "Symbolic (Estratégia)": ("#c2185b", "--", 2.1),
    "PIANN Estratégia (Multi-Window)": ("#c2185b", "--", 2.1),
    "Symbolic (PIANN Estratégia)": ("#c2185b", "--", 2.1),
    "Symbolic (PIANN Estratégia Normalizada)": ("#6a1b9a", "--", 2.2),
}


@dataclass(frozen=True)
class EvaluationMetrics:
    """Quantitative error metrics of a model against the Welge reference solution."""

    name: str
    global_mse: float
    relative_l2_error: float
    pre_breakthrough_mse: float
    post_breakthrough_mse: float


def evaluate_predictions(
    predictions: Sequence[np.ndarray],
    name: str,
    welge: WelgeSolution,
    x_grid: np.ndarray,
    t_frames: np.ndarray,
) -> EvaluationMetrics:
    """
    Compute error metrics for precomputed saturation frames against Welge.
    """
    analytic_frames: List[np.ndarray] = []
    frame_mses: List[float] = []
    pre_bt_mses: List[float] = []
    post_bt_mses: List[float] = []

    for pred, t_val in zip(predictions, t_frames):
        t_scalar = float(t_val)
        analytic = welge.evaluate(x_grid, t_scalar)
        analytic_frames.append(analytic)

        if t_scalar > 1.0e-6:
            mse = float(np.mean((pred - analytic) ** 2))
            frame_mses.append(mse)
            if t_scalar <= welge.breakthrough_time_norm:
                pre_bt_mses.append(mse)
            else:
                post_bt_mses.append(mse)

    pred_matrix = np.asarray(predictions)
    anal_matrix = np.asarray(analytic_frames)
    rel_l2 = float(
        np.linalg.norm(pred_matrix - anal_matrix)
        / (np.linalg.norm(anal_matrix) + 1.0e-12)
    )

    return EvaluationMetrics(
        name=name,
        global_mse=float(np.mean(frame_mses)),
        relative_l2_error=rel_l2,
        pre_breakthrough_mse=float(np.mean(pre_bt_mses)) if pre_bt_mses else 0.0,
        post_breakthrough_mse=float(np.mean(post_bt_mses)) if post_bt_mses else 0.0,
    )


def evaluate_model(
    model: nn.Module,
    name: str,
    welge: WelgeSolution,
    x_grid: np.ndarray,
    t_frames: np.ndarray,
    device: torch.device,
    s_entry: float = 0.0,
) -> Tuple[List[np.ndarray], EvaluationMetrics]:
    """
    Evaluate a PyTorch PINN or PIANN over (x_grid x t_frames) and compute metrics.
    """
    model.eval()
    predictions: List[np.ndarray] = []

    if isinstance(model, (PIANN, MultiWindowPIANN)):
        x_tensor = torch.tensor(x_grid, dtype=torch.float32, device=device)
        t_tensor = torch.tensor(t_frames[:, None], dtype=torch.float32, device=device)
        with torch.no_grad():
            pred_matrix = model(t_tensor, x_tensor, s_inlet=s_entry).cpu().numpy()
        predictions = [pred_matrix[j].copy() for j in range(len(t_frames))]
    else:
        x_tensor = torch.tensor(x_grid[:, None], dtype=torch.float32, device=device)
        n_x = len(x_grid)
        for t_val in t_frames:
            t_tensor = torch.full((n_x, 1), float(t_val), dtype=torch.float32, device=device)
            with torch.no_grad():
                pred = model(x_tensor, t_tensor).cpu().numpy().ravel()
            predictions.append(pred)

    metrics = evaluate_predictions(predictions, name, welge, x_grid, t_frames)
    return predictions, metrics


def save_loss_comparison_plot(
    results: Sequence[TrainingResult],
    output_path: Path,
) -> None:
    """Save semilog training-loss curves comparing the PINN approaches."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for res in results:
        color, _, lw = _MODEL_STYLES.get(res.name, ("#d62728", "-", 1.6))
        ax.semilogy(
            res.loss_history,
            color=color,
            lw=lw,
            label=f"{res.name} ({res.elapsed_seconds:.1f}s)",
        )

    ax.set_xlabel("Iteration (Adam epoch / L-BFGS step)")
    ax.set_ylabel("Total Loss (log)")
    ax.set_title("Comparação de Loss de Treinamento — Buckley-Leverett")
    ax.grid(True, alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_profile_snapshots_plot(
    x_grid: np.ndarray,
    t_snapshots: Sequence[float],
    welge: WelgeSolution,
    upwind_at_snapshots: Sequence[np.ndarray],
    predictions_at_snapshots: Dict[str, Sequence[np.ndarray]],
    output_path: Path,
) -> None:
    """
    Save side-by-side spatial saturation profiles at key physical time snapshots.
    """
    n_panels = len(t_snapshots)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4.2), sharey=True)
    if n_panels == 1:
        axes = [axes]

    for idx, (ax, t_val) in enumerate(zip(axes, t_snapshots)):
        analytic = welge.evaluate(x_grid, t_val)
        ax.plot(x_grid, analytic, "b-", lw=2.2, label="Analítico (Welge)")
        ax.plot(x_grid, upwind_at_snapshots[idx], "g-.", lw=1.6, label="Upwind (FVM)")

        for model_name, preds in predictions_at_snapshots.items():
            color, ls, lw = _MODEL_STYLES.get(model_name, ("#333333", "--", 1.8))
            ax.plot(x_grid, preds[idx], color=color, linestyle=ls, lw=lw, label=model_name)

        regime = "pré-breakthrough" if t_val <= welge.breakthrough_time_norm else "pós-breakthrough"
        ax.set_title(f"t = {t_val:.2f} ({regime})")
        ax.set_xlabel("x")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.05, 1.15)
        ax.grid(True, alpha=0.4)
        if idx == 0:
            ax.set_ylabel("S(x, t)")
            ax.legend(fontsize=8)

    fig.suptitle(
        "Buckley-Leverett: Regressão Simbólica (Vanilla PINN vs PIANN) vs Analítico"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_co2_and_pressure_plot(
    x_grid: np.ndarray,
    t_frames: np.ndarray,
    welge: WelgeSolution,
    model_predictions: Dict[str, List[np.ndarray]],
    params: ReservoirParams,
    output_path: Path,
) -> None:
    """
    Save macroscopic CO2 stored volume [cm^3] and pressure drop [kPa] comparison.
    """
    v_anal, dp_anal = [], []
    for t_val in t_frames:
        s_prof = welge.evaluate(x_grid, float(t_val))
        v_co2, dp = compute_co2_volume_and_pressure_drop(x_grid, s_prof, params)
        v_anal.append(v_co2)
        dp_anal.append(dp)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(t_frames, v_anal, "b-", lw=2.2, label="Analítico (Welge)")
    ax2.plot(t_frames, dp_anal, "b-", lw=2.2, label="Analítico (Welge)")

    for model_name, frames in model_predictions.items():
        v_mod, dp_mod = [], []
        for s_pred in frames:
            v_co2, dp = compute_co2_volume_and_pressure_drop(x_grid, s_pred, params)
            v_mod.append(v_co2)
            dp_mod.append(dp)
        color, ls, lw = _MODEL_STYLES.get(model_name, ("#333333", "--", 1.8))
        ax1.plot(t_frames, v_mod, color=color, linestyle=ls, lw=lw, label=model_name)
        ax2.plot(t_frames, dp_mod, color=color, linestyle=ls, lw=lw, label=model_name)

    t_bt = welge.breakthrough_time_norm
    ax1.axvline(t_bt, color="k", ls=":", label=f"Breakthrough (t={t_bt:.3f})")
    ax2.axvline(t_bt, color="k", ls=":", label=f"Breakthrough (t={t_bt:.3f})")

    ax1.set_xlabel("t [-]")
    ax1.set_ylabel("V_CO2 [cm³]")
    ax1.set_title("Volume de CO₂ Armazenado (Regressão Simbólica)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("t [-]")
    ax2.set_ylabel("ΔP [kPa]")
    ax2.set_title("Queda de Pressão (ΔP) (Regressão Simbólica)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_comparison_gif(
    x_grid: np.ndarray,
    t_frames: np.ndarray,
    analytic_frames: Sequence[np.ndarray],
    upwind_frames: Sequence[np.ndarray],
    model_predictions: Dict[str, List[np.ndarray]],
    output_path: Path,
    fps: int = 5,
) -> None:
    """
    Render and save an animated GIF comparing Welge, Upwind, and distilled models.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    line_anal, = ax.plot([], [], "b-", lw=2.2, label="Analítico (Welge)")
    line_upw, = ax.plot([], [], "g-.", lw=1.7, label="Upwind (FVM)")

    model_lines = {}
    for model_name in model_predictions:
        color, ls, lw = _MODEL_STYLES.get(model_name, ("#333333", "--", 1.8))
        line, = ax.plot([], [], color=color, linestyle=ls, lw=lw, label=model_name)
        model_lines[model_name] = line

    time_text = ax.text(0.02, 0.93, "", transform=ax.transAxes, fontsize=11)
    ax.set_xlim(float(x_grid[0]), float(x_grid[-1]))
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("x")
    ax.set_ylabel("S(x, t)")
    ax.set_title("Buckley-Leverett: Regressão Simbólica vs Analítico (Welge)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.4)

    def update(frame_idx: int):
        line_anal.set_data(x_grid, analytic_frames[frame_idx])
        line_upw.set_data(x_grid, upwind_frames[frame_idx])
        for model_name, line in model_lines.items():
            line.set_data(x_grid, model_predictions[model_name][frame_idx])
        time_text.set_text(f"t = {t_frames[frame_idx]:.3f}")
        return [line_anal, line_upw, *model_lines.values(), time_text]

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(t_frames),
        interval=int(round(1000 / fps)),
        blit=True,
    )
    ani.save(str(output_path), writer="pillow", fps=fps)
    plt.close(fig)


def save_simulation_frames(
    output_path: Path,
    x_grid: np.ndarray,
    t_frames: np.ndarray,
    analytic_frames: Sequence[np.ndarray],
    upwind_frames: Sequence[np.ndarray],
    symbolic_predictions: Dict[str, List[np.ndarray]],
    extra_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """
    Save precomputed frame arrays to NPZ for interactive playback in notebooks/figures.ipynb.
    """
    model_names = np.asarray(list(symbolic_predictions.keys()), dtype=str)
    model_frames = np.asarray(
        [symbolic_predictions[name] for name in symbolic_predictions],
        dtype=np.float32,
    )
    arrays: Dict[str, np.ndarray] = {
        "x_grid": np.asarray(x_grid, dtype=np.float32),
        "t_frames": np.asarray(t_frames, dtype=np.float32),
        "analytic_frames": np.asarray(analytic_frames, dtype=np.float32),
        "upwind_frames": np.asarray(upwind_frames, dtype=np.float32),
        "model_names": model_names,
        "model_frames": model_frames,
    }
    if extra_arrays:
        arrays.update(extra_arrays)
    np.savez_compressed(output_path, **arrays)


def _plot_strategy_snapshots(
    fig: plt.Figure,
    gs_top,
    x_grid: np.ndarray,
    t_snapshots: Sequence[float],
    welge: WelgeSolution,
    upwind_at_snapshots: Sequence[np.ndarray],
    baseline_snaps: Sequence[np.ndarray],
    strategy_snaps: Sequence[np.ndarray],
    strategy_label: str,
    strategy_color: str,
) -> None:
    """Plot top-row saturation snapshot comparisons for a staged strategy figure."""
    for idx, t_val in enumerate(t_snapshots):
        ax = fig.add_subplot(gs_top[0, idx])
        analytic = welge.evaluate(x_grid, t_val)
        ax.plot(x_grid, analytic, "b-", lw=2.2, label="Analítico (Welge)")
        ax.plot(x_grid, upwind_at_snapshots[idx], "g-.", lw=1.6, label="Upwind (FVM)")
        ax.plot(
            x_grid,
            baseline_snaps[idx],
            color="#ff7f0e",
            linestyle="--",
            lw=2.0,
            label="Symbolic (PIANN Baseline)",
        )
        ax.plot(
            x_grid,
            strategy_snaps[idx],
            color=strategy_color,
            linestyle="--",
            lw=2.1,
            label=strategy_label,
        )
        regime = "pré-BT" if t_val <= welge.breakthrough_time_norm else "pós-BT"
        ax.set_title(f"t = {t_val:.2f} ({regime})")
        ax.set_xlabel("x")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.05, 1.15)
        ax.grid(True, alpha=0.35)
        if idx == 0:
            ax.set_ylabel("S(x, t)")
            ax.legend(fontsize=8)


def _plot_metric_comparison_bars(
    ax_bar: plt.Axes,
    baseline_metrics: Dict[str, float],
    strategy_metrics: Dict[str, float],
    strategy_label: str,
    strategy_color: str,
    title: str,
) -> None:
    """Plot bottom-right grouped symbolic MSE bar comparison against Baseline."""
    metric_keys = [
        ("global_mse", "Global MSE"),
        ("pre_breakthrough_mse", "Pre-BT MSE"),
        ("post_breakthrough_mse", "Post-BT MSE"),
        ("distillation_mse", "Distill MSE"),
    ]
    labels = [label for _, label in metric_keys]
    base_vals = [float(baseline_metrics[key]) for key, _ in metric_keys]
    strat_vals = [float(strategy_metrics[key]) for key, _ in metric_keys]

    x_pos = np.arange(len(labels))
    width = 0.36
    bars_base = ax_bar.bar(
        x_pos - width / 2,
        base_vals,
        width,
        color="#ff7f0e",
        alpha=0.88,
        label="Symbolic (PIANN Baseline)",
    )
    bars_strat = ax_bar.bar(
        x_pos + width / 2,
        strat_vals,
        width,
        color=strategy_color,
        alpha=0.88,
        label=strategy_label,
    )

    for bar in [*bars_base, *bars_strat]:
        height = bar.get_height()
        ax_bar.annotate(
            f"{height:.5f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels)
    ax_bar.set_ylabel("Erro Simbólico (MSE)")
    ax_bar.set_title(title)
    ax_bar.grid(True, axis="y", alpha=0.35)
    ax_bar.legend(fontsize=8.5)


def _plot_window_convergence_axis(
    ax_loss: plt.Axes,
    loss_history: Sequence[float],
    window_bounds: Sequence[float],
    stage_epochs_used: Sequence[int],
) -> None:
    """Draw the multi-window decoupled CN residual convergence curve on an axis."""
    epochs_axis = np.arange(1, len(loss_history) + 1)
    ax_loss.semilogy(
        epochs_axis,
        loss_history,
        color="#c2185b",
        lw=1.7,
        label="Resíduo CN por janela",
    )

    cursor = 0
    y_top = float(max(loss_history)) * 0.70
    for idx, n_ep in enumerate(stage_epochs_used):
        t_a = window_bounds[idx]
        t_b = window_bounds[idx + 1]
        if idx > 0:
            ax_loss.axvline(cursor, color="#555555", linestyle=":", lw=1.2)
        ax_loss.text(
            cursor + n_ep * 0.5,
            y_top,
            f"[{t_a:.2f},{t_b:.2f}]",
            ha="center",
            va="top",
            fontsize=7.5,
            color="#333333",
        )
        cursor += n_ep

    ax_loss.set_xlabel("Época Adam (acumulada entre janelas)")
    ax_loss.set_ylabel("Residual MSE (log)")
    ax_loss.set_title("Convergência por Janela Desacoplada (Multi-Window)")
    ax_loss.grid(True, alpha=0.35)
    ax_loss.legend(loc="lower left", fontsize=8.5)


def save_window_convergence_plot(
    loss_history: Sequence[float],
    window_bounds: Sequence[float],
    stage_epochs_used: Sequence[int],
    output_path: Path,
) -> None:
    """Save standalone multi-window decoupled convergence chart."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    _plot_window_convergence_axis(ax, loss_history, window_bounds, stage_epochs_used)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_strategy_plot(
    x_grid: np.ndarray,
    t_snapshots: Sequence[float],
    welge: WelgeSolution,
    upwind_at_snapshots: Sequence[np.ndarray],
    baseline_snaps: Sequence[np.ndarray],
    strategy_snaps: Sequence[np.ndarray],
    loss_history: Sequence[float],
    window_bounds: Sequence[float],
    stage_epochs_used: Sequence[int],
    baseline_metrics: Dict[str, float],
    strategy_metrics: Dict[str, float],
    output_path: Path,
) -> None:
    """
    Save diagnostic figure for the Multi-Window Time-Marching strategy showing ONLY
    the distilled Symbolic Regression predictions, window training curve, and symbolic metrics.
    """
    fig = plt.figure(figsize=(15.5, 8.6))
    gs_top = fig.add_gridspec(1, 3, top=0.90, bottom=0.54, left=0.06, right=0.97, wspace=0.18)
    gs_bot = fig.add_gridspec(1, 2, top=0.42, bottom=0.08, left=0.06, right=0.97, wspace=0.34)

    _plot_strategy_snapshots(
        fig,
        gs_top,
        x_grid,
        t_snapshots,
        welge,
        upwind_at_snapshots,
        baseline_snaps,
        strategy_snaps,
        strategy_label="Symbolic (Estratégia)",
        strategy_color="#c2185b",
    )

    ax_loss = fig.add_subplot(gs_bot[0, 0])
    _plot_window_convergence_axis(ax_loss, loss_history, window_bounds, stage_epochs_used)

    ax_bar = fig.add_subplot(gs_bot[0, 1])
    _plot_metric_comparison_bars(
        ax_bar,
        baseline_metrics,
        strategy_metrics,
        strategy_label="Symbolic (Estratégia)",
        strategy_color="#c2185b",
        title="Comparação Simbólica: Baseline vs Estratégia",
    )

    fig.suptitle(
        "Estratégia (Regressão Simbólica) — Multi-Window Time-Marching Desacoplado",
        fontsize=13,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
