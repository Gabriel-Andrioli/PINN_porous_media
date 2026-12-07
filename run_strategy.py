"""
CLI runner for the decoupled Multi-Window Time-Marching strategy + PySR symbolic
regression distillation on Buckley-Leverett (reporting ONLY the symbolic result).

Usage:
    python run_strategy.py --sr-iterations 250
"""

# Import PySR (juliacall) before PyTorch to avoid Julia/Torch initialization conflicts.
from pysr import PySRRegressor  # noqa: F401

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import sympy as sp
import torch

from pinn_buckley_leverett import (
    ReservoirParams,
    SymbolicConfig,
    TimeMarchingConfig,
    WelgeSolution,
    evaluate_predictions,
    fit_symbolic_regression,
    get_device,
    inlet_saturation,
    normalize_symbolic_shock_width,
    predict_symbolic_frames,
    predict_symbolic_profile,
    save_strategy_plot,
    save_window_convergence_plot,
    set_global_seed,
    solve_upwind_buckley_leverett,
    train_piann_time_marching,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the Multi-Window Time-Marching experiment."""
    parser = argparse.ArgumentParser(
        description=(
            "Train the Multi-Window Time-Marching PIANN, distill via gradient-weighted "
            "PySR, and evaluate ONLY the symbolic equation."
        )
    )
    parser.add_argument(
        "--sr-iterations",
        type=int,
        default=300,
        help="Number of PySR evolutionary iterations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing baseline metrics_summary.json and output plots.",
    )
    return parser.parse_args()


def _load_baseline_piann_record(output_dir: Path) -> Dict[str, Any]:
    """Load the saved Symbolic (PIANN (Upwind)) entry from metrics_summary.json."""
    summary_path = output_dir / "metrics_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Baseline metrics not found at {summary_path}. Run run_experiments.py first."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for entry in summary.get("models", []):
        if entry.get("name") == "Symbolic (PIANN (Upwind))":
            return entry
    raise KeyError("Expected 'Symbolic (PIANN (Upwind))' entry inside metrics_summary.json.")


def _evaluate_equation_str(
    equation_str: str,
    x_grid: np.ndarray,
    t_snapshots: List[float],
) -> List[np.ndarray]:
    """Evaluate a saved SymPy equation string on x_grid across time snapshots."""
    x_sym, t_sym = sp.symbols("x t")
    expr = sp.sympify(equation_str)
    func = sp.lambdify(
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
    profiles: List[np.ndarray] = []
    for t_val in t_snapshots:
        raw = func(x_grid, np.full_like(x_grid, float(t_val)))
        arr = np.broadcast_to(np.asarray(raw, dtype=float), x_grid.shape).copy()
        profiles.append(np.nan_to_num(arr, nan=1.0, posinf=1.0, neginf=0.0))
    return profiles


def main() -> None:
    """Train Multi-Window Time-Marching, distill symbolically, and export results."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    params = ReservoirParams()
    s_entry = inlet_saturation(params)
    tm_cfg = TimeMarchingConfig()
    sr_cfg = SymbolicConfig(
        grid_nx=65,
        grid_nt=65,
        niterations=args.sr_iterations,
        populations=36,
        maxsize=32,
        parsimony=1.0e-4,
        model_selection="accuracy",
        random_state=args.seed,
    )

    device = get_device()
    gpu_name = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"Using device: {device}{gpu_name}")

    baseline_record = _load_baseline_piann_record(args.output_dir)
    welge = WelgeSolution(params)

    x_grid = np.linspace(0.0, 1.0, 150)
    t_frames = np.linspace(0.0, 1.0, 60)
    t_snapshots = [0.10, 0.20, 0.50]
    upwind_snaps = solve_upwind_buckley_leverett(x_grid, np.asarray(t_snapshots), params)
    baseline_snaps = _evaluate_equation_str(
        str(baseline_record["equation_str"]),
        x_grid,
        t_snapshots,
    )

    set_global_seed(args.seed)
    train_res = train_piann_time_marching(params, tm_cfg, device)

    sr_res = fit_symbolic_regression(
        train_res.model,
        train_res.name,
        sr_cfg,
        device,
        s_entry=s_entry,
    )

    sym_frames = predict_symbolic_frames(sr_res, x_grid, t_frames)
    sym_metrics = evaluate_predictions(sym_frames, sr_res.name, welge, x_grid, t_frames)
    norm_res = normalize_symbolic_shock_width(
        sr_res.equation_str,
        x_grid,
        t_frames,
        params,
        ref_frame_index=1,
    )
    norm_metrics = evaluate_predictions(norm_res.frames, norm_res.name, welge, x_grid, t_frames)
    strategy_snaps = [predict_symbolic_profile(sr_res, x_grid, tv) for tv in t_snapshots]

    baseline_metrics = {
        "name": str(baseline_record["name"]),
        "global_mse": float(baseline_record["global_mse"]),
        "relative_l2_error": float(baseline_record["relative_l2_error"]),
        "pre_breakthrough_mse": float(baseline_record["pre_breakthrough_mse"]),
        "post_breakthrough_mse": float(baseline_record["post_breakthrough_mse"]),
        "distillation_mse": float(baseline_record["distillation_mse"]),
    }
    strategy_metrics = {
        **asdict(sym_metrics),
        "equation_str": sr_res.equation_str,
        "latex_expr": sr_res.latex_expr,
        "distillation_mse": sr_res.distillation_mse,
        "sr_elapsed_seconds": sr_res.elapsed_seconds,
        "training_elapsed_seconds": train_res.elapsed_seconds,
    }
    norm_strategy_metrics = {
        **asdict(norm_metrics),
        "equation_str": norm_res.equation_str,
        "latex_expr": norm_res.latex_expr,
        "t_ref": norm_res.t_ref,
        "xi_start": norm_res.xi_start,
        "xi_end": norm_res.xi_end,
        "xi_center": norm_res.xi_center,
        "width_coeff": norm_res.width_coeff,
        "w_ref": norm_res.w_ref,
        "ref_frame_index": 1,
    }

    plot_path = args.output_dir / "strategy_time_marching.png"
    stage_epochs = train_res.stage_epochs_used or list(tm_cfg.window_epochs)
    save_strategy_plot(
        x_grid=x_grid,
        t_snapshots=t_snapshots,
        welge=welge,
        upwind_at_snapshots=upwind_snaps,
        baseline_snaps=baseline_snaps,
        strategy_snaps=strategy_snaps,
        loss_history=train_res.loss_history,
        window_bounds=tm_cfg.window_bounds,
        stage_epochs_used=stage_epochs,
        baseline_metrics=baseline_metrics,
        strategy_metrics=strategy_metrics,
        output_path=plot_path,
    )
    save_window_convergence_plot(
        loss_history=train_res.loss_history,
        window_bounds=tm_cfg.window_bounds,
        stage_epochs_used=stage_epochs,
        output_path=args.output_dir / "strategy_window_convergence.png",
    )

    payload = {
        "strategy": "Estratégia — Multi-Window Time-Marching Desacoplado (Regressão Simbólica)",
        "device": f"{device}{gpu_name}",
        "sr_iterations": sr_cfg.niterations,
        "time_marching_config": {
            "n_spatial": tm_cfg.n_spatial,
            "n_time_per_window": tm_cfg.n_time_per_window,
            "window_bounds": list(tm_cfg.window_bounds),
            "window_epochs": list(tm_cfg.window_epochs),
            "stage_epochs_used": train_res.stage_epochs_used,
        },
        "symbolic_config": {
            "grid_nx": sr_cfg.grid_nx,
            "grid_nt": sr_cfg.grid_nt,
            "model_selection": sr_cfg.model_selection,
            "maxsize": sr_cfg.maxsize,
            "parsimony": sr_cfg.parsimony,
        },
        "baseline": baseline_metrics,
        "strategy_symbolic": strategy_metrics,
        "strategy_symbolic_normalized": norm_strategy_metrics,
    }
    metrics_path = args.output_dir / "strategy_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Resultado Simbólico: Baseline vs Estratégia ===")
    print(
        f"Symbolic (PIANN Baseline) | Global MSE={baseline_metrics['global_mse']:.6f} | "
        f"Rel L2={baseline_metrics['relative_l2_error']:.4f} | "
        f"Pre-BT={baseline_metrics['pre_breakthrough_mse']:.6f} | "
        f"Distill={baseline_metrics['distillation_mse']:.4e}"
    )
    print(
        f"{strategy_metrics['name']:<25} | Global MSE={strategy_metrics['global_mse']:.6f} | "
        f"Rel L2={strategy_metrics['relative_l2_error']:.4f} | "
        f"Pre-BT={strategy_metrics['pre_breakthrough_mse']:.6f} | "
        f"Distill={strategy_metrics['distillation_mse']:.4e}"
    )
    print(f"Equation: S(x, t) = {sr_res.equation_str}")
    print(f"Saved: {plot_path} & {metrics_path}")


if __name__ == "__main__":
    main()
