"""
CLI runner for staged evaluation of sliding-window training strategies on PIANN.

Stage 1: Space-time sliding-window Top-k residual aggregation (`--strategy 1`).
Stages 2 and 3 will be added incrementally after validating Stage 1.

Usage:
    python run_window_strategies.py --strategy 1 --piann-epochs 800 --sr-iterations 200
"""

# Import PySR (juliacall) before PyTorch to avoid Julia/Torch initialization conflicts.
from pysr import PySRRegressor  # noqa: F401

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import sympy as sp
import torch

from pinn_buckley_leverett import (
    PIANN,
    PIANNConfig,
    ReservoirParams,
    SlidingWindowConfig,
    SymbolicConfig,
    WelgeSolution,
    compute_piann_residual_map,
    compute_sliding_window_map,
    evaluate_model,
    evaluate_predictions,
    fit_symbolic_regression,
    get_device,
    inlet_saturation,
    predict_symbolic_frames,
    predict_symbolic_profile,
    save_strategy1_sliding_window_plot,
    set_global_seed,
    solve_upwind_buckley_leverett,
    train_piann_sliding_window,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for staged sliding-window experiments."""
    parser = argparse.ArgumentParser(
        description="Run sliding-window PIANN loss strategies and save diagnostic plots."
    )
    parser.add_argument(
        "--strategy",
        choices=["1"],
        default="1",
        help="Sliding-window strategy stage to execute (currently Stage 1).",
    )
    parser.add_argument(
        "--piann-epochs",
        type=int,
        default=800,
        help="Number of Adam training epochs for PIANN.",
    )
    parser.add_argument(
        "--sr-iterations",
        type=int,
        default=200,
        help="Number of PySR symbolic regression iterations.",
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


def _load_baseline_piann_record(output_dir: Path) -> Dict[str, object]:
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


def run_strategy1(args: argparse.Namespace) -> None:
    """Train, distill, evaluate, and plot Strategy 1 (Top-k sliding window)."""
    params = ReservoirParams()
    s_entry = inlet_saturation(params)
    piann_cfg = PIANNConfig(seed=args.seed, n_epochs=args.piann_epochs)
    win_cfg = SlidingWindowConfig()
    sr_cfg = SymbolicConfig(niterations=args.sr_iterations, random_state=args.seed)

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
    model = PIANN(hidden_dim=piann_cfg.hidden_dim, n_spatial=piann_cfg.n_spatial).to(device)
    train_res = train_piann_sliding_window(model, params, piann_cfg, win_cfg, device)

    _, raw_metrics = evaluate_model(
        train_res.model,
        train_res.name,
        welge,
        x_grid,
        t_frames,
        device,
        s_entry=s_entry,
    )

    # Extract final 2D sliding-window error map on PIANN's native grid for inspection
    t_native = torch.linspace(0.0, 1.0, piann_cfg.n_time, device=device)[:, None]
    dx_native = 1.0 / (piann_cfg.n_spatial - 1)
    dt_native = 1.0 / (piann_cfg.n_time - 1)
    train_res.model.eval()
    with torch.no_grad():
        u_native = train_res.model(t_native, train_res.model.x_grid, s_inlet=s_entry)
        res_map = compute_piann_residual_map(u_native, params, dx_native, dt_native)
        window_map_np = (
            compute_sliding_window_map(
                res_map,
                window_t=win_cfg.window_t,
                window_x=win_cfg.window_x,
            )
            .cpu()
            .numpy()
        )

    sr_res = fit_symbolic_regression(
        train_res.model,
        train_res.name,
        sr_cfg,
        device,
        s_entry=s_entry,
    )
    sym_frames = predict_symbolic_frames(sr_res, x_grid, t_frames)
    sym_metrics = evaluate_predictions(sym_frames, sr_res.name, welge, x_grid, t_frames)
    strategy_snaps = [predict_symbolic_profile(sr_res, x_grid, tv) for tv in t_snapshots]

    baseline_metrics_dict = {
        "name": str(baseline_record["name"]),
        "raw_global_mse": float(baseline_record["raw_global_mse"]),
        "raw_pre_breakthrough_mse": float(baseline_record["raw_pre_breakthrough_mse"]),
        "global_mse": float(baseline_record["global_mse"]),
        "relative_l2_error": float(baseline_record["relative_l2_error"]),
        "pre_breakthrough_mse": float(baseline_record["pre_breakthrough_mse"]),
        "post_breakthrough_mse": float(baseline_record["post_breakthrough_mse"]),
        "distillation_mse": float(baseline_record["distillation_mse"]),
    }
    strategy_metrics_dict = {
        **asdict(sym_metrics),
        "source_pinn_name": sr_res.source_pinn_name,
        "raw_global_mse": raw_metrics.global_mse,
        "raw_pre_breakthrough_mse": raw_metrics.pre_breakthrough_mse,
        "raw_post_breakthrough_mse": raw_metrics.post_breakthrough_mse,
        "raw_relative_l2_error": raw_metrics.relative_l2_error,
        "equation_str": sr_res.equation_str,
        "latex_expr": sr_res.latex_expr,
        "distillation_mse": sr_res.distillation_mse,
        "sr_elapsed_seconds": sr_res.elapsed_seconds,
        "pinn_elapsed_seconds": train_res.elapsed_seconds,
        "final_loss": train_res.final_loss,
    }

    plot_path = args.output_dir / "strategy1_sliding_window.png"
    save_strategy1_sliding_window_plot(
        x_grid=x_grid,
        t_snapshots=t_snapshots,
        welge=welge,
        upwind_at_snapshots=upwind_snaps,
        baseline_snaps=baseline_snaps,
        strategy_snaps=strategy_snaps,
        window_map=window_map_np,
        baseline_metrics=baseline_metrics_dict,
        strategy_metrics=strategy_metrics_dict,
        output_path=plot_path,
    )

    payload = {
        "strategy": "1 - Space-Time Sliding Window (Top-k)",
        "device": f"{device}{gpu_name}",
        "piann_epochs": piann_cfg.n_epochs,
        "sr_iterations": sr_cfg.niterations,
        "window_config": asdict(win_cfg),
        "baseline": baseline_metrics_dict,
        "strategy1": strategy_metrics_dict,
        "window_map_stats": {
            "shape": list(window_map_np.shape),
            "min": float(window_map_np.min()),
            "median": float(np.median(window_map_np)),
            "max": float(window_map_np.max()),
        },
    }
    metrics_path = args.output_dir / "strategy1_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Strategy 1 Summary (vs Baseline PIANN Upwind) ===")
    print(
        f"Baseline  | Raw MSE={baseline_metrics_dict['raw_global_mse']:.6f} | "
        f"Sym MSE={baseline_metrics_dict['global_mse']:.6f} | "
        f"Pre-BT={baseline_metrics_dict['pre_breakthrough_mse']:.6f}"
    )
    print(
        f"Top-k 15% | Raw MSE={raw_metrics.global_mse:.6f} | "
        f"Sym MSE={sym_metrics.global_mse:.6f} | "
        f"Pre-BT={sym_metrics.pre_breakthrough_mse:.6f} | "
        f"Distill={sr_res.distillation_mse:.4e}"
    )
    print(f"Equation: S(x, t) = {sr_res.equation_str}")
    print(f"Saved: {plot_path} & {metrics_path}")


def main() -> None:
    """Dispatch the requested sliding-window strategy."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.strategy == "1":
        run_strategy1(args)


if __name__ == "__main__":
    main()
