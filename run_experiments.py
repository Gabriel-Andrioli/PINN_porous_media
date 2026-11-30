"""
CLI entry point to train Vanilla PINN and PIANN (GRU + Attention), distill each
via PySR Symbolic Regression (with Heaviside support), evaluate the symbolic
equations against Welge, and save artifacts directly to outputs/.

Usage:
    python run_experiments.py --epochs 3000 --piann-epochs 800 --sr-iterations 150
"""

# Import PySR (juliacall) before PyTorch to avoid Julia/Torch initialization conflicts.
from pysr import PySRRegressor  # noqa: F401

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from pinn_buckley_leverett import (
    EvaluationMetrics,
    PIANN,
    PIANNConfig,
    ReservoirParams,
    SymbolicConfig,
    SymbolicResult,
    TrainingConfig,
    TrainingResult,
    VanillaPINN,
    WelgeSolution,
    evaluate_model,
    evaluate_predictions,
    fit_symbolic_regression,
    get_device,
    inlet_saturation,
    predict_symbolic_frames,
    predict_symbolic_profile,
    save_co2_and_pressure_plot,
    save_comparison_gif,
    save_loss_comparison_plot,
    save_profile_snapshots_plot,
    save_simulation_frames,
    set_global_seed,
    solve_upwind_buckley_leverett,
    train_piann,
    train_vanilla_pinn,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the PINN/PIANN + Symbolic Regression pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Train Vanilla PINN and Attention-GRU PIANN, distill via PySR "
            "(with Heaviside), and evaluate the symbolic equations on Buckley-Leverett."
        )
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3000,
        help="Number of Adam training epochs for the Vanilla PINN.",
    )
    parser.add_argument(
        "--piann-epochs",
        type=int,
        default=800,
        help="Number of Adam training epochs for each PIANN variant.",
    )
    parser.add_argument(
        "--sr-iterations",
        type=int,
        default=200,
        help="Number of PySR evolutionary iterations.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["vanilla", "piann"],
        default=["vanilla", "piann"],
        help="Models to train, distill, and compare.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where plots, GIF, NPZ frames, and metrics JSON are saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--gif-fps",
        type=int,
        default=5,
        help="Playback speed (frames per second) for the comparison GIF.",
    )
    return parser.parse_args()


def print_summary_table(
    rows: List[Tuple[EvaluationMetrics, EvaluationMetrics, TrainingResult, SymbolicResult]],
) -> None:
    """Print a formatted quantitative summary table for all distilled models."""
    header = (
        f"{'Symbolic Model':<28} | {'Raw MSE':>9} | {'Sym MSE':>9} | "
        f"{'Rel L2':>8} | {'Pre-BT MSE':>10} | {'Distill MSE':>11} | {'Time [s]':>8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for raw_metrics, sym_metrics, pinn_res, sr_res in rows:
        total_time = pinn_res.elapsed_seconds + sr_res.elapsed_seconds
        print(
            f"{sym_metrics.name:<28} | {raw_metrics.global_mse:9.6f} | "
            f"{sym_metrics.global_mse:9.6f} | {sym_metrics.relative_l2_error:8.4f} | "
            f"{sym_metrics.pre_breakthrough_mse:10.6f} | "
            f"{sr_res.distillation_mse:11.4e} | {total_time:8.1f}"
        )
    print("=" * len(header))
    for _, _, _, sr_res in rows:
        print(f"  {sr_res.name}: S(x, t) = {sr_res.equation_str}")
    print()


def _train_single_model(
    model_key: str,
    params: ReservoirParams,
    vanilla_cfg: TrainingConfig,
    piann_epochs: int,
    seed: int,
    device: torch.device,
) -> TrainingResult:
    """Instantiate and train one neural solver according to its CLI identifier."""
    set_global_seed(seed)
    if model_key == "vanilla":
        model = VanillaPINN(vanilla_cfg.layers).to(device)
        return train_vanilla_pinn(model, params, vanilla_cfg, device)

    piann_cfg = PIANNConfig(seed=seed, n_epochs=piann_epochs)
    model = PIANN(hidden_dim=piann_cfg.hidden_dim, n_spatial=piann_cfg.n_spatial).to(device)
    return train_piann(model, params, piann_cfg, device)


def main() -> None:
    """Run PINN/PIANN training, PySR distillation, evaluation, and export."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    params = ReservoirParams()
    s_entry = inlet_saturation(params)
    vanilla_cfg = TrainingConfig(seed=args.seed, n_epochs=args.epochs)
    sr_config = SymbolicConfig(niterations=args.sr_iterations, random_state=args.seed)

    device = get_device()
    gpu_name = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"Using device: {device}{gpu_name}")

    # Reference Welge & Upwind solutions (strictly for post-training evaluation)
    welge = WelgeSolution(params)
    print(
        f"Reference Welge stats (validation only): "
        f"M={params.mobility_ratio:.4f} | S*={welge.s_shock:.4f} | "
        f"sigma={welge.shock_speed:.4f} | t_bt={welge.breakthrough_time_norm:.3f}"
    )

    x_grid = np.linspace(0.0, 1.0, 150)
    t_frames = np.linspace(0.0, 1.0, 60)
    t_snapshots = [0.10, 0.20, 0.50]

    analytic_frames = [welge.evaluate(x_grid, float(tv)) for tv in t_frames]
    upwind_frames = solve_upwind_buckley_leverett(x_grid, t_frames, params)
    upwind_snaps = solve_upwind_buckley_leverett(x_grid, np.asarray(t_snapshots), params)

    training_results: List[TrainingResult] = []
    symbolic_predictions: Dict[str, List[np.ndarray]] = {}
    pred_snaps: Dict[str, List[np.ndarray]] = {}
    summary_rows: List[
        Tuple[EvaluationMetrics, EvaluationMetrics, TrainingResult, SymbolicResult]
    ] = []

    for model_key in args.models:
        pinn_res = _train_single_model(
            model_key,
            params,
            vanilla_cfg,
            args.piann_epochs,
            args.seed,
            device,
        )
        training_results.append(pinn_res)

        _, raw_metrics = evaluate_model(
            pinn_res.model,
            pinn_res.name,
            welge,
            x_grid,
            t_frames,
            device,
            s_entry=s_entry,
        )

        # Distill trained network into a closed-form symbolic equation via PySR
        sr_res = fit_symbolic_regression(
            pinn_res.model,
            pinn_res.name,
            sr_config,
            device,
            s_entry=s_entry,
        )

        # Evaluate using the distilled symbolic regression
        frames = predict_symbolic_frames(sr_res, x_grid, t_frames)
        sym_metrics = evaluate_predictions(frames, sr_res.name, welge, x_grid, t_frames)
        symbolic_predictions[sr_res.name] = frames
        pred_snaps[sr_res.name] = [
            predict_symbolic_profile(sr_res, x_grid, tv) for tv in t_snapshots
        ]
        summary_rows.append((raw_metrics, sym_metrics, pinn_res, sr_res))

    print_summary_table(summary_rows)

    # Export all artifacts directly into args.output_dir (default: outputs/)
    save_loss_comparison_plot(training_results, args.output_dir / "loss_comparison.png")
    save_profile_snapshots_plot(
        x_grid,
        t_snapshots,
        welge,
        upwind_snaps,
        pred_snaps,
        args.output_dir / "profile_snapshots.png",
    )
    save_co2_and_pressure_plot(
        x_grid,
        t_frames,
        welge,
        symbolic_predictions,
        params,
        args.output_dir / "co2_and_pressure.png",
    )
    save_comparison_gif(
        x_grid,
        t_frames,
        analytic_frames,
        upwind_frames,
        symbolic_predictions,
        args.output_dir / "buckley_leverett_comparison.gif",
        fps=args.gif_fps,
    )
    save_simulation_frames(
        args.output_dir / "simulation_frames.npz",
        x_grid,
        t_frames,
        analytic_frames,
        upwind_frames,
        symbolic_predictions,
    )

    summary_payload = {
        "device": f"{device}{gpu_name}",
        "epochs": vanilla_cfg.n_epochs,
        "piann_epochs": args.piann_epochs,
        "sr_iterations": sr_config.niterations,
        "gif_fps": args.gif_fps,
        "welge_reference_only": {
            "s_entry": welge.s_entry,
            "s_shock": welge.s_shock,
            "shock_speed": welge.shock_speed,
            "breakthrough_time_norm": welge.breakthrough_time_norm,
            "breakthrough_time_s": welge.breakthrough_time_s,
        },
        "models": [
            {
                **asdict(sym_metrics),
                "source_pinn_name": sr_res.source_pinn_name,
                "raw_global_mse": raw_metrics.global_mse,
                "raw_pre_breakthrough_mse": raw_metrics.pre_breakthrough_mse,
                "equation_str": sr_res.equation_str,
                "latex_expr": sr_res.latex_expr,
                "distillation_mse": sr_res.distillation_mse,
                "sr_elapsed_seconds": sr_res.elapsed_seconds,
                "pinn_elapsed_seconds": pinn_res.elapsed_seconds,
                "final_loss": pinn_res.final_loss,
            }
            for raw_metrics, sym_metrics, pinn_res, sr_res in summary_rows
        ],
    }
    with open(args.output_dir / "metrics_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary_payload, fp, indent=2, ensure_ascii=False)

    print(f"All artifacts saved directly to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
