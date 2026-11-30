"""
Validation-only reference solvers for the Buckley-Leverett equation.

IMPORTANT:
    This module is strictly for post-training evaluation, plotting, and
    benchmarking. It must NEVER be imported by models.py, losses.py, or
    trainers.py, ensuring zero analytical leakage during training.
"""

from typing import List

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from .config import ReservoirParams
from .physics import (
    fractional_flow_derivative_np,
    fractional_flow_np,
    inlet_saturation,
)


class WelgeSolution:
    """
    Exact entropy-satisfying Buckley-Leverett solution via the Welge tangent method.
    """

    def __init__(self, params: ReservoirParams) -> None:
        self.params = params
        self.s_entry: float = inlet_saturation(params)

        # Find shock saturation S* satisfying the Welge tangent condition:
        # df_w/dS(S*) = (1 - f_w(S*)) / (1 - S*)
        lower_bound = max(self.s_entry + 1.0e-5, 1.0e-5)
        self.s_shock: float = float(
            brentq(
                lambda s: (
                    float(fractional_flow_derivative_np(s, params)) * (1.0 - s)
                    - (1.0 - float(fractional_flow_np(s, params)))
                ),
                lower_bound,
                1.0 - 1.0e-5,
            )
        )

        fw_shock = float(fractional_flow_np(self.s_shock, params))
        self.shock_speed: float = (1.0 - fw_shock) / (1.0 - self.s_shock)
        self.breakthrough_time_norm: float = 1.0 / self.shock_speed
        self.breakthrough_time_s: float = (
            (params.L * params.phi * (1.0 - params.S_wc))
            / (params.total_velocity * self.shock_speed)
        )

        # Precompute monotone rarefaction wave inverse (df_w/dS)^{-1} on [S_E, S*]
        s_rarefaction = np.linspace(self.s_entry, self.s_shock, 5000)
        wave_speeds = fractional_flow_derivative_np(s_rarefaction, params)
        self.inv_dfw = interp1d(
            wave_speeds,
            s_rarefaction,
            bounds_error=False,
            fill_value=(self.s_entry, self.s_shock),
        )

    def evaluate(self, x: np.ndarray, t_val: float) -> np.ndarray:
        """
        Evaluate exact saturation profile S(x, t) along spatial array x in [0, 1].
        """
        x_arr = np.asarray(x, dtype=float).ravel()
        t_scalar = float(np.asarray(t_val).ravel()[0]) if np.ndim(t_val) > 0 else float(t_val)

        if t_scalar <= 1.0e-12:
            saturation = np.ones_like(x_arr)
            saturation[x_arr == 0.0] = self.s_entry
            return saturation

        x_shock = self.shock_speed * t_scalar
        saturation = np.ones_like(x_arr)
        behind_shock_mask = x_arr <= x_shock
        characteristic_speed = x_arr[behind_shock_mask] / t_scalar
        saturation[behind_shock_mask] = self.inv_dfw(characteristic_speed)
        return saturation


def solve_upwind_buckley_leverett(
    x_grid: np.ndarray,
    t_frames: np.ndarray,
    params: ReservoirParams,
    cfl: float = 0.45,
) -> List[np.ndarray]:
    """
    Solve the inviscid Buckley-Leverett equation with a first-order upwind scheme.

    Provides an independent classical numerical baseline alongside the analytical
    Welge solution.
    """
    n_x = len(x_grid)
    dx = float(x_grid[1] - x_grid[0])
    s_entry = inlet_saturation(params)

    max_characteristic_speed = float(
        np.max(fractional_flow_derivative_np(np.linspace(0.0, 1.0, 1000), params))
    )
    dt_cfl = cfl * dx / max_characteristic_speed

    saturation = np.ones(n_x, dtype=float)
    saturation[0] = s_entry

    frames: List[np.ndarray] = []
    t_current = 0.0

    for t_target in t_frames:
        target = float(t_target)
        while t_current < target - 1.0e-12:
            dt = min(dt_cfl, target - t_current)
            fw = fractional_flow_np(saturation, params)
            saturation[1:] -= (dt / dx) * (fw[1:] - fw[:-1])
            saturation[0] = s_entry
            t_current += dt
        frames.append(saturation.copy())

    return frames
