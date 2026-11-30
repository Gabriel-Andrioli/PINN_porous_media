"""
Pure physical constitutive laws for two-phase Buckley-Leverett flow.

Contains fractional flow curves f_w(S), derivatives df_w/dS, the inlet
boundary saturation inversion, and macroscopic CO2 storage / pressure-drop
integrals. None of the functions here compute or expose the Welge shock
analytical solution.
"""

from typing import Tuple

import numpy as np
from scipy import integrate
from scipy.optimize import brentq
import torch

from .config import ReservoirParams


def fractional_flow_np(
    saturation: np.ndarray | float,
    params: ReservoirParams,
) -> np.ndarray | float:
    """
    Evaluate Corey-model wetting-phase fractional flow f_w(S) in NumPy.

    Args:
        saturation: Normalized wetting-phase saturation S in [0, 1].
        params: Reservoir and fluid parameters.

    Returns:
        Fractional flow f_w(S) with the same shape as input.
    """
    s_clamped = np.clip(saturation, 0.0, 1.0)
    mobility_ratio = params.mobility_ratio
    numerator = s_clamped ** params.n_w
    denominator = numerator + mobility_ratio * ((1.0 - s_clamped) ** params.n_g) + 1e-15
    return numerator / denominator


def fractional_flow_derivative_np(
    saturation: np.ndarray | float,
    params: ReservoirParams,
) -> np.ndarray | float:
    """
    Evaluate analytical derivative df_w/dS in NumPy.

    Args:
        saturation: Normalized wetting-phase saturation S in [0, 1].
        params: Reservoir and fluid parameters.

    Returns:
        Derivative df_w/dS >= 0 across [0, 1].
    """
    s_clamped = np.clip(saturation, 1.0e-7, 1.0 - 1.0e-7)
    mobility_ratio = params.mobility_ratio
    n_w = params.n_w
    n_g = params.n_g

    numerator = (
        mobility_ratio
        * (s_clamped ** (n_w - 1.0))
        * ((1.0 - s_clamped) ** (n_g - 1.0))
        * (n_w * (1.0 - s_clamped) + n_g * s_clamped)
    )
    denominator = (
        (s_clamped ** n_w) + mobility_ratio * ((1.0 - s_clamped) ** n_g)
    ) ** 2
    return numerator / denominator


def fractional_flow_torch(
    saturation: torch.Tensor,
    params: ReservoirParams,
) -> torch.Tensor:
    """
    Differentiable PyTorch implementation of fractional flow f_w(S).
    """
    s_clamped = torch.clamp(saturation, 1.0e-5, 1.0 - 1.0e-5)
    mobility_ratio = params.mobility_ratio
    numerator = s_clamped ** params.n_w
    denominator = numerator + mobility_ratio * ((1.0 - s_clamped) ** params.n_g) + 1.0e-12
    return numerator / denominator


def fractional_flow_derivative_torch(
    saturation: torch.Tensor,
    params: ReservoirParams,
) -> torch.Tensor:
    """
    Differentiable PyTorch implementation of df_w/dS.
    """
    s_clamped = torch.clamp(saturation, 1.0e-5, 1.0 - 1.0e-5)
    mobility_ratio = params.mobility_ratio
    n_w = params.n_w
    n_g = params.n_g

    numerator = (
        mobility_ratio
        * (s_clamped ** (n_w - 1.0))
        * ((1.0 - s_clamped) ** (n_g - 1.0))
        * (n_w * (1.0 - s_clamped) + n_g * s_clamped)
    )
    denominator = (
        (s_clamped ** n_w) + mobility_ratio * ((1.0 - s_clamped) ** n_g) + 1.0e-12
    ) ** 2
    return numerator / denominator


def inlet_saturation(params: ReservoirParams) -> float:
    """
    Determine the inlet boundary saturation S_E satisfying f_w(S_E) = f_w_in.

    This is strictly a boundary-condition inversion, independent of the Welge
    shock construction.
    """
    if params.f_w_in <= 0.0:
        return 0.0
    if params.f_w_in >= 1.0:
        return 1.0
    return float(
        brentq(lambda s: float(fractional_flow_np(s, params)) - params.f_w_in, 0.0, 1.0)
    )


def compute_co2_volume_and_pressure_drop(
    x_grid: np.ndarray,
    saturation_profile: np.ndarray,
    params: ReservoirParams,
) -> Tuple[float, float]:
    """
    Integrate stored CO2 volume [cm^3] and total pressure drop [kPa] at a given time.

    Args:
        x_grid: Normalized spatial grid in [0, 1].
        saturation_profile: Predicted or reference brine saturation S(x, t).
        params: Physical reservoir parameters.

    Returns:
        Tuple (v_co2_cm3, delta_p_kpa).
    """
    s_clamped = np.clip(saturation_profile, 0.0, 1.0)
    pore_volume = params.cross_section_area * params.L * params.phi * (1.0 - params.S_wc)
    v_co2_m3 = pore_volume * integrate.simpson(1.0 - s_clamped, x=x_grid)

    total_mobility = (
        params.c_krw * (s_clamped ** params.n_w) / params.mu_w
        + params.c_krg * ((1.0 - s_clamped) ** params.n_g) / params.mu_g
    )
    darcy_factor = (params.total_velocity * params.L) / params.k
    delta_p_pa = darcy_factor * integrate.simpson(
        1.0 / (total_mobility + 1.0e-15),
        x=x_grid,
    )
    return float(v_co2_m3 * 1.0e6), float(delta_p_pa / 1.0e3)
