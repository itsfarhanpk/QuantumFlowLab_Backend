from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.constants import hbar, k, m_e


@dataclass
class EffectiveMassResult:
    effective_mass_kg: float
    effective_mass_ratio: float
    gamma_j_k2_per_electron: float
    scattering_parameter: float
    electron_density_m2: float
    temperature_k: np.ndarray
    ct_j_k2_per_electron: np.ndarray


def cf_gamma_to_mass(gamma_j_k2_per_electron: float, electron_density_m2: float,
                     scattering_parameter: float = 0.0) -> float:
    if not np.all(np.isfinite([gamma_j_k2_per_electron, electron_density_m2,
                               scattering_parameter])):
        raise ValueError("Gamma, electron density, and scattering parameter must be finite.")
    if gamma_j_k2_per_electron < 0 or electron_density_m2 <= 0:
        raise ValueError("Gamma must be nonnegative and electron density must be positive.")
    if scattering_parameter < 0:
        raise ValueError("Composite fermion scattering parameter must be nonnegative.")
    mass = (6 * hbar**2 * electron_density_m2 * gamma_j_k2_per_electron /
            (np.pi * (1 + scattering_parameter) * k**2))
    return float(mass)


def cf_specific_heat_ratio(effective_mass_ratio: float, electron_density_m2: float,
                           temperature_mk: Iterable[float],
                           scattering_parameter: float = 0.0) -> EffectiveMassResult:
    density = float(electron_density_m2)
    mass = float(effective_mass_ratio) * m_e
    temperatures = np.asarray(list(temperature_mk), dtype=float) * 1e-3
    if density <= 0 or effective_mass_ratio <= 0 or temperatures.size == 0:
        raise ValueError("Density, effective mass ratio, and temperatures must be positive.")
    if scattering_parameter < 0:
        raise ValueError("Composite fermion scattering parameter must be nonnegative.")
    if np.any(~np.isfinite(temperatures)) or np.any(temperatures <= 0):
        raise ValueError("Temperatures must be finite and positive.")
    if not np.all(np.isfinite([density, mass, scattering_parameter])):
        raise ValueError("Model parameters must be finite.")

    # Petrescu et al. Eq. (1): the density denominator makes this per-electron C/T.
    gamma = (np.pi * (1 + scattering_parameter) * mass * k**2 /
             (6 * hbar**2 * density))
    ct = gamma * np.ones_like(temperatures)
    return EffectiveMassResult(
        effective_mass_kg=mass,
        effective_mass_ratio=float(effective_mass_ratio),
        gamma_j_k2_per_electron=float(gamma),
        scattering_parameter=float(scattering_parameter),
        electron_density_m2=density,
        temperature_k=temperatures,
        ct_j_k2_per_electron=ct,
    )


def estimate_effective_mass_from_gamma(gamma_j_k2_per_electron: float,
                                       electron_density_m2: float,
                                       scattering_parameter: float = 0.0):
    mass = cf_gamma_to_mass(gamma_j_k2_per_electron, electron_density_m2, scattering_parameter)
    return {
        "effective_mass_kg": mass,
        "effective_mass_ratio": mass / m_e,
        "gamma_j_k2_per_electron": gamma_j_k2_per_electron,
        "electron_density_m2": electron_density_m2,
        "scattering_parameter": scattering_parameter,
        "published_context_range_ratio": [2.0, 4.0],
        "data_class": "THEORETICAL MODEL",
        "experimental_reproduction": False,
        "warning": "No raw or digitized experimental data was supplied; this is not a reproduction.",
    }


def entropy_integral(ct_j_k2_per_electron: Iterable[float], temperature_mk: Iterable[float]):
    ct = np.asarray(list(ct_j_k2_per_electron), dtype=float)
    temperature = np.asarray(list(temperature_mk), dtype=float) * 1e-3
    if ct.size != temperature.size or ct.size < 2:
        raise ValueError("C/T and temperature arrays must have equal length and at least two values.")
    if np.any(~np.isfinite(ct)) or np.any(~np.isfinite(temperature)):
        raise ValueError("C/T and temperature arrays must contain only finite values.")
    if np.any(np.diff(temperature) <= 0):
        raise ValueError("Temperatures must be strictly increasing.")
    entropy_relative = np.zeros_like(temperature)
    entropy_relative[1:] = np.cumsum(
        0.5 * (ct[:-1] + ct[1:]) * np.diff(temperature)
    )
    return {
        "temperature_mk": (temperature * 1e3).tolist(),
        "entropy_relative_to_minimum_temperature_j_k_per_electron": entropy_relative.tolist(),
        "entropy_change_over_interval_j_k_per_electron": float(entropy_relative[-1]),
        "reference_temperature_mk": float(temperature[0] * 1e3),
        "integration_method": (
            "piecewise trapezoidal integral from the lowest supplied temperature; "
            "entropy between 0 K and that reference is not inferred"
        ),
    }


def effective_mass_from_gamma_with_uncertainty(
    gamma_j_k2_per_electron: float,
    gamma_uncertainty_j_k2_per_electron: float,
    electron_density_m2: float,
    scattering_parameter: float = 0.0,
    density_uncertainty_m2: float = 0.0,
    scattering_parameter_uncertainty: float = 0.0,
):
    if not np.all(np.isfinite([
        gamma_j_k2_per_electron, gamma_uncertainty_j_k2_per_electron,
        electron_density_m2, scattering_parameter, density_uncertainty_m2,
        scattering_parameter_uncertainty,
    ])):
        raise ValueError("Inputs and uncertainties must be finite.")
    if min(gamma_uncertainty_j_k2_per_electron, density_uncertainty_m2,
           scattering_parameter_uncertainty) < 0:
        raise ValueError("Input uncertainties must be nonnegative.")
    mass = cf_gamma_to_mass(gamma_j_k2_per_electron, electron_density_m2,
                            scattering_parameter)
    relative_variance = 0.0
    if gamma_j_k2_per_electron > 0:
        relative_variance += (gamma_uncertainty_j_k2_per_electron /
                              gamma_j_k2_per_electron) ** 2
    elif gamma_uncertainty_j_k2_per_electron > 0:
        raise ValueError("A relative gamma uncertainty is undefined when gamma is zero.")
    relative_variance += (density_uncertainty_m2 / electron_density_m2) ** 2
    relative_variance += (scattering_parameter_uncertainty /
                          (1 + scattering_parameter)) ** 2
    mass_uncertainty = mass * np.sqrt(relative_variance)
    return {
        "effective_mass_kg": mass,
        "effective_mass_uncertainty_kg": float(mass_uncertainty),
        "effective_mass_ratio": mass / m_e,
        "effective_mass_ratio_uncertainty": float(mass_uncertainty / m_e),
        "uncertainty_assumptions": (
            "Independent first-order propagation for gamma, electron density, and p_CF; "
            "no covariance or model-form uncertainty included"
        ),
    }
