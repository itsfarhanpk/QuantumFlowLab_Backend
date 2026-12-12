import numpy as np
from dataclasses import dataclass


@dataclass
class CorbinoResult:
    radii_m: np.ndarray
    temperature_k: np.ndarray
    radial_heat_flow_per_length_w_m: np.ndarray
    analytical_temperature_k: np.ndarray
    conductance_w_k: float
    heat_capacity_j_k: float
    tau_s: float
    energy_error: float
    max_boundary_error_k: float
    numerical_temperature_k: np.ndarray
    analytical_temperature_mk: np.ndarray
    conductance_implied_by_input_power_w_k: float
    radial_nodes_m: np.ndarray
    model_consistent: bool
    model_consistency_error: float
    analytical_numerical_profile_error_k: float


def _finite_volume_profile(radii: np.ndarray, inner_temperature_k: float,
                           outer_temperature_k: float, sheet_conductivity_w_k: float):
    count = len(radii)
    dr = (radii[-1] - radii[0]) / (count - 1)
    matrix = np.zeros((count, count))
    rhs = np.zeros(count)
    matrix[0, 0] = 1.0
    rhs[0] = inner_temperature_k
    matrix[-1, -1] = 1.0
    rhs[-1] = outer_temperature_k
    for i in range(1, count - 1):
        radius = radii[i]
        west = sheet_conductivity_w_k * (radius - dr / 2) / dr
        east = sheet_conductivity_w_k * (radius + dr / 2) / dr
        matrix[i, i - 1] = -west
        matrix[i, i] = west + east
        matrix[i, i + 1] = -east
    return np.linalg.solve(matrix, rhs)


def _analytical_profile(radii: np.ndarray, ri: float, ro: float,
                        inner_temperature_k: float, outer_temperature_k: float):
    fraction = np.log(radii / ri) / np.log(ro / ri)
    return inner_temperature_k + (outer_temperature_k - inner_temperature_k) * fraction


def simulate_corbino(inner_radius_um: float, outer_radius_um: float,
                     bath_temperature_mk: float, electron_temperature_mk: float,
                     heating_power_nw: float, sheet_conductivity_w_k: float,
                     heat_capacity_j_k: float):
    if not np.all(np.isfinite([
        inner_radius_um, outer_radius_um, bath_temperature_mk,
        electron_temperature_mk, heating_power_nw, sheet_conductivity_w_k,
        heat_capacity_j_k,
    ])):
        raise ValueError("Corbino model inputs must be finite.")
    ri = inner_radius_um * 1e-6
    ro = outer_radius_um * 1e-6
    if not (0 < ri < ro):
        raise ValueError("Require 0 < inner radius < outer radius.")
    tb = bath_temperature_mk * 1e-3
    te = electron_temperature_mk * 1e-3
    input_power = heating_power_nw * 1e-9
    if te <= tb:
        raise ValueError("Electron temperature must exceed bath temperature for Joule-heated steady state.")
    if input_power <= 0 or sheet_conductivity_w_k <= 0 or heat_capacity_j_k <= 0:
        raise ValueError("Power, sheet conductivity, and heat capacity must be positive.")

    radii = np.linspace(ri, ro, 201)
    conductance = 2 * np.pi * sheet_conductivity_w_k / np.log(ro / ri)
    boundary_power = conductance * (te - tb)
    input_power_conductance = input_power / (te - tb)
    relative_energy_error = abs(input_power - boundary_power) / max(
        abs(input_power), abs(boundary_power), np.finfo(float).tiny
    )
    analytical = _analytical_profile(radii, ri, ro, te, tb)
    numerical = _finite_volume_profile(radii, te, tb, sheet_conductivity_w_k)
    profile_error = float(np.max(np.abs(numerical - analytical)))
    heat_flow_per_length = boundary_power / (2 * np.pi * radii)
    tau = heat_capacity_j_k / conductance
    boundary_error = max(abs(numerical[0] - te), abs(numerical[-1] - tb))
    consistent = bool(relative_energy_error < 1e-6)
    return CorbinoResult(
        radii_m=radii,
        temperature_k=numerical,
        radial_heat_flow_per_length_w_m=heat_flow_per_length,
        analytical_temperature_k=analytical,
        conductance_w_k=float(conductance),
        heat_capacity_j_k=heat_capacity_j_k,
        tau_s=float(tau),
        energy_error=float(relative_energy_error),
        max_boundary_error_k=float(boundary_error),
        numerical_temperature_k=numerical,
        analytical_temperature_mk=analytical * 1e3,
        conductance_implied_by_input_power_w_k=float(input_power_conductance),
        radial_nodes_m=radii,
        model_consistent=consistent,
        model_consistency_error=float(relative_energy_error),
        analytical_numerical_profile_error_k=profile_error,
    )


def corbino_convergence(inner_radius_um: float, outer_radius_um: float,
                        bath_temperature_mk: float, electron_temperature_mk: float,
                        heating_power_nw: float, sheet_conductivity_w_k: float,
                        heat_capacity_j_k: float):
    if not np.all(np.isfinite([
        inner_radius_um, outer_radius_um, bath_temperature_mk,
        electron_temperature_mk, heating_power_nw, sheet_conductivity_w_k,
        heat_capacity_j_k,
    ])):
        raise ValueError("Corbino convergence inputs must be finite.")
    if inner_radius_um <= 0 or outer_radius_um <= inner_radius_um:
        raise ValueError("Require 0 < inner radius < outer radius.")
    if electron_temperature_mk <= bath_temperature_mk:
        raise ValueError("Electron temperature must exceed bath temperature.")
    if heating_power_nw <= 0 or sheet_conductivity_w_k <= 0 or heat_capacity_j_k <= 0:
        raise ValueError("Power, sheet conductivity, and heat capacity must be positive.")

    resolutions = [51, 101, 201, 401]
    ri = inner_radius_um * 1e-6
    ro = outer_radius_um * 1e-6
    tb = bath_temperature_mk * 1e-3
    te = electron_temperature_mk * 1e-3
    rows = []
    for resolution in resolutions:
        radii = np.linspace(ri, ro, resolution)
        numerical = _finite_volume_profile(radii, te, tb, sheet_conductivity_w_k)
        analytical = _analytical_profile(radii, ri, ro, te, tb)
        error = float(np.max(np.abs(numerical - analytical)))
        rows.append({"nodes": resolution, "max_profile_error_k": error})

    conductance = 2 * np.pi * sheet_conductivity_w_k / np.log(ro / ri)
    boundary_power = conductance * (te - tb)
    input_power = heating_power_nw * 1e-9
    energy_error = abs(input_power - boundary_power) / max(
        abs(input_power), abs(boundary_power), np.finfo(float).tiny
    )
    converged = bool(rows[-1]["max_profile_error_k"] <=
                     1e-6 * max(abs(te - tb), np.finfo(float).tiny))
    return {
        "data_class": "THEORETICAL MODEL",
        "resolutions": rows,
        "converged": converged,
        "input_power_consistent_with_boundaries": bool(energy_error < 1e-6),
        "relative_energy_error": float(energy_error),
    }
