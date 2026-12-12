import pytest
from scipy.constants import hbar, k, m_e
from app.physics.quantum_hall import quantum_hall, landau_levels
from app.solvers.corbino import simulate_corbino
from app.data_analysis.analysis import (linear_fit, fit_relaxation,
    weighted_linear_fit, bootstrap_relaxation)
from app.physics.research_reproduction import (cf_specific_heat_ratio,
    cf_gamma_to_mass, entropy_integral, effective_mass_from_gamma_with_uncertainty)
from app.solvers.corbino import corbino_convergence
from app.signal_processing.signals import analyze_signal

def test_quantum_hall_resistance():
    r = quantum_hall(2.3e15, 5.0, 2.5)
    assert r["hall_resistance_kohm"] == pytest.approx(10.3251229837, rel=1e-9)

def test_landau_zero_field():
    r = landau_levels(0)
    assert r["cyclotron_frequency_hz"] == 0
    assert r["levels"] == []
    assert r["quantization_defined"] is False

def test_quantum_hall_cyclotron_energy_uses_ev_conversion():
    r = quantum_hall(2.3e15, 5.0, 2.5)
    assert r["cyclotron_energy_mev"] == pytest.approx(8.639375818200689, rel=1e-9)
    assert r["cyclotron_frequency_hz"] * 2 * 3.141592653589793 == pytest.approx(
        r["cyclotron_angular_frequency_rad_s"]
    )

def test_quantum_hall_zero_field_is_safe():
    r = quantum_hall(2.3e15, 0.0, 2.5)
    assert r["filling_from_density"] is None
    assert r["magnetic_length_nm"] is None
    assert r["cyclotron_frequency_hz"] == 0.0
    assert r["hall_resistance_ohm"] is None

def test_corbino_boundaries_and_profile():
    r = simulate_corbino(80, 240, 35, 80, 0.8, 0.12, 1e-10)
    assert r.max_boundary_error_k < 1e-3
    assert r.radii_m[0] < r.radii_m[-1]

def test_linear_fit_recovers_parameters():
    r = linear_fit([0,1,2,3], [2,5,8,11])
    assert r["slope"] == pytest.approx(3)
    assert r["intercept"] == pytest.approx(2)
    assert r["rmse"] == pytest.approx(0)

def test_relaxation_fit_recovers_tau():
    import numpy as np
    t = np.linspace(0, 30, 100)
    y = 0.035 + (0.08-0.035)*np.exp(-t/5)
    r = fit_relaxation(t.tolist(), y.tolist(), 0.035, 0.08)
    assert r["tau_s"] == pytest.approx(5, rel=2e-2)

def test_corbino_analytical_profile_is_consistent():
    r = simulate_corbino(80, 240, 35, 80, 0.8, 0.12, 1e-10)
    assert r.analytical_temperature_k[0] == pytest.approx(0.080)
    assert r.analytical_temperature_k[-1] == pytest.approx(0.035)
    assert r.analytical_numerical_profile_error_k < 5e-8

def test_corbino_consistent_power_case():
    k_sheet = 1e-9
    delta_k = 0.080 - 0.035
    conductance = 2*3.141592653589793*k_sheet/__import__('math').log(240/80)
    power_nw = conductance*delta_k*1e9
    r = simulate_corbino(80, 240, 35, 80, power_nw, k_sheet, 1e-10)
    assert r.model_consistent

def test_corbino_boundary_profile_ignores_inconsistent_input_power():
    first = simulate_corbino(80, 240, 35, 80, 0.1, 1e-9, 1e-10)
    second = simulate_corbino(80, 240, 35, 80, 0.9, 1e-9, 1e-10)
    assert first.analytical_temperature_k == pytest.approx(second.analytical_temperature_k)
    assert not first.model_consistent
    assert not second.model_consistent
    assert first.radial_heat_flow_per_length_w_m[0] > first.radial_heat_flow_per_length_w_m[-1]

def test_corbino_convergence_available():
    r = corbino_convergence(80, 240, 35, 80, 0.8, 0.12, 1e-10)
    assert len(r["resolutions"]) == 4
    assert r["resolutions"][0]["nodes"] == 51

def test_cf_entropy_integral_is_trapezoidal():
    r = entropy_integral([100.0, 100.0], [20.0, 40.0])
    assert r["entropy_change_over_interval_j_k_per_electron"] == pytest.approx(2.0)
    assert r["reference_temperature_mk"] == 20.0

def test_cf_equation_per_electron_density_dependence_and_mass():
    r = cf_specific_heat_ratio(3.0, 2.3e15, [20, 40, 80], 0.0)
    assert r.effective_mass_ratio == pytest.approx(3.0)
    expected_gamma = (3.141592653589793 * 3 * m_e * k**2 /
                      (6 * hbar**2 * 2.3e15))
    assert r.gamma_j_k2_per_electron == pytest.approx(expected_gamma, rel=1e-12)
    doubled_density = cf_specific_heat_ratio(3.0, 4.6e15, [20], 0.0)
    assert doubled_density.gamma_j_k2_per_electron == pytest.approx(
        r.gamma_j_k2_per_electron / 2, rel=1e-12
    )
    mass = cf_gamma_to_mass(r.gamma_j_k2_per_electron, r.electron_density_m2)
    assert mass/m_e == pytest.approx(3.0, rel=1e-12)

def test_cf_mass_uncertainty_propagates_independent_density_and_parameter_errors():
    generated = cf_specific_heat_ratio(3.0, 2.3e15, [20])
    result = effective_mass_from_gamma_with_uncertainty(
        generated.gamma_j_k2_per_electron,
        generated.gamma_j_k2_per_electron * 0.1,
        2.3e15,
        density_uncertainty_m2=2.3e15 * 0.02,
        scattering_parameter_uncertainty=0.1,
    )
    assert result["effective_mass_ratio"] == pytest.approx(3.0)
    assert result["effective_mass_ratio_uncertainty"] == pytest.approx(
        3 * (0.1**2 + 0.02**2 + 0.1**2) ** 0.5
    )

def test_signal_shortest_supported_input_and_metric_is_not_named_snr():
    result = analyze_signal(1000, [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0])
    assert len(result["smoothed"]) == 8
    assert "snr_db" not in result
    assert result["smoothing_residual_to_signal_ratio_db"] is not None
    constant = analyze_signal(1000, [2.0] * 8)
    assert constant["smoothing_residual_to_signal_ratio_db"] is None

def test_relaxation_uses_selected_interval_as_time_reference():
    import numpy as np
    t = np.linspace(5, 35, 100)
    y = 0.035 + (0.08 - 0.035) * np.exp(-(t - 5) / 5)
    result = fit_relaxation(t.tolist(), y.tolist(), 0.035, 0.08)
    assert result["tau_s"] == pytest.approx(5, rel=2e-2)
    assert result["reference_time_s"] == pytest.approx(5)

def test_relaxation_residual_bootstrap_uses_fixed_time_points():
    import numpy as np
    t = np.linspace(0, 30, 40)
    y = 0.035 + (0.08 - 0.035) * np.exp(-t / 5)
    result = bootstrap_relaxation(t.tolist(), y.tolist(), 0.035, 0.08, samples=100)
    assert result["bootstrap_samples_used"] == 100
    assert result["tau_median_s"] == pytest.approx(5, rel=1e-3)

def test_weighted_fit_does_not_report_reduced_chi_squared_without_dof():
    result = weighted_linear_fit([0, 1], [1, 3], [0.1, 0.1])
    assert result["degrees_of_freedom"] == 0
    assert result["reduced_chi_squared"] is None
