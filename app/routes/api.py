from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import List
from app.physics.quantum_hall import quantum_hall, landau_levels
from app.solvers.corbino import simulate_corbino, corbino_convergence
from app.data_analysis.analysis import summarize_upload, linear_fit, fit_relaxation
from app.signal_processing.signals import analyze_signal
from app.data_analysis.analysis import weighted_linear_fit, bootstrap_relaxation
from app.physics.research_reproduction import (cf_specific_heat_ratio,
    estimate_effective_mass_from_gamma, entropy_integral,
    effective_mass_from_gamma_with_uncertainty)

router = APIRouter()

class HallRequest(BaseModel):
    density_m2: float = Field(gt=0)
    magnetic_field_t: float = Field(ge=0)
    filling: float = Field(gt=0)
    effective_mass_ratio: float = Field(default=0.067, gt=0)

class LandauRequest(BaseModel):
    magnetic_field_t: float = Field(ge=0)
    effective_mass_ratio: float = Field(default=0.067, gt=0)
    max_level: int = Field(default=10, ge=1, le=30)

class CorbinoRequest(BaseModel):
    inner_radius_um: float = Field(gt=0)
    outer_radius_um: float = Field(gt=0)
    bath_temperature_mk: float = Field(gt=0)
    electron_temperature_mk: float = Field(gt=0)
    heating_power_nw: float = Field(gt=0)
    sheet_conductivity_w_k: float = Field(gt=0)
    heat_capacity_j_k: float = Field(gt=0)

class LinearRequest(BaseModel):
    x: List[float]
    y: List[float]

class RelaxationRequest(BaseModel):
    time_s: List[float]
    temperature_k: List[float]
    bath_k: float = Field(gt=0)
    initial_k: float = Field(gt=0)

class SignalRequest(BaseModel):
    sample_rate_hz: float = Field(gt=0)
    values: List[float]

class WeightedLinearRequest(BaseModel):
    x: List[float]
    y: List[float]
    y_uncertainty: List[float]

class BootstrapRequest(BaseModel):
    time_s: List[float]
    temperature_k: List[float]
    bath_k: float = Field(gt=0)
    initial_k: float = Field(gt=0)
    samples: int = Field(default=500, ge=100, le=5000)

class EffectiveMassRequest(BaseModel):
    effective_mass_ratio: float = Field(gt=0)
    electron_density_m2: float = Field(gt=0)
    temperatures_mk: List[float]
    scattering_parameter: float = Field(default=0.0, ge=0)

class GammaMassRequest(BaseModel):
    gamma_j_k2_per_electron: float = Field(ge=0)
    electron_density_m2: float = Field(gt=0)
    scattering_parameter: float = Field(default=0.0, ge=0)

class EntropyRequest(BaseModel):
    ct_j_k2_per_electron: List[float]
    temperature_mk: List[float]

class GammaUncertaintyRequest(BaseModel):
    gamma_j_k2_per_electron: float = Field(ge=0)
    gamma_uncertainty_j_k2_per_electron: float = Field(ge=0)
    electron_density_m2: float = Field(gt=0)
    density_uncertainty_m2: float = Field(default=0.0, ge=0)
    scattering_parameter: float = Field(default=0.0, ge=0)
    scattering_parameter_uncertainty: float = Field(default=0.0, ge=0)

class CorbinoConvergenceRequest(CorbinoRequest):
    pass

@router.get("/health")
def health():
    return {"status": "ok", "service": "QuantumFlow Lab API"}

@router.post("/quantum-hall")
def calculate_hall(req: HallRequest):
    try: return quantum_hall(req.density_m2, req.magnetic_field_t, req.filling,
                             req.effective_mass_ratio)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/landau")
def calculate_landau(req: LandauRequest):
    try: return landau_levels(req.magnetic_field_t, req.effective_mass_ratio, req.max_level)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/corbino")
def calculate_corbino(req: CorbinoRequest):
    try:
        r = simulate_corbino(req.inner_radius_um, req.outer_radius_um,
            req.bath_temperature_mk, req.electron_temperature_mk, req.heating_power_nw,
            req.sheet_conductivity_w_k, req.heat_capacity_j_k)
        return {
            "radii_um": (r.radii_m*1e6).tolist(),
            "temperature_mk": (r.temperature_k*1e3).tolist(),
            "numerical_temperature_mk": (r.numerical_temperature_k*1e3).tolist(),
            "analytical_temperature_mk": (r.analytical_temperature_k*1e3).tolist(),
            "radial_heat_flow_per_length_w_m": r.radial_heat_flow_per_length_w_m.tolist(),
            "conductance_w_k": r.conductance_w_k,
            "heat_capacity_j_k": r.heat_capacity_j_k,
            "tau_s": r.tau_s,
            "energy_error": r.energy_error,
            "max_boundary_error_k": r.max_boundary_error_k,
            "conductance_implied_by_input_power_w_k": r.conductance_implied_by_input_power_w_k,
            "model_consistent": r.model_consistent,
            "model_consistency_error": r.model_consistency_error,
            "analytical_numerical_profile_error_k": r.analytical_numerical_profile_error_k,
        }
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/corbino/convergence")
def calculate_corbino_convergence(req: CorbinoConvergenceRequest):
    try:
        return corbino_convergence(req.inner_radius_um, req.outer_radius_um,
            req.bath_temperature_mk, req.electron_temperature_mk, req.heating_power_nw,
            req.sheet_conductivity_w_k, req.heat_capacity_j_k)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/analysis/linear")
def calculate_linear(req: LinearRequest):
    try: return linear_fit(req.x, req.y)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/analysis/relaxation")
def calculate_relaxation(req: RelaxationRequest):
    try: return fit_relaxation(req.time_s, req.temperature_k, req.bath_k, req.initial_k)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/signal-processing")
def calculate_signal(req: SignalRequest):
    try: return analyze_signal(req.sample_rate_hz, req.values)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/analysis/weighted-linear")
def calculate_weighted_linear(req: WeightedLinearRequest):
    try: return weighted_linear_fit(req.x, req.y, req.y_uncertainty)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/analysis/bootstrap-relaxation")
def calculate_bootstrap(req: BootstrapRequest):
    try:
        return bootstrap_relaxation(req.time_s, req.temperature_k, req.bath_k,
                                   req.initial_k, req.samples)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/research-reproduction/synthetic-cf")
def synthetic_cf(req: EffectiveMassRequest):
    try:
        r = cf_specific_heat_ratio(req.effective_mass_ratio, req.electron_density_m2,
                                   req.temperatures_mk, req.scattering_parameter)
        return {
            "data_class": "SYNTHETIC DATA",
            "experimental_reproduction": False,
            "effective_mass_ratio": r.effective_mass_ratio,
            "gamma_j_k2_per_electron": r.gamma_j_k2_per_electron,
            "temperature_mk": (r.temperature_k*1e3).tolist(),
            "ct_j_k2_per_electron": r.ct_j_k2_per_electron.tolist(),
            "gamma_area_j_m2_k2": (
                r.gamma_j_k2_per_electron * r.electron_density_m2
            ),
            "published_context_range_ratio": [2.0, 4.0],
            "warning": (
                "The coefficient is per electron, as in the source model. The 2-4 m_e range is "
                "publication context, not a computed experimental reproduction."
            ),
        }
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/research-reproduction/gamma-to-mass")
def gamma_to_mass(req: GammaMassRequest):
    try: return estimate_effective_mass_from_gamma(req.gamma_j_k2_per_electron,
                                                   req.electron_density_m2,
                                                   req.scattering_parameter)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/research-reproduction/entropy")
def calculate_entropy(req: EntropyRequest):
    try:
        return entropy_integral(req.ct_j_k2_per_electron, req.temperature_mk)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/research-reproduction/mass-uncertainty")
def calculate_mass_uncertainty(req: GammaUncertaintyRequest):
    try:
        return effective_mass_from_gamma_with_uncertainty(
            req.gamma_j_k2_per_electron, req.gamma_uncertainty_j_k2_per_electron,
            req.electron_density_m2, req.scattering_parameter,
            req.density_uncertainty_m2, req.scattering_parameter_uncertainty)
    except ValueError as exc: raise HTTPException(422, str(exc))

@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    try: return summarize_upload(file.filename or "upload", content)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(422, f"Could not parse uploaded data: {exc}")
