import io
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import linregress

def summarize_upload(filename: str, content: bytes):
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext not in {"csv", "txt", "tsv", "json"}:
        raise ValueError("Unsupported file type.")
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("File exceeds 10 MB limit.")
    sep = "\t" if ext == "tsv" else "," if ext in {"csv", "txt"} else None
    df = pd.read_csv(io.BytesIO(content), sep=sep) if ext != "json" else pd.read_json(io.BytesIO(content))
    numeric = df.select_dtypes(include=[np.number])
    missing = int(df.isna().sum().sum())
    duplicate = int(df.duplicated().sum())
    invalid = int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())
    return {
        "columns": list(df.columns),
        "rows": len(df),
        "preview": df.head(10).fillna("").to_dict(orient="records"),
        "missing_values": missing,
        "duplicate_rows": duplicate,
        "invalid_numeric_values": invalid,
    }

def linear_fit(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Linear fit requires at least two paired observations.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain only finite values.")
    if np.ptp(x) == 0:
        raise ValueError("Linear fit requires at least two distinct x values.")
    result = linregress(x, y)
    residual = y - (result.intercept + result.slope * x)
    rmse = float(np.sqrt(np.mean(residual**2)))
    return {
        "slope": result.slope, "intercept": result.intercept,
        "r_squared": result.rvalue**2, "rmse": rmse,
        "slope_stderr": result.stderr, "intercept_stderr": result.intercept_stderr,
        "residuals": residual.tolist(),
    }

def fit_relaxation(time_s, temperature_k, tb_k, t0_k):
    x = np.asarray(time_s, dtype=float); y = np.asarray(temperature_k, dtype=float)
    if len(x) != len(y) or len(x) < 4:
        raise ValueError("At least four paired observations are required.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Time and temperature arrays must contain only finite values.")
    if np.any(np.diff(np.asarray(x)) < 0):
        raise ValueError("Time samples must be in nondecreasing order.")
    if np.ptp(x) == 0:
        raise ValueError("Relaxation fit requires a nonzero time interval.")
    if tb_k <= 0 or t0_k <= tb_k:
        raise ValueError("Bath temperature must be positive and initial temperature must exceed it.")
    if not np.all(np.isfinite([tb_k, t0_k])):
        raise ValueError("Bath and initial temperatures must be finite.")
    time_from_reference = x - x[0]
    def model(t, tau_s):
        return tb_k + (t0_k - tb_k) * np.exp(-t/tau_s)
    popt, pcov = curve_fit(model, time_from_reference, y, p0=[max(float(np.ptp(x))/3, 1e-6)],
                           bounds=(1e-9, np.inf), maxfev=10000)
    tau = float(popt[0])
    covariance_available = bool(pcov.shape == (1, 1) and np.isfinite(pcov).all()
                               and pcov[0, 0] >= 0)
    if not covariance_available:
        tau_uncertainty = float("nan")
    else:
        tau_uncertainty = float(np.sqrt(max(pcov[0,0], 0.0)))
    fitted = model(time_from_reference, tau)
    residual = y - fitted
    rmse = float(np.sqrt(np.mean(residual**2)))
    poorly_constrained = bool(
        not covariance_available or tau_uncertainty / tau > 1.0
    )
    normalized_rss = float(np.sum(residual**2) / max(np.var(y), np.finfo(float).eps))
    return {"tau_s": tau, "tau_uncertainty_s": tau_uncertainty,
            "rmse_k": rmse, "fitted_temperature_k": fitted.tolist(),
            "residuals_k": residual.tolist(), "poorly_constrained": poorly_constrained,
            "relative_tau_uncertainty": (
                tau_uncertainty / tau if covariance_available else None
            ),
            "normalized_residual_sum_squares": normalized_rss,
            "reference_time_s": float(x[0]),
            "uncertainty_method": (
                "Local curve_fit covariance scaled by residual variance; not a measurement-error guarantee"
            )}

def weighted_linear_fit(x, y, y_uncertainty):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    uncertainty = np.asarray(y_uncertainty, dtype=float)
    if len(x) != len(y) or len(x) != len(uncertainty) or len(x) < 2:
        raise ValueError("Weighted fit requires paired x, y, and uncertainty arrays.")
    if np.any(~np.isfinite(uncertainty)) or np.any(uncertainty <= 0):
        raise ValueError("Uncertainties must be finite and positive.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain only finite values.")
    if np.ptp(x) == 0:
        raise ValueError("Weighted fit requires at least two distinct x values.")
    weights = 1.0 / uncertainty**2
    design = np.vstack([np.ones_like(x), x]).T
    covariance = np.linalg.inv(design.T @ (weights[:, None] * design))
    parameters = covariance @ (design.T @ (weights * y))
    intercept, slope = parameters
    fitted = intercept + slope*x
    residual = y-fitted
    chi2 = float(np.sum((residual/uncertainty)**2))
    dof = len(x) - 2
    rmse = float(np.sqrt(np.mean(residual**2)))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "slope_uncertainty": float(np.sqrt(covariance[1,1])),
        "intercept_uncertainty": float(np.sqrt(covariance[0,0])),
        "covariance": covariance.tolist(),
        "reduced_chi_squared": chi2/dof if dof > 0 else None,
        "degrees_of_freedom": dof,
        "rmse": rmse,
        "fitted": fitted.tolist(),
        "residuals": residual.tolist(),
    }

def bootstrap_relaxation(time_s, temperature_k, tb_k, t0_k, samples=500, seed=12345):
    x = np.asarray(time_s, dtype=float)
    y = np.asarray(temperature_k, dtype=float)
    if samples < 100 or samples > 5000:
        raise ValueError("Bootstrap samples must be between 100 and 5000.")
    fitted_result = fit_relaxation(x.tolist(), y.tolist(), tb_k, t0_k)
    fitted = np.asarray(fitted_result["fitted_temperature_k"], dtype=float)
    residuals = np.asarray(fitted_result["residuals_k"], dtype=float)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(samples):
        synthetic_y = fitted + rng.choice(residuals, size=len(residuals), replace=True)
        try:
            estimates.append(fit_relaxation(x.tolist(), synthetic_y.tolist(),
                                            tb_k, t0_k)["tau_s"])
        except (ValueError, RuntimeError, FloatingPointError):
            continue
    if len(estimates) < 20:
        raise ValueError("Too few valid bootstrap fits.")
    values = np.asarray(estimates)
    return {
        "bootstrap_samples_requested": samples,
        "bootstrap_samples_used": len(values),
        "tau_median_s": float(np.median(values)),
        "tau_mean_s": float(np.mean(values)),
        "tau_std_s": float(np.std(values, ddof=1)),
        "tau_ci95_s": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        "uncertainty_method": (
            "Residual bootstrap at fixed time points; assumes independent, identically distributed residuals"
        ),
    }
