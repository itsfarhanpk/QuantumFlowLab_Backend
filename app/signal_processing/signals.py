import numpy as np
from scipy import signal

def analyze_signal(sample_rate_hz: float, values: list[float]):
    x = np.asarray(values, dtype=float)
    if sample_rate_hz <= 0 or len(x) < 8:
        raise ValueError("Sample rate must be positive and at least eight samples are required.")
    if not np.isfinite(sample_rate_hz) or not np.all(np.isfinite(x)):
        raise ValueError("Signal values must contain only finite values.")
    centered = x - np.mean(x)
    freqs, psd = signal.welch(centered, fs=sample_rate_hz, nperseg=min(256, len(x)))
    fft_values = np.fft.rfft(centered)
    fft_freq = np.fft.rfftfreq(len(x), d=1/sample_rate_hz)
    fft_mag = np.abs(fft_values)
    window = min(11, len(x) if len(x) % 2 else len(x) - 1)
    smoothed = signal.savgol_filter(x, window, 2)
    residual_rms = float(np.sqrt(np.mean((x - smoothed) ** 2)))
    signal_rms = float(np.sqrt(np.mean(centered ** 2)))
    residual_ratio = residual_rms / signal_rms if signal_rms > 0 else None
    residual_ratio_db = (
        float(20 * np.log10(residual_ratio))
        if residual_ratio is not None and residual_ratio > 0 else None
    )
    return {
        "fft_frequencies_hz": fft_freq.tolist(),
        "fft_magnitude": fft_mag.tolist(),
        "psd_frequencies_hz": freqs.tolist(),
        "psd": psd.tolist(),
        "smoothed": smoothed.tolist(),
        "signal_rms": signal_rms,
        "smoothing_residual_rms": residual_rms,
        "smoothing_residual_to_signal_ratio": residual_ratio,
        "smoothing_residual_to_signal_ratio_db": residual_ratio_db,
        "baseline_drift_per_second": float(np.polyfit(np.arange(len(x)), x, 1)[0] * sample_rate_hz),
        "diagnostic_warning": (
            "The smoothing residual ratio is a filter-dependent diagnostic, not a calibrated SNR."
        ),
    }
