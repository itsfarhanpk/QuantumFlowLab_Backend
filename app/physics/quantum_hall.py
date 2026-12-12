import math
from scipy.constants import e, h, hbar, m_e, physical_constants
E, H, HBAR, M_E = e, h, hbar, m_e
MU_B = physical_constants["Bohr magneton"][0]

def quantum_hall(n_density: float, magnetic_field: float, filling: float,
                 effective_mass_ratio=0.067):
    if not all(math.isfinite(value) for value in
               (n_density, magnetic_field, filling, effective_mass_ratio)):
        raise ValueError("Inputs must be finite.")
    if n_density <= 0 or magnetic_field < 0 or filling <= 0 or effective_mass_ratio <= 0:
        raise ValueError("Density and filling factor must be positive; magnetic field and effective mass must be nonnegative.")
    if magnetic_field == 0:
        nu_from_density = None
        magnetic_length = None
        omega_c = 0.0
    else:
        nu_from_density = n_density * H / (E * magnetic_field)
        magnetic_length = math.sqrt(HBAR / (E * magnetic_field))
        mass = effective_mass_ratio * M_E
        omega_c = E * magnetic_field / mass
    hall_resistance = H / (filling * E**2) if magnetic_field > 0 else None
    return {
        "filling_from_density": nu_from_density,
        "requested_filling": filling,
        "filling_difference": None if nu_from_density is None else nu_from_density - filling,
        "hall_resistance_ohm": hall_resistance,
        "hall_resistance_kohm": hall_resistance / 1e3 if hall_resistance is not None else None,
        "magnetic_length_nm": None if magnetic_length is None else magnetic_length * 1e9,
        "cyclotron_angular_frequency_rad_s": omega_c,
        "cyclotron_frequency_hz": omega_c / (2 * math.pi),
        "cyclotron_energy_mev": HBAR * omega_c / E * 1e3,
        "effective_mass_ratio": effective_mass_ratio,
        "hall_resistance_interpretation": (
            "Ideal h/(nu e^2) at the requested filling; not evidence of a measured plateau."
        ),
        "units": {"hall_resistance": "ohm", "magnetic_length": "nm", "field": "tesla", "density": "m^-2"},
        "warning": "At zero field, filling, magnetic length, and a quantized Hall plateau are undefined."
        if magnetic_field == 0 else None,
    }

def landau_levels(magnetic_field: float, effective_mass_ratio=0.067, max_level=10,
                  zeeman_g_factor=-0.44):
    if not all(math.isfinite(value) for value in
               (magnetic_field, effective_mass_ratio, zeeman_g_factor)):
        raise ValueError("Inputs must be finite.")
    if magnetic_field < 0 or effective_mass_ratio <= 0 or max_level < 1:
        raise ValueError(
            "Magnetic field must be nonnegative; effective mass and max_level must be positive."
        )
    mass = effective_mass_ratio * M_E
    omega = E * abs(magnetic_field) / mass
    levels = []
    if magnetic_field > 0:
        for n in range(max_level):
            orbital_j = HBAR * omega * (n + 0.5)
            zeeman_e = 0.5 * zeeman_g_factor * MU_B * abs(magnetic_field)
            levels.append({
                "n": n,
                "orbital_ev": orbital_j / E,
                "orbital_mev": orbital_j * 1e3 / E,
                "spin_lower_ev": (orbital_j - abs(zeeman_e)) / E,
                "spin_upper_ev": (orbital_j + abs(zeeman_e)) / E,
            })
    degeneracy = E * abs(magnetic_field) / H
    return {
        "cyclotron_angular_frequency_rad_s": omega,
        "cyclotron_frequency_hz": omega / (2 * math.pi),
        "cyclotron_energy_mev": HBAR * omega * 1e3 / E,
        "degeneracy_per_m2": degeneracy,
        "levels": levels,
        "quantization_defined": magnetic_field > 0,
        "warning": "Landau quantization is undefined at zero magnetic field."
        if magnetic_field == 0 else None,
    }
