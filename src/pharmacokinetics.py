import numpy as np
from scipy.integrate import solve_ivp


class Physiology:
    def __init__(
        self,
        name,
        weight_kg,
        blood_volume,
        liver_volume,
        kidney_volume,
        liver_flow,
        kidney_flow,
        absorption_rate,
        bioavailability,
        hepatic_clearance,
        renal_clearance,
    ):
        self.name = name
        self.weight_kg = weight_kg
        self.blood_volume = blood_volume
        self.liver_volume = liver_volume
        self.kidney_volume = kidney_volume
        self.liver_flow = liver_flow
        self.kidney_flow = kidney_flow
        self.absorption_rate = absorption_rate
        self.bioavailability = bioavailability
        self.hepatic_clearance = hepatic_clearance
        self.renal_clearance = renal_clearance


SPECIES_PARAMS = {
    "Mouse": Physiology(
        name="Mouse",
        weight_kg=0.025,
        blood_volume=0.0020,
        liver_volume=0.0014,
        kidney_volume=0.00035,
        liver_flow=0.11,
        kidney_flow=0.075,
        absorption_rate=1.8,
        bioavailability=0.72,
        hepatic_clearance=0.045,
        renal_clearance=0.022,
    ),
    "Human": Physiology(
        name="Human",
        weight_kg=70.0,
        blood_volume=5.2,
        liver_volume=1.6,
        kidney_volume=0.31,
        liver_flow=90.0,
        kidney_flow=72.0,
        absorption_rate=1.1,
        bioavailability=0.78,
        hepatic_clearance=24.0,
        renal_clearance=7.2,
    ),
}


def partitions(logp, tpsa):
    liver_part = float(np.clip(1.0 + 0.55 * max(-0.5, logp) + 0.015 * max(0.0, 90.0 - tpsa), 0.6, 8.5))
    kidney_part = float(np.clip(0.9 + 0.22 * max(-0.5, logp) + 0.012 * min(120.0, tpsa), 0.5, 4.5))
    return liver_part, kidney_part


def half_life(times, curve):
    peak = int(np.argmax(curve))
    if peak >= len(times) - 5:
        return float(times[-1])
    tail_time = times[peak + 1 :]
    tail_curve = curve[peak + 1 :]
    valid = tail_curve > max(float(curve[peak]) * 0.02, 1e-6)
    if np.sum(valid) < 4:
        return 0.0
    slope, _ = np.polyfit(tail_time[valid], np.log(tail_curve[valid]), 1)
    if slope >= -1e-5:
        return float(times[-1])
    return float(np.log(2.0) / (-slope))


def simulate(species, dose, weight, logp, tpsa, duration=24.0, steps=241):
    profile = SPECIES_PARAMS[species]
    dose_mass = max(dose, 0.01) * profile.weight_kg
    dose_moles = (dose_mass / max(weight, 50.0)) * 1000.0 * profile.bioavailability

    liver_part, kidney_part = partitions(logp, tpsa)
    liver_scale = float(np.clip(0.65 + 0.25 * max(-1.0, logp), 0.3, 2.2))
    kidney_scale = float(np.clip(1.4 - 0.20 * max(-1.0, logp) + 0.004 * min(120.0, tpsa), 0.25, 2.5))
    hepatic = profile.hepatic_clearance * liver_scale
    renal = profile.renal_clearance * kidney_scale
    central_volume = profile.blood_volume * float(np.clip(1.0 + 0.5 * max(0.0, logp), 1.0, 5.5))

    def derivatives(time, state):
        gut, blood, liver, kidney = state
        liver_flux = profile.liver_flow * (blood - liver / liver_part)
        kidney_flux = profile.kidney_flow * (blood - kidney / kidney_part)
        return np.array([
            -profile.absorption_rate * gut,
            (profile.absorption_rate * gut - liver_flux - kidney_flux) / central_volume,
            (liver_flux - hepatic * (liver / liver_part)) / profile.liver_volume,
            (kidney_flux - renal * (kidney / kidney_part)) / profile.kidney_volume,
        ], dtype=float)

    times = np.linspace(0.0, duration, steps)
    solution = solve_ivp(
        derivatives,
        (0.0, duration),
        [dose_moles, 0.0, 0.0, 0.0],
        t_eval=times,
        method="Radau",
        rtol=1e-6,
        atol=1e-9,
    )

    blood = np.maximum(solution.y[1], 0.0)
    liver = np.maximum(solution.y[2], 0.0)
    kidney = np.maximum(solution.y[3], 0.0)

    return {
        "species": species,
        "times": solution.t,
        "blood": blood,
        "liver": liver,
        "kidney": kidney,
        "blood_peak": round(float(np.max(blood)), 2),
        "liver_peak": round(float(np.max(liver)), 2),
        "kidney_peak": round(float(np.max(kidney)), 2),
        "peak_time": round(float(solution.t[int(np.argmax(blood))]), 2),
        "blood_auc": round(float(np.trapezoid(blood, solution.t)), 2),
        "liver_auc": round(float(np.trapezoid(liver, solution.t)), 2),
        "kidney_auc": round(float(np.trapezoid(kidney, solution.t)), 2),
        "half_life": round(half_life(solution.t, blood), 2),
        "liver_partition": round(liver_part, 2),
        "kidney_partition": round(kidney_part, 2),
        "hepatic_clearance": round(hepatic, 4),
        "renal_clearance": round(renal, 4),
        "bioavailability": profile.bioavailability,
    }
