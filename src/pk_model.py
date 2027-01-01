"""3-compartment physiologically-informed PK ODE simulation using SciPy.

Compartments:
  - Gut depot (A_gut, umol): oral absorption depot
  - Blood / Central (C_blood, uM): systemic circulation
  - Liver (C_liver, uM): hepatic perfusion + metabolic clearance
  - Kidney (C_kidney, uM): renal perfusion + excretion
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class SpeciesPhysiology:
    name: str
    body_weight_kg: float
    v_blood_L: float       # Central blood volume (L)
    v_liver_L: float       # Liver volume (L)
    v_kidney_L: float      # Kidney volume (L)
    q_liver_L_h: float     # Hepatic blood flow (L/h)
    q_kidney_L_h: float    # Renal blood flow (L/h)
    ka_h: float            # Oral absorption rate constant (1/h)
    bioavailability: float # Oral bioavailability fraction F
    cl_hep_base_L_h: float # Baseline hepatic intrinsic clearance (L/h)
    cl_ren_base_L_h: float # Baseline renal clearance (L/h)


SPECIES_PARAMS: Dict[str, SpeciesPhysiology] = {
    "Mouse": SpeciesPhysiology(
        name="Mouse",
        body_weight_kg=0.025,
        v_blood_L=0.0020,
        v_liver_L=0.0014,
        v_kidney_L=0.00035,
        q_liver_L_h=0.11,
        q_kidney_L_h=0.075,
        ka_h=1.8,
        bioavailability=0.72,
        cl_hep_base_L_h=0.045,
        cl_ren_base_L_h=0.022,
    ),
    "Human": SpeciesPhysiology(
        name="Human",
        body_weight_kg=70.0,
        v_blood_L=5.2,
        v_liver_L=1.6,
        v_kidney_L=0.31,
        q_liver_L_h=90.0,
        q_kidney_L_h=72.0,
        ka_h=1.1,
        bioavailability=0.78,
        cl_hep_base_L_h=24.0,
        cl_ren_base_L_h=7.2,
    ),
}


def _partition_coefficients(logp: float, tpsa: float) -> Tuple[float, float]:
    """Estimate tissue-to-blood partition coefficients (Kp_liver, Kp_kidney)."""
    # Lipophilic compounds concentrate more in liver; polar ones in kidney
    kp_liver = float(np.clip(1.0 + 0.55 * max(-0.5, logp) + 0.015 * max(0.0, 90.0 - tpsa), 0.6, 8.5))
    kp_kidney = float(np.clip(0.9 + 0.22 * max(-0.5, logp) + 0.012 * min(120.0, tpsa), 0.5, 4.5))
    return kp_liver, kp_kidney


def simulate_pk(
    species: str,
    dose_mg_kg: float,
    mw: float,
    logp: float,
    tpsa: float,
    duration_h: float = 24.0,
    n_points: int = 241,
) -> Dict[str, object]:
    """Run ODE simulation for Blood, Liver, and Kidney concentration vs time (uM)."""
    phys = SPECIES_PARAMS[species]
    mw_safe = max(mw, 50.0)

    # Convert dose (mg/kg) -> absorbed molar dose (umol)
    dose_mg = max(dose_mg_kg, 0.01) * phys.body_weight_kg
    dose_umol = (dose_mg / mw_safe) * 1000.0 * phys.bioavailability

    kp_liver, kp_kidney = _partition_coefficients(logp, tpsa)

    # Adjust hepatic vs renal clearance with physicochemical properties
    hep_factor = float(np.clip(0.65 + 0.25 * max(-1.0, logp), 0.3, 2.2))
    ren_factor = float(np.clip(1.4 - 0.20 * max(-1.0, logp) + 0.004 * min(120.0, tpsa), 0.25, 2.5))

    cl_hep = phys.cl_hep_base_L_h * hep_factor
    cl_ren = phys.cl_ren_base_L_h * ren_factor

    # Adjust effective central volume for tissue distribution (lipophilic -> larger Vd)
    vd_mult = float(np.clip(1.0 + 0.5 * max(0.0, logp), 1.0, 5.5))
    v_b = phys.v_blood_L * vd_mult
    v_l = phys.v_liver_L
    v_k = phys.v_kidney_L
    q_l = phys.q_liver_L_h
    q_k = phys.q_kidney_L_h
    ka = phys.ka_h

    def ode_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        a_gut, c_b, c_l, c_k = y
        d_gut = -ka * a_gut
        flux_l = q_l * (c_b - c_l / kp_liver)
        flux_k = q_k * (c_b - c_k / kp_kidney)
        d_cb = (ka * a_gut - flux_l - flux_k) / v_b
        d_cl = (flux_l - cl_hep * (c_l / kp_liver)) / v_l
        d_ck = (flux_k - cl_ren * (c_k / kp_kidney)) / v_k
        return np.array([d_gut, d_cb, d_cl, d_ck], dtype=float)

    t_eval = np.linspace(0.0, duration_h, n_points)
    y0 = np.array([dose_umol, 0.0, 0.0, 0.0], dtype=float)

    sol = solve_ivp(
        ode_rhs,
        (0.0, duration_h),
        y0,
        t_eval=t_eval,
        method="Radau",
        rtol=1e-6,
        atol=1e-9,
    )

    c_blood = np.maximum(sol.y[1], 0.0)
    c_liver = np.maximum(sol.y[2], 0.0)
    c_kidney = np.maximum(sol.y[3], 0.0)

    # Summary PK metrics
    cmax_blood = float(np.max(c_blood))
    cmax_liver = float(np.max(c_liver))
    cmax_kidney = float(np.max(c_kidney))
    tmax_h = float(sol.t[int(np.argmax(c_blood))])
    auc_blood = float(np.trapezoid(c_blood, sol.t))
    auc_liver = float(np.trapezoid(c_liver, sol.t))
    auc_kidney = float(np.trapezoid(c_kidney, sol.t))

    # Estimate terminal half-life from descending tail (between 60% and 95% of time)
    t_half_h = _estimate_half_life(sol.t, c_blood)

    return {
        "species": species,
        "time_h": sol.t,
        "c_blood_uM": c_blood,
        "c_liver_uM": c_liver,
        "c_kidney_uM": c_kidney,
        "cmax_blood_uM": round(cmax_blood, 2),
        "cmax_liver_uM": round(cmax_liver, 2),
        "cmax_kidney_uM": round(cmax_kidney, 2),
        "tmax_h": round(tmax_h, 2),
        "auc_blood_uM_h": round(auc_blood, 2),
        "auc_liver_uM_h": round(auc_liver, 2),
        "auc_kidney_uM_h": round(auc_kidney, 2),
        "t_half_h": round(t_half_h, 2),
        "kp_liver": round(kp_liver, 2),
        "kp_kidney": round(kp_kidney, 2),
        "cl_hep_L_h": round(cl_hep, 4),
        "cl_ren_L_h": round(cl_ren, 4),
        "bioavailability": phys.bioavailability,
    }


def _estimate_half_life(t: np.ndarray, c: np.ndarray) -> float:
    peak_idx = int(np.argmax(c))
    if peak_idx >= len(t) - 5:
        return float(t[-1])
    t_tail = t[peak_idx + 1 :]
    c_tail = c[peak_idx + 1 :]
    mask = c_tail > max(float(c[peak_idx]) * 0.02, 1e-6)
    if np.sum(mask) < 4:
        return 0.0
    slope, _ = np.polyfit(t_tail[mask], np.log(c_tail[mask]), 1)
    if slope >= -1e-5:
        return float(t[-1])
    return float(np.log(2.0) / (-slope))
