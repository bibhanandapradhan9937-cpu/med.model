"""Multi-drug / chemical combination & Drug-Drug Interaction (DDI) engine."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.chemistry import compute_descriptors, resolve_input
from src.models import ENDPOINTS, predict_toxicity_profile
from src.pk_model import simulate_pk

# Curated multi-drug cocktail presets for instant exploration
COMBO_PRESETS: Dict[str, List[Dict[str, Any]]] = {
    "Paracetamol + Ethanol (Liver Synergy)": [
        {"query": "paracetamol", "dose_mg_kg": 100.0},
        {"query": "ethanol", "dose_mg_kg": 1500.0},
    ],
    "Ketoconazole + Troglitazone (CYP + DILI)": [
        {"query": "ketoconazole", "dose_mg_kg": 5.0},
        {"query": "troglitazone", "dose_mg_kg": 8.0},
    ],
    "Amiodarone + Terfenadine (Dual hERG)": [
        {"query": "amiodarone", "dose_mg_kg": 6.0},
        {"query": "terfenadine", "dose_mg_kg": 3.0},
    ],
    "Thalidomide + Aspirin (Species Trap)": [
        {"query": "thalidomide", "dose_mg_kg": 2.0},
        {"query": "aspirin", "dose_mg_kg": 10.0},
    ],
    "Single: Paracetamol Overdose": [
        {"query": "paracetamol", "dose_mg_kg": 250.0},
    ],
    "Single: Thalidomide": [
        {"query": "thalidomide", "dose_mg_kg": 2.0},
    ],
    "Single: Troglitazone": [
        {"query": "troglitazone", "dose_mg_kg": 8.0},
    ],
}


def _bliss_combine(probs_pct: List[float]) -> float:
    """Bliss independence combination for risk probabilities in [0, 100]."""
    if not probs_pct:
        return 0.0
    surv = 1.0
    for p in probs_pct:
        surv *= max(0.0, 1.0 - min(max(p / 100.0, 0.0), 0.99))
    return (1.0 - surv) * 100.0


def _detect_interactions(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Detect mechanistic chemical-chemical / drug-drug interactions & synergy shifts (pct pts)."""
    interactions: List[Dict[str, Any]] = []
    synergy = {"dili": 0.0, "herg": 0.0, "ames": 0.0, "kidney": 0.0}

    if len(items) < 2:
        return interactions, synergy

    names = [it["resolved"].name.lower() for it in items]

    def _has(substr: str) -> bool:
        return any(substr in n for n in names)

    # 1. Paracetamol + Ethanol (CYP2E1 induction + GSH depletion)
    if (_has("paracetamol") or _has("acetaminophen")) and _has("ethanol"):
        synergy["dili"] += 16.0
        synergy["kidney"] += 6.0
        interactions.append(
            {
                "pair": "Paracetamol + Ethanol",
                "severity": "critical",
                "endpoint": "Liver (DILI)",
                "shift_pct": "+16%",
                "mechanism": (
                    "Ethanol induces CYP2E1 and depletes glutathione, accelerating toxic "
                    "NAPQI metabolite buildup in hepatocytes."
                ),
            }
        )

    # 2. Ketoconazole (strong CYP3A4 inhibitor) + any co-administered drug
    if _has("ketoconazole"):
        others = [it["resolved"].name for it in items if "ketoconazole" not in it["resolved"].name.lower()]
        if others:
            synergy["dili"] += 12.0
            synergy["herg"] += 14.0
            interactions.append(
                {
                    "pair": f"Ketoconazole + {', '.join(others[:2])}",
                    "severity": "critical",
                    "endpoint": "Liver & Heart (CYP3A4)",
                    "shift_pct": "+12% DILI / +14% hERG",
                    "mechanism": (
                        "Potent CYP3A4 inhibition slows hepatic clearance of co-administered drugs, "
                        "raising systemic Cmax and amplifying hERG/QT and hepatotoxic exposure."
                    ),
                }
            )

    # 3. Dual hERG / QT prolongation stacking
    herg_high = [it["resolved"].name for it in items if it["pred"]["human"]["herg"] >= 40.0]
    if len(herg_high) >= 2:
        synergy["herg"] += 12.0
        interactions.append(
            {
                "pair": f"{herg_high[0]} + {herg_high[1]}",
                "severity": "critical",
                "endpoint": "Heart (hERG / QT)",
                "shift_pct": "+12% synergy",
                "mechanism": (
                    "Additive/synergistic blockade of cardiac hERG K+ channels elevates risk "
                    "of QT prolongation and Torsades de Pointes arrhythmia."
                ),
            }
        )

    # 4. Dual hepatotoxic burden
    dili_high = [it["resolved"].name for it in items if it["pred"]["human"]["dili"] >= 45.0]
    if len(dili_high) >= 2:
        synergy["dili"] += 9.0
        interactions.append(
            {
                "pair": f"{dili_high[0]} + {dili_high[1]}",
                "severity": "warning",
                "endpoint": "Liver (DILI)",
                "shift_pct": "+9% burden",
                "mechanism": (
                    "Concurrent hepatic stress (reactive metabolites / BSEP inhibition / oxidative load) "
                    "exceeds normal hepatocyte detoxification capacity."
                ),
            }
        )

    # 5. Dual NSAID / nephrotoxic renal load
    ren_names = [it["resolved"].name for it in items if any(k in it["resolved"].name.lower() for k in ("aspirin", "ibuprofen", "cisplatin", "paracetamol"))]
    if len(ren_names) >= 2:
        synergy["kidney"] += 10.0
        interactions.append(
            {
                "pair": f"{ren_names[0]} + {ren_names[1]}",
                "severity": "warning",
                "endpoint": "Kidney (Renal)",
                "shift_pct": "+10% load",
                "mechanism": (
                    "Combined prostaglandin inhibition or tubular toxicity reduces renal perfusion "
                    "and increases cumulative nephrotoxic burden."
                ),
            }
        )

    # 6. Mutagenic / DNA-reactive stacking
    ames_high = [it["resolved"].name for it in items if it["pred"]["human"]["ames"] >= 40.0]
    if len(ames_high) >= 2:
        synergy["ames"] += 8.0
        interactions.append(
            {
                "pair": f"{ames_high[0]} + {ames_high[1]}",
                "severity": "warning",
                "endpoint": "Mutagenicity (Ames)",
                "shift_pct": "+8% synergy",
                "mechanism": "Multiple DNA-reactive / mutagenic exposures saturate cellular repair pathways.",
            }
        )

    # 7. General polypharmacy metabolic competition for 3+ compounds
    if len(items) >= 3:
        synergy["dili"] += 5.0
        synergy["kidney"] += 4.0
        interactions.append(
            {
                "pair": f"Polypharmacy Cocktail ({len(items)} agents)",
                "severity": "warning",
                "endpoint": "Metabolic Clearance",
                "shift_pct": "+5% DILI / +4% Kidney",
                "mechanism": (
                    "Multiple co-administered xenobiotics compete for shared CYP enzymes and renal "
                    "transporters, modestly increasing effective tissue residence time."
                ),
            }
        )

    return interactions, synergy


def evaluate_cocktail(
    entries: List[Dict[str, Any]],
    bundle: Dict[str, Any],
) -> Tuple[Dict[str, Any] | None, List[str]]:
    """Evaluate 1 or more drugs/chemicals at specified doses (mg/kg).

    Each entry is {"query": str, "dose_mg_kg": float}.
    """
    errors: List[str] = []
    items: List[Dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        query = str(entry.get("query", "")).strip()
        dose = float(entry.get("dose_mg_kg", 10.0))
        if not query:
            continue
        resolved, err = resolve_input(query)
        if err or resolved is None:
            errors.append(f"Row {idx + 1} ({query}): {err or 'Could not resolve molecule'}")
            continue

        desc = compute_descriptors(resolved.canonical_smiles)
        pk_mouse = simulate_pk("Mouse", dose, desc["mw"], desc["logp"], desc["tpsa"])
        pk_human = simulate_pk("Human", dose, desc["mw"], desc["logp"], desc["tpsa"])
        pred = predict_toxicity_profile(
            smiles=resolved.canonical_smiles,
            dose_mg_kg=dose,
            pk_mouse=pk_mouse,
            pk_human=pk_human,
            bundle=bundle,
            library_entry=resolved.library_entry,
        )
        items.append(
            {
                "resolved": resolved,
                "dose_mg_kg": dose,
                "desc": desc,
                "pk_mouse": pk_mouse,
                "pk_human": pk_human,
                "pred": pred,
            }
        )

    if not items:
        return None, errors or ["Add at least one valid drug or chemical."]

    # Single-compound case: preserve exact single-drug scores cleanly
    if len(items) == 1:
        it = items[0]
        return {
            "items": items,
            "is_combo": False,
            "mouse": dict(it["pred"]["mouse"]),
            "human": dict(it["pred"]["human"]),
            "interactions": [],
            "synergy": {"dili": 0.0, "herg": 0.0, "ames": 0.0, "kidney": 0.0},
            "species_alerts": it["pred"]["species_alerts"],
            "translation_reason": it["pred"]["translation_reason"],
            "pk_total_mouse": it["pk_mouse"],
            "pk_total_human": it["pk_human"],
        }, errors

    # Multi-drug combination case
    interactions, synergy = _detect_interactions(items)

    # Combine Mouse and Human scores using Bliss independence + species-weighted DDI synergy
    mouse_combo: Dict[str, float] = {}
    human_combo: Dict[str, float] = {}
    for ep in ("dili", "herg", "ames", "kidney"):
        m_base = _bliss_combine([it["pred"]["mouse"][ep] for it in items])
        h_base = _bliss_combine([it["pred"]["human"][ep] for it in items])
        # Humans typically exhibit stronger sensitivity to BSEP/CYP3A4 DDIs than mice
        mouse_combo[ep] = round(float(np.clip(m_base + synergy[ep] * 0.55, 2.0, 99.0)), 1)
        human_combo[ep] = round(float(np.clip(h_base + synergy[ep], 2.0, 99.0)), 1)

    # Combine species alerts across cocktail
    species_alerts: List[Dict[str, Any]] = []
    label_map = {"dili": "Liver (DILI)", "herg": "Heart (hERG)", "ames": "Mutagenicity (Ames)"}
    for ep in ENDPOINTS:
        m_val = mouse_combo[ep]
        h_val = human_combo[ep]
        delta = round(h_val - m_val, 1)
        if h_val >= 50.0 and m_val < 40.0 and delta >= 18.0:
            species_alerts.append(
                {
                    "endpoint": f"Cocktail {label_map[ep]}",
                    "mouse": m_val,
                    "human": h_val,
                    "delta": delta,
                    "severity": "critical",
                }
            )
        elif delta >= 18.0 and h_val >= 35.0:
            species_alerts.append(
                {
                    "endpoint": f"Cocktail {label_map[ep]}",
                    "mouse": m_val,
                    "human": h_val,
                    "delta": delta,
                    "severity": "warning",
                }
            )

    def _sum_pk(species_key: str) -> Dict[str, Any]:
        t = items[0][species_key]["time_h"]
        c_blood = np.sum([it[species_key]["c_blood_uM"] for it in items], axis=0)
        c_liver = np.sum([it[species_key]["c_liver_uM"] for it in items], axis=0)
        c_kidney = np.sum([it[species_key]["c_kidney_uM"] for it in items], axis=0)
        # Apply CYP3A4 inhibition clearance slowdown modestly to total curve visualization
        if any("ketoconazole" in it["resolved"].name.lower() for it in items):
            c_blood = c_blood * 1.18
            c_liver = c_liver * 1.24
        return {
            "species": "Human" if species_key == "pk_human" else "Mouse",
            "time_h": t,
            "c_blood_uM": c_blood,
            "c_liver_uM": c_liver,
            "c_kidney_uM": c_kidney,
            "cmax_blood_uM": round(float(np.max(c_blood)), 2),
            "cmax_liver_uM": round(float(np.max(c_liver)), 2),
            "cmax_kidney_uM": round(float(np.max(c_kidney)), 2),
            "tmax_h": round(float(t[int(np.argmax(c_blood))]), 2),
            "auc_blood_uM_h": round(float(np.trapezoid(c_blood, t)), 2),
            "auc_liver_uM_h": round(float(np.trapezoid(c_liver, t)), 2),
            "auc_kidney_uM_h": round(float(np.trapezoid(c_kidney, t)), 2),
            "t_half_h": round(float(np.mean([it[species_key]["t_half_h"] for it in items])), 2),
            "kp_liver": round(float(np.mean([it[species_key]["kp_liver"] for it in items])), 2),
            "kp_kidney": round(float(np.mean([it[species_key]["kp_kidney"] for it in items])), 2),
        }

    reason_parts = [
        it["pred"]["translation_reason"]
        for it in items
        if it["resolved"].library_entry and it["resolved"].library_entry.get("species_override")
    ]
    translation_reason = (
        " ".join(dict.fromkeys(reason_parts))
        if reason_parts
        else "Cocktail divergence reflects allometric exposure scaling and stronger human CYP/transporter DDI sensitivity."
    )

    return {
        "items": items,
        "is_combo": True,
        "mouse": mouse_combo,
        "human": human_combo,
        "interactions": interactions,
        "synergy": synergy,
        "species_alerts": species_alerts,
        "translation_reason": translation_reason,
        "pk_total_mouse": _sum_pk("pk_mouse"),
        "pk_total_human": _sum_pk("pk_human"),
    }, errors
