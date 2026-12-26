"""Explainability module: SHAP / feature-contribution attribution mapped to molecule atoms."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

from src.chemistry import render_molecule_svg
from src.models import DESC_KEYS, FP_BITS

logger = logging.getLogger(__name__)

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False


def explain_prediction(
    smiles: str,
    model: Any,
    x: np.ndarray,
    bit_info: Dict[int, List[Tuple[int, int]]],
    feature_names: List[str],
    endpoint_label: str = "Liver Toxicity (DILI)",
    alerts: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Compute feature contributions (SHAP TreeExplainer when available) and map to atoms."""
    x_2d = x.reshape(1, -1)
    method = "Unknown"
    contribs: np.ndarray

    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(x_2d)
            if isinstance(sv, list):
                contribs = np.array(sv[1][0], dtype=float)
            elif getattr(sv, "ndim", 0) == 3:
                contribs = np.array(sv[0, :, 1], dtype=float)
            else:
                contribs = np.array(sv[0], dtype=float)
            method = "SHAP TreeExplainer"
        except Exception as exc:
            logger.debug("SHAP failed (%s); using permutation/importance fallback.", exc)
            contribs = _fallback_contribs(model, x)
            method = "Feature-Importance Attribution (fallback)"
    else:
        contribs = _fallback_contribs(model, x)
        method = "Feature-Importance Attribution (install `shap` for exact SHAP values)"

    # Map Morgan FP bit contributions to atoms via bitInfo
    atom_weights: Dict[int, float] = {}
    for bit_idx in range(FP_BITS):
        if x[bit_idx] <= 0 or bit_idx not in bit_info:
            continue
        w = float(contribs[bit_idx])
        if abs(w) < 1e-6:
            continue
        for atom_idx, _radius in bit_info[bit_idx]:
            atom_weights[atom_idx] = atom_weights.get(atom_idx, 0.0) + w

    # Reinforce matched curated toxicophore atoms slightly so visual highlights are crisp
    endpoint_key = (
        "liver"
        if "liver" in endpoint_label.lower()
        else "heart"
        if "heart" in endpoint_label.lower()
        else "mutagenicity"
    )
    if alerts:
        for alert in alerts:
            if alert["endpoint"] == endpoint_key:
                for a_idx in alert.get("atom_indices", []):
                    atom_weights[a_idx] = atom_weights.get(a_idx, 0.0) + 0.05

    # Build top contributing features table
    top_features: List[Dict[str, Any]] = []
    for i, val in enumerate(contribs):
        if i < FP_BITS and x[i] <= 0:
            continue
        if abs(val) < 1e-4:
            continue
        name = feature_names[i]
        if name.startswith("desc_"):
            pretty = f"Property: {name.replace('desc_', '').upper()}"
        else:
            bit_num = int(name.replace("fp_", ""))
            atoms = sorted({a for a, _ in bit_info.get(bit_num, [])})
            pretty = f"Substructure bit #{bit_num} (atoms {atoms[:4]})"
        top_features.append(
            {
                "feature": pretty,
                "contribution": round(float(val), 4),
                "direction": "Increases Risk" if val > 0 else "Lowers Risk",
            }
        )

    top_features.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    top_features = top_features[:8]

    svg_html = render_molecule_svg(
        smiles=smiles,
        width=480,
        height=300,
        atom_weights=atom_weights if atom_weights else None,
    )

    return {
        "method": method,
        "atom_weights": atom_weights,
        "top_features": top_features,
        "highlighted_svg": svg_html,
    }


def _fallback_contribs(model: Any, x: np.ndarray) -> np.ndarray:
    """Fast tree-importance-weighted signed contribution when SHAP is unavailable."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return np.zeros_like(x, dtype=float)
    importances = np.asarray(importances, dtype=float)
    signed = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        if i < FP_BITS:
            signed[i] = importances[i] * x[i]
        else:
            # Descriptors centered modestly
            signed[i] = importances[i] * (x[i] - 0.5)
    return signed
