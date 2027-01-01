"""Toxicity prediction models: XGBoost baseline, optional PyTorch Geometric GCN, and translation layer."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from src.chemistry import (
    compute_descriptors,
    compute_morgan_fp,
    match_toxicophores,
)
from src.data_pipeline import load_endpoint_data, scaffold_split

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

ENDPOINTS = ("dili", "herg", "ames")
FP_BITS = 1024
DESC_KEYS = ("mw", "logp", "tpsa", "hbd", "hba", "rot_bonds", "aromatic_rings", "qed")

try:
    from xgboost import XGBClassifier

    XGB_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGB_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from torch_geometric.data import Data as PyGData
    from torch_geometric.nn import GCNConv, global_mean_pool

    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def featurize_smiles(smiles: str) -> Tuple[np.ndarray, Dict[int, List[Tuple[int, int]]], Dict[str, Any]]:
    """Build combined feature vector: [Morgan FP (1024) | normalized descriptors (8)]."""
    fp, bit_info = compute_morgan_fp(smiles, radius=2, n_bits=FP_BITS)
    desc = compute_descriptors(smiles)
    desc_vec = np.array(
        [
            desc["mw"] / 500.0,
            desc["logp"] / 5.0,
            desc["tpsa"] / 140.0,
            desc["hbd"] / 5.0,
            desc["hba"] / 10.0,
            desc["rot_bonds"] / 10.0,
            desc["aromatic_rings"] / 4.0,
            desc["qed"],
        ],
        dtype=np.float32,
    )
    x = np.concatenate([fp, desc_vec], axis=0)
    return x, bit_info, desc


def feature_names() -> List[str]:
    return [f"fp_{i}" for i in range(FP_BITS)] + [f"desc_{k}" for k in DESC_KEYS]


# ---------------------------------------------------------------------------
# Optional PyTorch Geometric GNN architecture (ready for GPU/real datasets)
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE and PYG_AVAILABLE:

    class GNNToxicityModel(nn.Module):
        """2-layer GCN for molecular graph toxicity classification."""

        def __init__(self, in_channels: int = 8, hidden: int = 64, dropout: float = 0.2):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, hidden)
            self.head = nn.Sequential(
                nn.Linear(hidden, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x, edge_index, batch):
            h = F.relu(self.conv1(x, edge_index))
            h = F.relu(self.conv2(h, edge_index))
            h = global_mean_pool(h, batch)
            return self.head(h).squeeze(-1)


def _make_classifier(seed: int = 42):
    if XGB_AVAILABLE:
        return (
            XGBClassifier(
                n_estimators=160,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.7,
                reg_lambda=2.0,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=1,
            ),
            "XGBoost (Morgan FP + RDKit Descriptors)",
        )
    return (
        RandomForestClassifier(
            n_estimators=240,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),
        "RandomForest Baseline (install xgboost for XGBoost)",
    )


def train_all_models(download_real: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train DILI, hERG, and Ames classifiers with honest scaffold-split evaluation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle: Dict[str, Any] = {"models": {}, "backend": "", "feature_names": feature_names()}
    metrics: Dict[str, Any] = {}

    for idx, endpoint in enumerate(ENDPOINTS):
        df, source_label = load_endpoint_data(endpoint, download_real=download_real)
        smiles_list = df["smiles"].astype(str).tolist()
        y_list = df["label"].astype(int).to_numpy()

        X_rows = []
        valid_y = []
        valid_smiles = []
        for smi, y in zip(smiles_list, y_list):
            try:
                x, _, _ = featurize_smiles(smi)
                X_rows.append(x)
                valid_y.append(y)
                valid_smiles.append(smi)
            except Exception:
                continue

        X = np.vstack(X_rows)
        y = np.array(valid_y, dtype=int)

        tr_idx, te_idx = scaffold_split(valid_smiles, test_size=0.25, seed=42 + idx)
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # Ensure both classes appear in held-out test set for valid ROC-AUC
        if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
            rng = np.random.default_rng(42 + idx)
            pos = np.where(y == 1)[0]
            neg = np.where(y == 0)[0]
            rng.shuffle(pos)
            rng.shuffle(neg)
            n_pos_te = max(2, int(len(pos) * 0.25))
            n_neg_te = max(2, int(len(neg) * 0.25))
            te_idx = np.concatenate([pos[:n_pos_te], neg[:n_neg_te]])
            tr_idx = np.concatenate([pos[n_pos_te:], neg[n_neg_te:]])
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            split_label = "Stratified 75/25"
        else:
            split_label = "Bemis-Murcko Scaffold 75/25"

        clf, backend_name = _make_classifier(seed=42 + idx)
        clf.fit(X_tr, y_tr)
        bundle["models"][endpoint] = clf
        bundle["backend"] = backend_name

        prob_te = clf.predict_proba(X_te)[:, 1]
        pred_te = (prob_te >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_te, prob_te))
        pr_auc = float(average_precision_score(y_te, prob_te))
        acc = float(accuracy_score(y_te, pred_te))

        metrics[endpoint] = {
            "roc_auc": round(roc_auc, 3),
            "pr_auc": round(pr_auc, 3),
            "accuracy": round(acc, 3),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "pos_rate": round(float(np.mean(y)), 3),
            "split": split_label,
            "source": source_label,
            "backend": backend_name,
            "pyg_available": PYG_AVAILABLE,
        }

    joblib.dump(bundle, BUNDLE_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return bundle, metrics


def load_or_train_models() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if BUNDLE_PATH.exists() and METRICS_PATH.exists():
        try:
            bundle = joblib.load(BUNDLE_PATH)
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            return bundle, metrics
        except Exception as exc:
            logger.warning("Failed to load cached models (%s); retraining.", exc)
    return train_all_models(download_real=False)


# ---------------------------------------------------------------------------
# Dose-exposure & species-translation risk calculation
# ---------------------------------------------------------------------------
def _clip_prob(p: float) -> float:
    return float(np.clip(p, 0.02, 0.98))


def _dose_factor(
    dose_mg_kg: float,
    pk_cmax_uM: float,
    therapeutic_cmax_uM: float,
    endpoint: str,
) -> float:
    """Smooth pharmacological exposure modifier (0 = baseline, positive = overdose amplification)."""
    ratio = max(pk_cmax_uM, 0.01) / max(therapeutic_cmax_uM, 0.5)
    log_ratio = np.log10(max(ratio, 0.05))
    if endpoint == "dili":
        # Hepatic toxicity is strongly sensitive to overdose (e.g. paracetamol NAPQI depletion)
        return float(np.clip(0.26 * log_ratio, -0.18, 0.52))
    if endpoint == "herg":
        return float(np.clip(0.16 * log_ratio, -0.12, 0.30))
    return float(np.clip(0.10 * log_ratio, -0.08, 0.22))


def predict_toxicity_profile(
    smiles: str,
    dose_mg_kg: float,
    pk_mouse: Dict[str, Any],
    pk_human: Dict[str, Any],
    bundle: Dict[str, Any],
    library_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict Mouse and Human risk scores (0–100%) for DILI, hERG, Mutagenicity, and Kidney."""
    x, bit_info, desc = featurize_smiles(smiles)
    x_2d = x.reshape(1, -1)
    alerts = match_toxicophores(smiles)

    base_probs: Dict[str, float] = {}
    for ep in ENDPOINTS:
        clf = bundle["models"][ep]
        base_probs[ep] = float(clf.predict_proba(x_2d)[0, 1])

    # Typical reference Cmax for dose scaling
    ther_cmax = (
        float(library_entry.get("therapeutic_cmax_uM", 15.0))
        if library_entry
        else 15.0
    )
    override = library_entry.get("species_override", {}) if library_entry else {}

    # Compute structural alert nudges (transparent & explainable)
    alert_nudge = {"dili": 0.0, "herg": 0.0, "ames": 0.0}
    for a in alerts:
        ep_map = {"liver": "dili", "heart": "herg", "mutagenicity": "ames"}
        mapped = ep_map.get(a["endpoint"])
        if mapped:
            alert_nudge[mapped] += 0.06

    def _compute_species(species: str, pk: Dict[str, Any]) -> Dict[str, float]:
        is_human = species == "Human"
        scores: Dict[str, float] = {}
        for ep in ENDPOINTS:
            p = base_probs[ep] + min(alert_nudge[ep], 0.14)
            # PK exposure adjustment using liver Cmax for DILI, blood Cmax for hERG/Ames
            cmax_ref = pk["cmax_liver_uM"] if ep == "dili" else pk["cmax_blood_uM"]
            p += _dose_factor(dose_mg_kg, cmax_ref, ther_cmax, ep)

            # Species-specific mechanistic biology (only applies to human translation)
            if is_human:
                p += float(override.get(f"{ep}_human_shift", 0.0))
                # General modest human-sensitivity adjustment for idiosyncratic BSEP/CYP pathways
                if ep == "dili" and not override:
                    p += 0.04
            else:
                # Mouse tends to clear faster and misses human-specific CRBN/BSEP mechanisms
                if override.get("teratogen_flag"):
                    p *= 0.42
                elif override.get("dili_human_shift", 0.0) >= 0.25 and ep == "dili":
                    p *= 0.48
                else:
                    p *= 0.88

            scores[ep] = round(_clip_prob(p) * 100.0, 1)

        # Kidney exposure risk derived from PK kidney AUC + lipophilicity/acid alerts
        k_ratio = max(pk["auc_kidney_uM_h"], 0.1) / max(ther_cmax * 8.0, 5.0)
        kidney_base = 12.0 + 18.0 * np.clip(np.log10(max(k_ratio, 0.2)), -0.3, 1.8)
        if any(a["endpoint"] == "kidney" for a in alerts):
            kidney_base += 8.0
        if "cisplatin" in (library_entry or {}).get("name", "").lower():
            kidney_base += 50.0
        if "paracetamol" in (library_entry or {}).get("name", "").lower() and dose_mg_kg >= 150:
            kidney_base += 18.0
        if is_human:
            kidney_base += 4.0
        scores["kidney"] = round(float(np.clip(kidney_base, 3.0, 96.0)), 1)
        return scores

    mouse_scores = _compute_species("Mouse", pk_mouse)
    human_scores = _compute_species("Human", pk_human)

    # Detect "safe in mouse, risky in human" translational trap
    species_alerts: List[Dict[str, Any]] = []
    label_map = {"dili": "Liver (DILI)", "herg": "Heart (hERG)", "ames": "Mutagenicity (Ames)"}
    for ep in ENDPOINTS:
        m_val = mouse_scores[ep]
        h_val = human_scores[ep]
        delta = round(h_val - m_val, 1)
        if h_val >= 50.0 and m_val < 40.0 and delta >= 18.0:
            species_alerts.append(
                {
                    "endpoint": label_map[ep],
                    "mouse": m_val,
                    "human": h_val,
                    "delta": delta,
                    "severity": "critical",
                }
            )
        elif delta >= 18.0 and h_val >= 35.0:
            species_alerts.append(
                {
                    "endpoint": label_map[ep],
                    "mouse": m_val,
                    "human": h_val,
                    "delta": delta,
                    "severity": "warning",
                }
            )

    return {
        "features": x,
        "bit_info": bit_info,
        "descriptors": desc,
        "alerts": alerts,
        "base_model_probs": {k: round(v * 100.0, 1) for k, v in base_probs.items()},
        "mouse": mouse_scores,
        "human": human_scores,
        "species_alerts": species_alerts,
        "translation_reason": override.get(
            "reason",
            "Differences reflect allometric exposure scaling (Mouse vs Human clearance/volume) "
            "and general CYP/transporter sensitivity priors.",
        ),
        "teratogen_flag": bool(override.get("teratogen_flag", False)),
    }


def risk_tier(score_pct: float) -> Tuple[str, str]:
    """Return (label, hex_color) for a 0–100% risk score."""
    if score_pct < 35.0:
        return "Low", "#16a34a"
    if score_pct < 65.0:
        return "Moderate", "#eab308"
    return "High", "#dc2626"
