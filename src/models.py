import json
from pathlib import Path

import joblib
import numpy as np

from src.chemistry import featurize, find_alerts, max_tanimoto

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BUNDLE_FILE = MODELS_DIR / "bundle.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"
ENDPOINTS = ("dili", "herg", "ames")


def select_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_models():
    if not BUNDLE_FILE.exists() or not METRICS_FILE.exists():
        raise FileNotFoundError(
            "Trained model missing. Run: python -m data.prepare --seed && python -m src.train"
        )
    return joblib.load(BUNDLE_FILE), json.loads(METRICS_FILE.read_text(encoding="utf-8"))


def predict_graph(smiles, checkpoints):
    import torch
    from chemprop import data, featurizers, models

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    dataset = data.MoleculeDataset([data.MoleculeDatapoint.from_smi(smiles)], featurizer)
    loader = data.build_dataloader(dataset, batch_size=1, shuffle=False, num_workers=0)
    device = select_device()
    scores = []
    for path in checkpoints:
        model = models.MPNN.load_from_checkpoint(path, map_location=device)
        model.eval()
        with torch.no_grad():
            for batch in loader:
                output = model(batch.bmg.to(device))
                scores.append(float(torch.sigmoid(output).reshape(-1)[0].cpu().item()))
    return float(np.mean(scores))


def predict_transformer(smiles, folders):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = select_device()
    scores = []
    for folder in folders:
        tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(folder, trust_remote_code=True).to(device)
        model.eval()
        encoded = tokenizer([smiles], padding=True, truncation=True, max_length=256, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logit = model(**inputs).logits.reshape(-1)[0]
            scores.append(float(torch.sigmoid(logit).cpu().item()))
    return float(np.mean(scores))


def branch_scores(endpoint_data, matrix, smiles):
    scores = {
        name: float(np.mean([model.predict_proba(matrix)[0, 1] for model in group]))
        for name, group in endpoint_data["branches"].items()
        if group
    }
    deep = endpoint_data["deep"]
    if deep["graph"]:
        scores["graph"] = predict_graph(smiles, deep["graph"])
    if deep["transformer"]:
        scores["transformer"] = predict_transformer(smiles, deep["transformer"])
    return scores


def calibrate(calibrator, score):
    clipped = float(np.clip(score, 1e-6, 1.0 - 1e-6))
    logit = np.log(clipped / (1.0 - clipped))
    return float(np.clip(calibrator.predict_proba([[logit]])[0, 1], 0.01, 0.99))


def blend(scores, weights, calibrator):
    values = list(scores.values())
    weight_sum = sum(weights[name] for name in scores if weights[name] > 0)
    if weight_sum:
        raw = sum(weights[name] * value for name, value in scores.items() if weights[name] > 0) / weight_sum
    else:
        raw = float(np.mean(values))
    spread = float(np.std(values)) if len(values) > 1 else 0.0
    return calibrate(calibrator, raw), spread


def domain_label(similarity):
    if similarity >= 0.40:
        return "In-Domain"
    if similarity >= 0.25:
        return "Borderline"
    return "Out-of-Domain"


def dose_shift(peak, reference, endpoint):
    ratio = np.log10(max(max(peak, 0.01) / max(reference, 0.5), 0.05))
    limits = {"dili": (0.22, -0.15, 0.45), "herg": (0.14, -0.10, 0.26), "ames": (0.08, -0.06, 0.18)}
    slope, lower, upper = limits[endpoint]
    return float(np.clip(slope * ratio, lower, upper))


def kidney_risk(curve, reference, alerts):
    ratio = max(curve["kidney_auc"], 0.1) / max(reference * 8.0, 5.0)
    score = 12.0 + 18.0 * np.clip(np.log10(max(ratio, 0.2)), -0.3, 1.8)
    if any(alert["endpoint"] == "kidney" for alert in alerts):
        score += 6.0
    return round(float(np.clip(score, 3.0, 96.0)), 1)


def predict_risk(smiles, mouse_curve, human_curve, bundle, entry=None):
    vector, bit_map, summary, fingerprint = featurize(smiles)
    matrix = vector.reshape(1, -1)
    alerts = find_alerts(smiles)
    reference = float(entry.get("therapeutic_cmax_uM", 15.0)) if entry else 15.0

    base_risk, branch_map, uncertainty, domain = {}, {}, {}, {}
    for endpoint in ENDPOINTS:
        endpoint_data = bundle["endpoints"][endpoint]
        scores = branch_scores(endpoint_data, matrix, smiles)
        calibrated, spread = blend(scores, endpoint_data["weights"], endpoint_data["calibrator"])
        similarity = max_tanimoto(fingerprint, endpoint_data["fingerprints"])
        base_risk[endpoint] = calibrated
        branch_map[endpoint] = {name: round(value * 100.0, 1) for name, value in scores.items()}
        uncertainty[endpoint] = round(spread * 100.0, 1)
        domain[endpoint] = {"similarity": round(similarity, 3), "status": domain_label(similarity)}

    def adjust(curve):
        results = {}
        for endpoint in ENDPOINTS:
            peak = curve["liver_peak"] if endpoint == "dili" else curve["blood_peak"]
            adjusted = np.clip(base_risk[endpoint] + dose_shift(peak, reference, endpoint), 0.02, 0.98)
            results[endpoint] = round(float(adjusted) * 100.0, 1)
        results["kidney"] = kidney_risk(curve, reference, alerts)
        return results

    mouse, human = adjust(mouse_curve), adjust(human_curve)
    labels = {"dili": "Liver (DILI)", "herg": "Heart (hERG)", "ames": "Mutagenicity (Ames)"}
    differences = [
        {"endpoint": labels[endpoint], "mouse": mouse[endpoint], "human": human[endpoint], "delta": round(human[endpoint] - mouse[endpoint], 1)}
        for endpoint in ENDPOINTS
        if abs(human[endpoint] - mouse[endpoint]) >= 15.0
    ]

    return {
        "features": vector,
        "bit_map": bit_map,
        "descriptors": summary,
        "alerts": alerts,
        "base_risk": {name: round(value * 100.0, 1) for name, value in base_risk.items()},
        "branch_scores": branch_map,
        "uncertainty": uncertainty,
        "domain": domain,
        "mouse": mouse,
        "human": human,
        "differences": differences,
        "difference_reason": "Driven by simulated Mouse vs Human allometric PK exposure only.",
    }


def risk_tier(score):
    if score < 35.0:
        return "Low", "#16a34a"
    if score < 65.0:
        return "Moderate", "#eab308"
    return "High", "#dc2626"
