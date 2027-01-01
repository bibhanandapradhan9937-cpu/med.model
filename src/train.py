import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data.prepare import load_dataset
from src.models import BUNDLE_FILE, ENDPOINTS, METRICS_FILE, MODELS_DIR, select_device

TRANSFORMER_MODEL = "DeepChem/ChemBERTa-77M-MTR"

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


def has_deep():
    for package in ("torch", "transformers", "chemprop", "lightning"):
        try:
            __import__(package)
        except ImportError:
            return False
    return True


def build_models(seed=42):
    models = {
        "xgboost": XGBClassifier(
            n_estimators=260,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=2.5,
            min_child_weight=2,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ),
        "trees": ExtraTreesClassifier(
            n_estimators=320,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=5.0, max_iter=1000, class_weight="balanced", random_state=seed),
        ),
    }
    if LGBMClassifier is not None:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=260,
            learning_rate=0.05,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    return models


def train_graph(train_smiles, train_labels, valid_smiles, valid_labels, folder, epochs=25, seed=42):
    import torch
    from chemprop import data, featurizers, models, nn
    from lightning import pytorch as lightning

    torch.manual_seed(seed)
    lightning.seed_everything(seed, workers=True)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    train_points = [data.MoleculeDatapoint.from_smi(smiles, [float(label)]) for smiles, label in zip(train_smiles, train_labels)]
    valid_points = [data.MoleculeDatapoint.from_smi(smiles, [float(label)]) for smiles, label in zip(valid_smiles, valid_labels)]
    train_loader = data.build_dataloader(data.MoleculeDataset(train_points, featurizer), batch_size=32, shuffle=True, num_workers=0)
    valid_loader = data.build_dataloader(data.MoleculeDataset(valid_points, featurizer), batch_size=64, shuffle=False, num_workers=0)

    network = models.MPNN(nn.BondMessagePassing(), nn.MeanAggregation(), nn.BinaryClassificationFFN(), batch_norm=True)
    checkpoint = lightning.callbacks.ModelCheckpoint(dirpath=str(folder), filename="best", monitor="val_loss", mode="min", save_top_k=1)
    trainer = lightning.Trainer(max_epochs=epochs, accelerator="auto", devices=1, enable_progress_bar=False, logger=False, callbacks=[checkpoint])
    trainer.fit(network, train_loader, valid_loader)

    best_path = checkpoint.best_model_path
    best_model = models.MPNN.load_from_checkpoint(best_path)
    best_model.eval()
    batches = trainer.predict(best_model, valid_loader)
    scores = np.concatenate([batch.detach().cpu().numpy().reshape(-1) for batch in batches])
    return np.clip(scores, 1e-6, 1.0 - 1e-6), str(best_path)


def train_transformer(train_smiles, train_labels, valid_smiles, valid_labels, folder, model_name=TRANSFORMER_MODEL, epochs=5, rate=2e-5, seed=42):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = select_device()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=1, problem_type="regression", ignore_mismatched_sizes=True, trust_remote_code=True
    ).to(device)

    class SmilesDataset(Dataset):
        def __init__(self, smiles_list, labels):
            self.encoded = tokenizer(list(smiles_list), padding=True, truncation=True, max_length=256, return_tensors="pt")
            self.labels = torch.tensor(labels, dtype=torch.float32)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {key: value[index] for key, value in self.encoded.items()}
            item["labels"] = self.labels[index]
            return item

    train_loader = DataLoader(SmilesDataset(train_smiles, train_labels), batch_size=16, shuffle=True)
    valid_loader = DataLoader(SmilesDataset(valid_smiles, valid_labels), batch_size=32, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_loss, best_scores = float("inf"), None
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            targets = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = criterion(model(**inputs).logits.reshape(-1), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        losses, scores = [], []
        with torch.no_grad():
            for batch in valid_loader:
                targets = batch.pop("labels").to(device)
                inputs = {key: value.to(device) for key, value in batch.items()}
                logits = model(**inputs).logits.reshape(-1)
                losses.append(float(criterion(logits, targets).cpu().item()))
                scores.append(torch.sigmoid(logits).cpu().numpy())

        mean_loss = float(np.mean(losses))
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_scores = np.concatenate(scores)
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)

    return np.clip(best_scores, 1e-6, 1.0 - 1e-6), str(folder)


def fit_weights(predictions, labels):
    names = list(predictions)
    matrix = np.column_stack([np.clip(predictions[name], 1e-6, 1.0 - 1e-6) for name in names])
    initial = np.ones(len(names)) / len(names)
    result = minimize(
        lambda weights: log_loss(labels, np.clip(matrix @ weights, 1e-6, 1.0 - 1e-6), labels=[0, 1]),
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
    )
    weights = np.maximum(result.x if result.success else initial, 0.0)
    weights /= max(float(np.sum(weights)), 1e-9)
    return {name: round(float(weight), 4) for name, weight in zip(names, weights)}


def fit_platt(scores, labels):
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return LogisticRegression(alpha=1.0, max_iter=500).fit(logits, labels)


def calibration_error(scores, labels, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        upper = scores < edges[index + 1] if index < bins - 1 else scores <= edges[index + 1]
        mask = (scores >= edges[index]) & upper
        if np.any(mask):
            error += (np.sum(mask) / len(labels)) * abs(float(np.mean(scores[mask]) - np.mean(labels[mask])))
    return float(error)


def score_summary(scores, labels, folds):
    unique_folds = sorted(set(folds.tolist()))
    roc_list = [roc_auc_score(labels[folds == fold], scores[folds == fold]) for fold in unique_folds if len(np.unique(labels[folds == fold])) >= 2]
    pr_list = [average_precision_score(labels[folds == fold], scores[folds == fold]) for fold in unique_folds if len(np.unique(labels[folds == fold])) >= 2]
    return {
        "roc_auc": round(float(roc_auc_score(labels, scores)), 3),
        "roc_std": round(float(np.std(roc_list)), 3) if roc_list else 0.0,
        "pr_auc": round(float(average_precision_score(labels, scores)), 3),
        "pr_std": round(float(np.std(pr_list)), 3) if pr_list else 0.0,
        "brier": round(float(brier_score_loss(labels, scores)), 3),
        "ece": round(calibration_error(scores, labels), 3),
        "accuracy": round(float(accuracy_score(labels, (scores >= 0.5).astype(int))), 3),
    }


def train_target(endpoint, include_deep=True, model_name=TRANSFORMER_MODEL, graph_epochs=25, text_epochs=5):
    dataset = load_dataset(endpoint)
    features = dataset["features"]
    fingerprints = dataset["fingerprints"]
    labels = dataset["labels"]
    folds = dataset["folds"]
    smiles_list = dataset["smiles"]
    unique_folds = sorted(set(folds.tolist()))

    names = list(build_models())
    predictions = {name: np.zeros(len(labels), dtype=float) for name in names}
    branches = {name: [] for name in names}
    deep_paths = {"graph": [], "transformer": []}
    if include_deep:
        predictions["graph"] = np.zeros(len(labels), dtype=float)
        predictions["transformer"] = np.zeros(len(labels), dtype=float)

    for fold in unique_folds:
        train_index = np.where(folds != fold)[0]
        valid_index = np.where(folds == fold)[0]
        if len(np.unique(labels[train_index])) < 2:
            continue
        for name, model in build_models(42 + fold).items():
            model.fit(features[train_index], labels[train_index])
            predictions[name][valid_index] = model.predict_proba(features[valid_index])[:, 1]
            branches[name].append(model)

        if include_deep:
            train_smiles = [smiles_list[index] for index in train_index]
            valid_smiles = [smiles_list[index] for index in valid_index]
            graph_scores, graph_path = train_graph(
                train_smiles, labels[train_index], valid_smiles, labels[valid_index],
                MODELS_DIR / f"{endpoint}_graph_{fold}", graph_epochs, 42 + fold,
            )
            predictions["graph"][valid_index] = graph_scores
            deep_paths["graph"].append(graph_path)

            text_scores, text_path = train_transformer(
                train_smiles, labels[train_index], valid_smiles, labels[valid_index],
                MODELS_DIR / f"{endpoint}_transformer_{fold}", model_name, text_epochs, seed=42 + fold,
            )
            predictions["transformer"][valid_index] = text_scores
            deep_paths["transformer"].append(text_path)

    weights = fit_weights(predictions, labels)
    blended = np.clip(sum(weights[name] * predictions[name] for name in weights), 1e-6, 1.0 - 1e-6)
    calibrator = fit_platt(blended, labels)
    calibrated = calibrator.predict_proba(np.log(blended / (1.0 - blended)).reshape(-1, 1))[:, 1]

    summary = {
        **score_summary(calibrated, labels, folds),
        "samples": int(len(labels)),
        "fold_count": len(unique_folds),
        "positive_rate": round(float(np.mean(labels)), 3),
        "split": f"{len(unique_folds)}-Fold Bemis-Murcko Scaffold CV",
        "source": dataset["source"],
        "tier": "SOTA (Tabular + D-MPNN + Transformer)" if include_deep else "Tabular Ensemble",
        "backend": " + ".join(name.upper() for name in weights if weights[name] > 0.01),
        "branches": {
            name: {
                "roc_auc": round(float(roc_auc_score(labels, predictions[name])), 3),
                "pr_auc": round(float(average_precision_score(labels, predictions[name])), 3),
                "brier": round(float(brier_score_loss(labels, predictions[name])), 3),
                "weight": weights[name],
            }
            for name in predictions
        },
        "weights": weights,
    }
    artifact = {
        "branches": branches,
        "deep": deep_paths,
        "weights": weights,
        "calibrator": calibrator,
        "fingerprints": fingerprints,
    }
    return artifact, summary, dataset["feature_names"]


def train_all(include_deep=None, model_name=TRANSFORMER_MODEL, graph_epochs=25, text_epochs=5):
    if include_deep is None:
        include_deep = has_deep()
    elif include_deep and not has_deep():
        raise RuntimeError("Deep branches require torch, lightning, chemprop, and transformers (Python 3.11-3.12).")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"endpoints": {}, "feature_names": [], "deep": bool(include_deep)}
    metrics = {}

    for endpoint in ENDPOINTS:
        print(f"[{endpoint.upper()}] Training from data/{endpoint}.npz + .jsonl...")
        artifact, summary, names = train_target(endpoint, include_deep, model_name, graph_epochs, text_epochs)
        bundle["endpoints"][endpoint] = artifact
        bundle["feature_names"] = names
        metrics[endpoint] = summary

    joblib.dump(bundle, BUNDLE_FILE, compress=3)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return bundle, metrics


def main():
    parser = argparse.ArgumentParser(description="Train toxicity ensemble from prepared .npz/.jsonl datasets.")
    parser.add_argument("--no-deep", action="store_true", help="Train tabular branches only.")
    parser.add_argument("--transformer", default=TRANSFORMER_MODEL, help="HuggingFace SMILES model.")
    parser.add_argument("--graph-epochs", type=int, default=25)
    parser.add_argument("--text-epochs", type=int, default=5)
    args = parser.parse_args()

    try:
        _, metrics = train_all(
            include_deep=False if args.no_deep else None,
            model_name=args.transformer,
            graph_epochs=args.graph_epochs,
            text_epochs=args.text_epochs,
        )
    except (FileNotFoundError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(metrics, indent=2))
    print(f"Saved {BUNDLE_FILE} ({BUNDLE_FILE.stat().st_size / 1e6:.1f} MB) and {METRICS_FILE}")


if __name__ == "__main__":
    main()
