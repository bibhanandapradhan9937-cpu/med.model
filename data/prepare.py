import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.chemistry import clean_smiles, feature_names, featurize, scaffold

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SEED_FILE = RAW_DIR / "toxicity.csv"
MANIFEST_FILE = DATA_DIR / "manifest.json"
ENDPOINTS = ("dili", "herg", "ames")


def dedupe(frame):
    clean = frame[["smiles", "label"]].dropna().copy()
    clean["smiles"] = clean["smiles"].astype(str).map(clean_smiles)
    clean = clean.dropna(subset=["smiles"])
    clean["label"] = clean["label"].astype(int)
    grouped = clean.groupby("smiles")["label"].agg(["nunique", "first"]).reset_index()
    unique = grouped[grouped["nunique"] == 1][["smiles", "first"]]
    return unique.rename(columns={"first": "label"}).reset_index(drop=True)


def load_source(endpoint, use_seed=False):
    if use_seed:
        if not SEED_FILE.exists():
            raise FileNotFoundError(f"Seed CSV missing: {SEED_FILE}")
        frame = pd.read_csv(SEED_FILE)
        subset = frame[["smiles", endpoint]].rename(columns={endpoint: "label"})
        return dedupe(subset), "Seed CSV (data/raw/toxicity.csv)"

    path = RAW_DIR / f"{endpoint}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Raw file missing: {path}. Run: python -m data.download (or python -m data.prepare --seed)"
        )
    return dedupe(pd.read_csv(path)), f"Raw CSV (data/raw/{endpoint}.csv)"


def make_folds(smiles_list, count=5, seed=42):
    generator = np.random.default_rng(seed)
    grouped = {}
    for index, smiles in enumerate(smiles_list):
        grouped.setdefault(scaffold(smiles), []).append(index)

    clusters = list(grouped.values())
    generator.shuffle(clusters)
    clusters.sort(key=len, reverse=True)

    buckets = [[] for _ in range(count)]
    for cluster in clusters:
        smallest = min(range(count), key=lambda fold: len(buckets[fold]))
        buckets[smallest].extend(cluster)

    folds = np.zeros(len(smiles_list), dtype=np.int8)
    for fold, indices in enumerate(buckets):
        folds[indices] = fold
    return folds


def write_jsonl(path, smiles_list, labels, folds):
    with path.open("w", encoding="utf-8") as handle:
        for smiles, label, fold in zip(smiles_list, labels, folds):
            record = {"smiles": smiles, "label": int(label), "scaffold": scaffold(smiles), "fold": int(fold)}
            handle.write(json.dumps(record) + "\n")


def prepare_target(endpoint, use_seed=False, fold_count=5, seed=42):
    frame, source = load_source(endpoint, use_seed=use_seed)
    features_list, print_list, label_list, smiles_list = [], [], [], []
    for smiles, label in zip(frame["smiles"].astype(str), frame["label"].astype(int)):
        try:
            vector, _, _, fingerprint = featurize(smiles)
        except Exception:
            continue
        features_list.append(vector)
        print_list.append(fingerprint.astype(np.uint8))
        label_list.append(int(label))
        smiles_list.append(smiles)

    features = np.vstack(features_list).astype(np.float32)
    fingerprints = np.vstack(print_list).astype(np.uint8)
    labels = np.array(label_list, dtype=np.uint8)
    folds = make_folds(smiles_list, count=fold_count, seed=seed)

    jsonl_file = DATA_DIR / f"{endpoint}.jsonl"
    binary_file = DATA_DIR / f"{endpoint}.npz"
    write_jsonl(jsonl_file, smiles_list, labels, folds)
    np.savez_compressed(binary_file, X=features, fingerprints=fingerprints, labels=labels, folds=folds)

    return {
        "source": source,
        "samples": int(len(labels)),
        "positive_rate": round(float(np.mean(labels)), 3),
        "fold_count": int(fold_count),
        "width": int(features.shape[1]),
        "jsonl": jsonl_file.name,
        "binary": binary_file.name,
    }


def prepare(use_seed=False, fold_count=5):
    manifest = {"endpoints": {}, "feature_names": feature_names()}
    for index, endpoint in enumerate(ENDPOINTS):
        summary = prepare_target(endpoint, use_seed=use_seed, fold_count=fold_count, seed=42 + index * 17)
        manifest["endpoints"][endpoint] = summary
        print(f"[{endpoint.upper()}] prepared {summary['samples']} rows -> data/{summary['jsonl']}, data/{summary['binary']}")
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_dataset(endpoint):
    jsonl_file = DATA_DIR / f"{endpoint}.jsonl"
    binary_file = DATA_DIR / f"{endpoint}.npz"
    if not jsonl_file.exists() or not binary_file.exists() or not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Prepared dataset missing for '{endpoint}'. Run: python -m data.prepare (or --seed)"
        )
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    with jsonl_file.open("r", encoding="utf-8") as handle:
        smiles_list = [json.loads(line)["smiles"] for line in handle]
    archive = np.load(binary_file)
    return {
        "features": archive["X"],
        "fingerprints": archive["fingerprints"],
        "labels": archive["labels"].astype(int),
        "folds": archive["folds"].astype(int),
        "smiles": smiles_list,
        "source": manifest["endpoints"][endpoint]["source"],
        "feature_names": manifest["feature_names"],
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare raw toxicity CSVs into .jsonl and .npz datasets.")
    parser.add_argument("--seed", action="store_true", help="Read from data/raw/toxicity.csv instead of downloaded CSVs.")
    parser.add_argument("--folds", type=int, default=5, help="Number of Bemis-Murcko scaffold CV folds.")
    args = parser.parse_args()

    try:
        prepare(use_seed=args.seed, fold_count=args.folds)
    except FileNotFoundError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
