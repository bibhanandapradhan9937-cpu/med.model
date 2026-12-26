"""CLI script to train toxicity models and print honest held-out metrics.

Usage:
    python train_models.py                    # Train on curated offline benchmark
    python train_models.py --download-real    # Download real TDC (DILI, hERG, AMES) datasets
"""

from __future__ import annotations

import argparse
import json

from src.models import train_all_models


def main():
    parser = argparse.ArgumentParser(description="Train Virtual Drug Testing Lab toxicity models.")
    parser.add_argument(
        "--download-real",
        action="store_true",
        help="Attempt to download real TDC datasets (DILI, hERG, AMES) if PyTDC is installed.",
    )
    args = parser.parse_args()

    print("Training toxicity prediction models (DILI, hERG, Ames)...")
    _, metrics = train_all_models(download_real=args.download_real)
    print("\nHeld-out evaluation metrics:")
    print(json.dumps(metrics, indent=2))
    print("\nSaved model bundle to models/model_bundle.joblib and models/metrics.json")


if __name__ == "__main__":
    main()
