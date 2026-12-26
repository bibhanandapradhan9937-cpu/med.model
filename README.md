# Pokedex

An in-silico drug toxicity and pharmacokinetic (PK) pre-screening web app built with **native dark-mode Streamlit**, **RDKit**, **SciPy**, **XGBoost / ExtraTrees / LogisticRegression** (+ **LightGBM**, **Chemprop v2 D-MPNN**, and **ChemBERTa-2** when installed), **Plotly**, and **SHAP**.

> **Disclaimer:** For **early-stage pre-screening and educational exploration only**. It is **not** a replacement for wet-lab toxicology assays, regulatory safety testing, or human clinical trials.

---

## Quick Start

### Full SOTA Stack (Recommended: Python 3.11–3.12 + Apple M4 MPS / CUDA)
```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Download real TDC datasets into data/raw/
python -m data.download

# 2. Prepare training-ready .jsonl + binary .npz files
python -m data.prepare

# 3. Train calibrated 5-fold scaffold CV ensemble (auto-includes LightGBM, D-MPNN, ChemBERTa-2)
python -m src.train

# 4. Launch dark-mode Streamlit app
streamlit run app.py
```

### Offline Seed Run (Current Python 3.15 CPU env)
```bash
python -m data.prepare --seed
python -m src.train
streamlit run app.py
```

---

## Project Structure

```text
pokedex/
├── app.py                  # Native dark-mode Streamlit UI
├── requirements.txt        # Single dependency manifest (full SOTA stack)
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml         # Native dark theme
├── data/
│   ├── download.py         # Downloads TDC (DILI, hERG_Karim, AMES) -> data/raw/*.csv
│   ├── prepare.py          # Deduplicates, computes features + 5-fold scaffolds -> *.jsonl & *.npz
│   ├── raw/
│   │   └── toxicity.csv    # Offline seed CSV (downloaded CSVs are gitignored)
│   ├── {endpoint}.jsonl    # Prepared canonical SMILES, label, scaffold, fold (gitignored)
│   ├── {endpoint}.npz      # Prepared binary float32 features, fps, labels, folds (gitignored)
│   └── manifest.json       # Dataset provenance & feature names (gitignored)
├── models/
│   ├── bundle.joblib       # Compressed trained ensemble (gitignored)
│   └── metrics.json        # Out-of-fold 5-fold scaffold CV metrics
└── src/
    ├── __init__.py
    ├── chemistry.py        # Resolver, MorganGenerator (2048), MACCS (167), RDKit 2D (~217), SMARTS, AD, dark SVG
    ├── explain.py          # SHAP TreeExplainer mapped to molecule atoms
    ├── models.py           # Calibrated ensemble inference (tabular + D-MPNN + Transformer), AD, PK scaling
    ├── organs.py           # Flat dark-mode SVG organ diagram
    ├── pharmacokinetics.py # 3-compartment SciPy ODE PK simulator (Mouse & Human)
    └── train.py            # Unified trainer reading .npz/.jsonl directly (tabular + D-MPNN + Transformer)
```

---

## Data Pipeline (`data/download.py` & `data/prepare.py`)

Data download and preprocessing live in `data/` (zero re-featurization during training):
- **`data/raw/*.csv`** — raw downloaded TDC CSVs (or `data/raw/toxicity.csv` seed for offline use).
- **`data/{endpoint}.jsonl`** — one JSON record per molecule (`smiles`, `label`, `scaffold`, `fold`), ready for **ChemBERTa-2 / MolFormer**, **Chemprop D-MPNN**, and inspection.
- **`data/{endpoint}.npz`** — compressed binary NumPy archive containing `X` (`float32`, `[N, 2432]`), `fps` (`uint8`, `[N, 2048]`), `y` (`uint8`), and `folds` (`int8`).
- **`data/manifest.json`** — source provenance, sample counts, class balance, fold count, and ordered feature names.

| Command | Action |
| --- | --- |
| `python -m data.download` | Downloads real TDC `DILI` (`~475`), `hERG_Karim` (`~13,445`), `AMES` (`~7,255`) into `data/raw/*.csv` |
| `python -m data.prepare` | Deduplicates canonical SMILES, drops conflicting labels, assigns 5-fold Bemis-Murcko scaffolds, writes `data/*.jsonl`, `data/*.npz`, `data/manifest.json` |
| `python -m data.prepare --seed` | Prepares the same `.jsonl` / `.npz` artifacts from `data/raw/toxicity.csv` (`112` unique molecules) |

---

## Model Card

- **Features (`2,432`):** `2,048`-bit Morgan (`MorganGenerator`, `radius=2`, `includeChirality=True`) + `167`-bit MACCS keys + `217` sanitized RDKit 2D descriptors.
- **Branches (auto-enabled when installed):** `XGBoost`, `ExtraTrees`, `StandardScaler + LogisticRegression`, `LightGBM`, **Chemprop v2 D-MPNN**, and fine-tuned **`DeepChem/ChemBERTa-77M-MTR`** (override via `--transformer`). Pass `--no-deep` to train tabular branches only.
- **Blending & Calibration:** SLSQP out-of-fold simplex weights minimizing log-loss, followed by Platt scaling on out-of-fold log-odds.
- **Uncertainty & Domain:** Reports ensemble branch disagreement (`±std`) and max Tanimoto similarity to the training set (`In-Domain ≥0.40`, `Borderline 0.25–0.40`, `Out-of-Domain <0.25`).
- **PK Layer:** `Mouse` vs `Human` differences come solely from 3-compartment SciPy ODE allometric PK exposure (`src/pharmacokinetics.py`), with zero hardcoded species overrides. Kidney is explicitly PK-only (no ML model trained yet).
- **Explainability:** `SHAP TreeExplainer` explains the XGBoost branch (base ML, pre-PK) with exact atom mapping via Morgan `bitInfo`.

### Current Seed 5-Fold Bemis-Murcko Scaffold CV (`models/metrics.json`)

| Endpoint | ROC-AUC (mean ± std) | PR-AUC (mean ± std) | Brier | ECE | Accuracy | N | Active Ensemble |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | --- |
| Liver (`dili`) | `0.720 ± 0.138` | `0.640 ± 0.163` | `0.191` | `0.055` | `0.741` | `112` | `TREES + LOGISTIC` |
| Heart (`herg`) | `0.957 ± 0.033` | `0.883 ± 0.074` | `0.072` | `0.043` | `0.911` | `112` | `XGBOOST + LOGISTIC` |
| Mutagenicity (`ames`) | `0.911 ± 0.028` | `0.857 ± 0.065` | `0.073` | `0.052` | `0.920` | `112` | `TREES + LOGISTIC` |

---

## Best Real Datasets & Where to Get Them

| Dataset | Endpoints | Size | Source |
| --- | --- | --- | --- |
| **TDC `DILI`** | Human DILI | `~475` | [tdcommons.ai](https://tdcommons.ai/single_pred_tasks/tox/) (wired in `data/download.py`) |
| **TDC `hERG_Karim`** | hERG K⁺ blockade | `~13,445` | [tdcommons.ai](https://tdcommons.ai/single_pred_tasks/tox/) (wired in `data/download.py`) |
| **TDC `AMES`** | Ames mutagenicity | `~7,255` | [tdcommons.ai](https://tdcommons.ai/single_pred_tasks/tox/) (wired in `data/download.py`) |
| **FDA DILIrank 2.0** | Severity-graded human DILI | `~1,000+` | [fda.gov DILIrank](https://www.fda.gov/science-research/liver-toxicity-knowledge-base-ltkb/drug-induced-liver-injury-rank-dilirank-dataset) |
| **Tox21 / MoleculeNet** | 12 stress & nuclear-receptor assays | `~7,831` | [moleculenet.org](https://moleculenet.org/datasets-1) |
| **ChEMBL** | Quantitative `pIC50`/`Ki` (hERG, CYP, BSEP) | Millions | [ebi.ac.uk/chembl](https://www.ebi.ac.uk/chembl/) |
| **OpenTG-GATEs** | Rat & human dose/time hepatotoxicity | Thousands | [toxico.nibiohn.go.jp](https://toxico.nibiohn.go.jp/) |
