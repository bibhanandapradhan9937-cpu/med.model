# Virtual Drug Testing Lab

An interactive **in-silico pre-screening** web app built with **Streamlit**, **RDKit**, **SciPy**, **XGBoost/scikit-learn**, and **SHAP** (with optional **PyTorch Geometric**, **DeepChem/MoleculeNet**, and **Therapeutics Data Commons** integration).

> **Disclaimer:** This tool is strictly for **early-stage pre-screening and educational exploration**. It is **not** a replacement for wet-lab toxicology assays, regulatory safety testing, or human clinical trials.

## Features

1. **Toxicity Prediction (0–100%):** Liver toxicity (**DILI**), Heart toxicity (**hERG**), and **Mutagenicity (Ames)**, plus PK-derived **Kidney exposure risk**.
2. **Mouse vs Human Comparison:** Side-by-side grouped chart and delta table that highlights **species translation traps** (compounds that look safer in mice but pose elevated risk in humans, such as thalidomide and troglitazone).
3. **Virtual Organ View:** Clean SVG diagram of a virtual Mouse or Human with **Heart**, **Liver**, and **Kidneys** colored **green (<35%)**, **yellow (35–65%)**, or **red (>65%)**.
4. **ODE PK Simulation:** 3-compartment pharmacokinetic model (`Gut → Blood ↔ Liver / Kidney`) solved with `scipy.integrate.solve_ivp` (Radau) and allometrically scaled between Mouse (25 g) and Human (70 kg), reporting `Cmax`, `Tmax`, `AUC(0–24h)`, and estimated `t½`.
5. **Explainability:** Maps **SHAP TreeExplainer** (or feature-importance fallback) attributions for Morgan fingerprint bits back to exact molecule atoms, rendered with **red** (risk-driving) and **green** (protective) highlights plus curated SMARTS toxicophore alerts.
6. **Honest Held-Out Metrics:** Displays ROC-AUC, PR-AUC, accuracy, split strategy (Bemis-Murcko scaffold split), sample counts, backend, and exact data provenance.

## Demo Examples

Use the quick-load buttons in the sidebar:
- **Thalidomide** (`2 mg/kg`) — Illustrates the classic mouse-vs-human translational trap (CRBN/SALL4 divergence).
- **Troglitazone** (`8 mg/kg`) — Withdrawn drug with idiosyncratic human liver failure (BSEP inhibition & reactive metabolites).
- **Paracetamol Overdose** (`250 mg/kg` vs `15 mg/kg`) — Shows dose-dependent liver toxicity driven by NAPQI bioactivation.

## Setup Instructions

```powershell
# 1. (Recommended) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core dependencies
pip install -r requirements.txt

# 3. (Optional) Train on full real datasets via Therapeutics Data Commons
# pip install PyTDC deepchem torch-geometric
# python train_models.py --download-real

# 4. Train offline curated models (app also auto-trains on first launch)
python train_models.py

# 5. Launch the Streamlit web app
streamlit run app.py
```

## Project Structure

```text
d:\hack-a-thon\
├── app.py                 # Streamlit UI (single input panel + results dashboard)
├── train_models.py        # CLI trainer (offline curated or --download-real TDC)
├── requirements.txt       # Python dependencies
├── README.md
└── src/
    ├── __init__.py
    ├── chemistry.py       # Drug resolver, RDKit descriptors, Morgan FP, SMARTS alerts, SVG
    ├── data_pipeline.py   # Curated benchmark + TDC / DeepChem loaders + scaffold split
    ├── models.py          # XGBoost/RF baseline, optional PyG GCN, dose/species layer
    ├── pk_model.py        # SciPy 3-compartment ODE PK simulator (Mouse & Human)
    ├── explain.py         # SHAP TreeExplainer + atom-level toxicophore highlighting
    └── organ_svg.py       # Virtual Mouse / Human organ silhouette SVG
```
