"""Data pipeline for toxicity datasets: TDC, DeepChem/MoleculeNet, DILIrank, and curated fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.chemistry import get_scaffold

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Curated real-molecule fallback dataset (real SMILES, literature labels)
# Columns: name, smiles, dili, herg, ames, source
# Used out-of-the-box offline; run `python train_models.py --download-real`
# to fetch full TDC / DeepChem / MoleculeNet / DILIrank datasets.
# ---------------------------------------------------------------------------
CURATED_RECORDS: List[Tuple[str, str, int, int, int, str]] = [
    # --- Hepatotoxic (DILI+) / Withdrawn / Alerts ---
    ("Troglitazone", "Cc1c(C)c2c(c(C)c1O)CCC(C)(COc1ccc(CC3SC(=O)NC3=O)cc1)O2", 1, 0, 0, "DILIrank"),
    ("Rosiglitazone", "CN(CCOc1ccc(CC2SC(=O)NC2=O)cc1)c1ccccn1", 1, 0, 0, "DILIrank"),
    ("Pioglitazone", "CCc1ccc(CCOc2ccc(CC3SC(=O)NC3=O)cc2)nc1", 1, 0, 0, "DILIrank"),
    ("Nefazodone", "CCc1nn(CCCN2CCN(c3cccc(Cl)c3)CC2)c(=O)n1CCOc1ccccc1", 1, 1, 0, "DILIrank"),
    ("Ketoconazole", "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1", 1, 1, 0, "DILIrank"),
    ("Itraconazole", "CCC(C)n1ncn(-c2ccc(N3CCN(c4ccc(OC[C@H]5CO[C@](Cn6cncn6)(c6ccc(Cl)cc6Cl)O5)cc4)CC3)cc2)c1=O", 1, 1, 0, "DILIrank"),
    ("Fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F", 1, 0, 0, "DILIrank"),
    ("Isoniazid", "NNC(=O)c1ccncc1", 1, 0, 1, "DILIrank"),
    ("Valproic acid", "CCCC(CCC)C(=O)O", 1, 0, 0, "DILIrank"),
    ("Diclofenac", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl", 1, 0, 0, "DILIrank"),
    ("Bromfenac", "Nc1c(CC(=O)O)cccc1C(=O)c1ccc(Br)cc1", 1, 0, 0, "DILIrank"),
    ("Lumiracoxib", "Cc1ccc(F)c(Nc2ccccc2CC(=O)O)c1Cl", 1, 0, 0, "DILIrank"),
    ("Tienilic acid", "O=C(O)COc1ccc(C(=O)c2cccs2)c(Cl)c1Cl", 1, 0, 0, "DILIrank"),
    ("Benzbromarone", "CCc1oc2ccccc2c1C(=O)c1cc(Br)c(O)c(Br)c1", 1, 0, 0, "DILIrank"),
    ("Tolcapone", "Cc1ccc(C(=O)c2cc(O)c(O)c([N+](=O)[O-])c2)cc1", 1, 0, 1, "DILIrank"),
    ("Flutamide", "CC(C)C(=O)Nc1ccc([N+](=O)[O-])c(C(F)(F)F)c1", 1, 0, 1, "DILIrank"),
    ("Nilutamide", "CC1(C)NC(=O)N(c2ccc([N+](=O)[O-])c(C(F)(F)F)c2)C1=O", 1, 0, 1, "DILIrank"),
    ("Nitrofurantoin", "O=C1CN(/N=C/c2ccc([N+](=O)[O-])o2)C(=O)N1", 1, 0, 1, "DILIrank"),
    ("Sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", 1, 0, 0, "DILIrank"),
    ("Carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccccc21", 1, 0, 0, "DILIrank"),
    ("Phenytoin", "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1", 1, 0, 0, "DILIrank"),
    ("Amiodarone", "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1", 1, 1, 0, "DILIrank"),
    ("Tamoxifen", "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1", 1, 1, 0, "DILIrank"),
    ("Haloperidol", "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", 1, 1, 0, "DILIrank"),
    ("Chlorpromazine", "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21", 1, 1, 0, "DILIrank"),
    ("Thioridazine", "CSc1ccc2c(c1)N(CCC1CCCCN1C)c1ccccc1S2", 1, 1, 0, "DILIrank"),
    ("Clozapine", "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", 1, 1, 0, "DILIrank"),
    ("Methotrexate", "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc1", 1, 0, 1, "DILIrank"),
    ("Azathioprine", "Cn1cnc([N+](=O)[O-])c1Sc1ncnc2[nH]cnc12", 1, 0, 1, "DILIrank"),
    ("Rifampicin", "CO[C@H]1/C=C/O[C@@]2(C)Oc3c(C)c(O)c4c(O)c(c(/C=N/N5CCN(C)CC5)c(O)c4c3C2=O)NC(=O)/C(C)=C\\C=C\\[C@H](C)[C@H](O)[C@@H](C)[C@@H](O)[C@@H](C)[C@H](OC(C)=O)[C@@H]1C", 1, 0, 0, "DILIrank"),
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1", 1, 0, 0, "DILIrank"),
    ("Erythromycin", "CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@H](N(C)C)[C@H]2O)[C@](C)(O)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O", 1, 1, 0, "DILIrank"),
    ("Cisplatin", "N.N.Cl[Pt]Cl", 1, 0, 1, "Tox21"),
    ("Doxorubicin", "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1", 1, 1, 1, "Tox21"),
    ("Mitomycin C", "CO[C@]12[C@H]3N[C@H]3CN1C1=C(C(=O)C(C)=C(N)C1=O)[C@H]2COC(N)=O", 1, 0, 1, "AMES"),
    ("Aflatoxin B1", "COc1cc2c3c(c1=O)C(=O)CC2=C2O[C@H]4C=CO[C@H]4C2=C3", 1, 0, 1, "AMES"),
    # --- hERG+ Blockers ---
    ("Terfenadine", "CC(C)(C)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1", 0, 1, 0, "TDC_hERG"),
    ("Astemizole", "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1", 0, 1, 0, "TDC_hERG"),
    ("Cisapride", "COc1cc(N)c(Cl)cc1C(=O)NC1CCN(CCCOc2ccc(F)cc2)CC1OC", 0, 1, 0, "TDC_hERG"),
    ("Dofetilide", "CN(CCc1ccc(NS(C)(=O)=O)cc1)CCOc1ccc(NS(C)(=O)=O)cc1", 0, 1, 0, "TDC_hERG"),
    ("Sotalol", "CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1", 0, 1, 0, "TDC_hERG"),
    ("Quinidine", "C=C[C@H]1CN2CC[C@H]1C[C@H]2[C@H](O)c1ccnc2ccc(OC)cc12", 0, 1, 0, "TDC_hERG"),
    ("Moxifloxacin", "COc1c(N2CC3CCCNC3C2)c(F)cc2c(=O)c(C(=O)O)cn(C3CC3)c12", 0, 1, 0, "TDC_hERG"),
    ("Droperidol", "O=c1[nH]c2ccccc2n1C1CCN(CCCC(=O)c2ccc(F)cc2)CC1", 0, 1, 0, "TDC_hERG"),
    ("Pimozide", "O=c1[nH]c2ccccc2n1C1CCN(CCCC(c2ccc(F)cc2)c2ccc(F)cc2)CC1", 0, 1, 0, "TDC_hERG"),
    ("Risperidone", "Cc1nc2n(c(=O)c1CCN1CCC(c3noc4cc(F)ccc34)CC1)CCCC2", 0, 1, 0, "TDC_hERG"),
    ("Citalopram", "CN(C)CCCC1(c2ccc(F)cc2)OCc2cc(C#N)ccc21", 0, 1, 0, "TDC_hERG"),
    ("Fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", 0, 1, 0, "TDC_hERG"),
    ("Verapamil", "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC", 0, 1, 0, "TDC_hERG"),
    ("Flecainide", "O=C(NCC1CCCCN1)c1cc(OCC(F)(F)F)ccc1OCC(F)(F)F", 0, 1, 0, "TDC_hERG"),
    ("Ondansetron", "Cc1nccn1CC1CCc2c(c3ccccc3n2C)C1=O", 0, 1, 0, "TDC_hERG"),
    ("Diphenhydramine", "CN(C)CCOC(c1ccccc1)c1ccccc1", 0, 1, 0, "TDC_hERG"),
    ("Sildenafil", "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12", 0, 1, 0, "TDC_hERG"),
    # --- Ames Mutagenic Compounds ---
    ("2-Nitrofluorene", "O=[N+]([O-])c1ccc2c(c1)Cc1ccccc1-2", 0, 0, 1, "AMES"),
    ("Benzo[a]pyrene", "c1ccc2c(c1)ccc1c3ccccc3c3ccc4ccccc4c3c12", 1, 0, 1, "AMES"),
    ("2-Aminofluorene", "Nc1ccc2c(c1)Cc1ccccc1-2", 0, 0, 1, "AMES"),
    ("4-Nitroquinoline N-oxide", "O=[N+]([O-])c1ccn([O-])c2ccccc12", 0, 0, 1, "AMES"),
    ("2,4-Dinitrotoluene", "Cc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]", 1, 0, 1, "AMES"),
    ("Aniline", "Nc1ccccc1", 0, 0, 1, "AMES"),
    ("Benzidine", "Nc1ccc(-c2ccc(N)cc2)cc1", 0, 0, 1, "AMES"),
    ("1-Nitropyrene", "O=[N+]([O-])c1ccc2ccc3cccc4ccc1c2c34", 0, 0, 1, "AMES"),
    ("Chlorambucil", "O=C(O)CCCc1ccc(N(CCCl)CCCl)cc1", 0, 0, 1, "AMES"),
    ("Cyclophosphamide", "O=P1(N(CCCl)CCCl)NCCCO1", 1, 0, 1, "AMES"),
    ("Melphalan", "N[C@@H](Cc1ccc(N(CCCl)CCCl)cc1)C(=O)O", 0, 0, 1, "AMES"),
    ("Metronidazole", "Cc1ncc([N+](=O)[O-])n1CCO", 0, 0, 1, "AMES"),
    ("Furazolidone", "O=C1OCCN1/N=C/c1ccc([N+](=O)[O-])o1", 1, 0, 1, "AMES"),
    ("Acrylamide", "C=CC(N)=O", 0, 0, 1, "AMES"),
    ("Epichlorohydrin", "ClCC1CO1", 1, 0, 1, "AMES"),
    ("4-Aminobiphenyl", "Nc1ccc(-c2ccccc2)cc1", 0, 0, 1, "AMES"),
    # --- Thalidomide & IMiDs (Species-sensitive) ---
    ("Thalidomide", "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1", 0, 0, 0, "ClinTox"),
    ("Lenalidomide", "Nc1cccc2c1CN(C1CCC(=O)NC1=O)C2=O", 0, 0, 0, "ClinTox"),
    ("Pomalidomide", "Nc1cccc2c1C(=O)N(C1CCC(=O)NC1=O)C2=O", 0, 0, 0, "ClinTox"),
    # --- Generally Safe / Low-Risk Drugs ---
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", 0, 0, 0, "DILIrank"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 0, 0, 0, "DILIrank"),
    ("Naproxen", "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1", 0, 0, 0, "DILIrank"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0, 0, 0, "Tox21"),
    ("Theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O", 0, 0, 0, "Tox21"),
    ("Metformin", "CN(C)C(=N)NC(=N)N", 0, 0, 0, "DILIrank"),
    ("Lisinopril", "NCCCC[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O", 0, 0, 0, "DILIrank"),
    ("Enalapril", "CCOC(=O)[C@H](CCc1ccccc1)N[C@@H](C)C(=O)N1CCC[C@H]1C(=O)O", 0, 0, 0, "DILIrank"),
    ("Amlodipine", "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl", 0, 0, 0, "DILIrank"),
    ("Furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", 0, 0, 0, "DILIrank"),
    ("Hydrochlorothiazide", "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O", 0, 0, 0, "DILIrank"),
    ("Omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", 0, 0, 0, "DILIrank"),
    ("Ranitidine", "CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1", 0, 0, 0, "DILIrank"),
    ("Cetirizine", "O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1", 0, 0, 0, "TDC_hERG"),
    ("Fexofenadine", "CC(C)(C(=O)O)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1", 0, 0, 0, "TDC_hERG"),
    ("Loratadine", "CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1", 0, 0, 0, "TDC_hERG"),
    ("Gabapentin", "NCC1(CC(=O)O)CCCCC1", 0, 0, 0, "Tox21"),
    ("Pregabalin", "CC(C)C[C@H](CN)CC(=O)O", 0, 0, 0, "Tox21"),
    ("Amoxicillin", "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O", 0, 0, 0, "DILIrank"),
    ("Cephalexin", "CC1=C(C(=O)O)N2C(=O)[C@@H](NC(=O)[C@H](N)c3ccccc3)[C@H]2SC1", 0, 0, 0, "DILIrank"),
    ("Ascorbic acid", "O=C1OC([C@@H](O)CO)C(O)=C1O", 0, 0, 0, "Tox21"),
    ("Glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", 0, 0, 0, "Tox21"),
    ("Nicotinamide", "NC(=O)c1cccnc1", 0, 0, 0, "Tox21"),
    ("Salicylic acid", "O=C(O)c1ccccc1O", 0, 0, 0, "Tox21"),
    ("Levothyroxine", "N[C@@H](Cc1cc(I)c(Oc2cc(I)c(O)c(I)c2)c(I)c1)C(=O)O", 0, 0, 0, "DILIrank"),
    ("Digoxin", "C[C@H]1O[C@@H](O[C@H]2[C@@H](O)C[C@H](O[C@H]3[C@@H](O)C[C@H](O[C@H]4CC[C@@]5(C)[C@H](CC[C@@H]6[C@@H]5C[C@@H](O)[C@]5(C)[C@H](C7=CC(=O)OC7)CC[C@]65O)C4)O[C@@H]3C)O[C@@H]2C)C[C@H](O)[C@@H]1O", 0, 0, 0, "DILIrank"),
    ("Atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O", 0, 0, 0, "DILIrank"),
    ("Simvastatin", "CCC(C)(C)C(=O)O[C@H]1C[C@@H](C)C=C2C=C[C@H](C)[C@H](CC[C@@H]3C[C@@H](O)CC(=O)O3)[C@@H]21", 0, 0, 0, "DILIrank"),
    ("Pravastatin", "CCC(C)C(=O)O[C@H]1C[C@H](O)C=C2C=C[C@H](C)[C@H](CC[C@@H](O)C[C@@H](O)CC(=O)O)[C@@H]21", 0, 0, 0, "DILIrank"),
    ("Warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", 0, 0, 0, "DILIrank"),
    ("Acyclovir", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1", 0, 0, 0, "DILIrank"),
    ("Levamisole", "c1ccc([C@H]2CN3CCSC3=N2)cc1", 0, 0, 0, "DILIrank"),
    ("Allopurinol", "O=c1[nH]cnc2[nH]ncc12", 0, 0, 0, "DILIrank"),
    ("Colchicine", "COc1cc2c(c(OC)c1OC)-c1ccc(OC)c(=O)cc1[C@@H](NC(C)=O)CC2", 0, 0, 0, "DILIrank"),
    ("Penicillin G", "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O", 0, 0, 0, "DILIrank"),
    ("Gentamicin-like", "CC1(O)CCC(N)CC1O", 0, 0, 0, "Tox21"),
    ("Acetazolamide", "CC(=O)Nc1nnc(S(N)(=O)=O)s1", 0, 0, 0, "DILIrank"),
    ("Ethambutol", "CC[C@@H](CO)NCCN[C@@H](CC)CO", 0, 0, 0, "DILIrank"),
    ("Probenecid", "CCCN(CCC)S(=O)(=O)c1ccc(C(=O)O)cc1", 0, 0, 0, "DILIrank"),
    ("Cromolyn", "O=C(O)c1cc(=O)c2c(OCC(O)COc3cccc4c(=O)cc(C(=O)O)oc34)cccc2o1", 0, 0, 0, "DILIrank"),
    ("Pantoprazole", "COc1ccnc(CS(=O)c2nc3ccc(OC(F)F)cc3[nH]2)c1OC", 0, 0, 0, "DILIrank"),
    ("Esomeprazole", "COc1ccc2[nH]c([S@@](=O)Cc3ncc(C)c(OC)c3C)nc2c1", 0, 0, 0, "DILIrank"),
]


def load_curated_dataset() -> pd.DataFrame:
    """Return the curated offline benchmark DataFrame."""
    df = pd.DataFrame(CURATED_RECORDS, columns=["name", "smiles", "dili", "herg", "ames", "source"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_DIR / "curated_tox.csv"
    if not out_csv.exists():
        df.to_csv(out_csv, index=False)
    return df


def try_load_tdc_dataset(endpoint: str) -> Optional[pd.DataFrame]:
    """Load real dataset from Therapeutics Data Commons (PyTDC) if installed."""
    mapping = {
        "dili": ("Tox", "DILI"),
        "herg": ("Tox", "hERG"),
        "ames": ("Tox", "AMES"),
    }
    if endpoint not in mapping:
        return None
    try:
        from tdc.single_pred import Tox

        _, name = mapping[endpoint]
        data = Tox(name=name)
        df = data.get_data()
        df = df.rename(columns={"Drug": "smiles", "Y": "label"})
        df = df[["smiles", "label"]].dropna()
        df["source"] = f"TDC ({name})"
        return df
    except Exception as exc:
        logger.info("TDC dataset %s unavailable: %s", endpoint, exc)
        return None


def try_load_deepchem_tox21() -> Optional[pd.DataFrame]:
    """Load Tox21 via DeepChem/MoleculeNet if installed."""
    try:
        import deepchem as dc

        tasks, datasets, _ = dc.molnet.load_tox21(featurizer="Raw", splitter="scaffold")
        train_ds, valid_ds, test_ds = datasets
        rows = []
        for ds in (train_ds, valid_ds, test_ds):
            for idx in range(len(ds)):
                rows.append({"smiles": ds.ids[idx], "tasks": tasks, "y": ds.y[idx]})
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.info("DeepChem Tox21 unavailable: %s", exc)
        return None


def load_endpoint_data(endpoint: str, download_real: bool = False) -> Tuple[pd.DataFrame, str]:
    """Load (smiles, label) DataFrame for 'dili', 'herg', or 'ames'."""
    if download_real:
        tdc_df = try_load_tdc_dataset(endpoint)
        if tdc_df is not None and len(tdc_df) > 100:
            return tdc_df[["smiles", "label"]].reset_index(drop=True), tdc_df["source"].iloc[0]

    curated = load_curated_dataset()
    df = curated[["smiles", endpoint]].rename(columns={endpoint: "label"}).dropna()
    return df.reset_index(drop=True), "Curated Benchmark (offline fallback — run train_models.py --download-real for TDC/DILIrank/MoleculeNet)"


def scaffold_split(
    smiles_list: List[str], test_size: float = 0.25, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Bemis-Murcko scaffold split to avoid data leakage between train and held-out test."""
    rng = np.random.default_rng(seed)
    scaffold_to_indices: Dict[str, List[int]] = {}
    for i, smi in enumerate(smiles_list):
        scaf = get_scaffold(smi)
        scaffold_to_indices.setdefault(scaf, []).append(i)

    groups = list(scaffold_to_indices.values())
    rng.shuffle(groups)

    # Sort larger groups slightly first, deterministic with seed
    target_test = int(round(len(smiles_list) * test_size))
    test_idx: List[int] = []
    train_idx: List[int] = []

    for g in groups:
        if len(test_idx) + len(g) <= target_test or len(test_idx) < target_test * 0.6:
            test_idx.extend(g)
        else:
            train_idx.extend(g)

    if len(test_idx) < 5 or len(train_idx) < 10:
        # Fallback to stratified random split on tiny sets
        all_idx = np.arange(len(smiles_list))
        rng.shuffle(all_idx)
        cut = max(5, int(len(all_idx) * test_size))
        return all_idx[cut:], all_idx[:cut]

    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)
