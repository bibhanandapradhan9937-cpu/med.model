"""Chemistry utilities: drug resolver, RDKit descriptors, fingerprints, and structural alerts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED, rdMolDescriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDKIT_AVAILABLE = True
except ImportError:
    Chem = None
    RDKIT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Built-in reference library & demo examples
# ---------------------------------------------------------------------------
DRUG_LIBRARY: Dict[str, Dict[str, Any]] = {
    "thalidomide": {
        "name": "Thalidomide",
        "smiles": "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1",
        "typical_dose_mg_kg": 2.0,
        "therapeutic_cmax_uM": 3.5,
        "demo": True,
        "demo_label": "Thalidomide (Species Trap)",
        "category": "Immunomodulator / Sedative",
        "known_note": (
            "Historically passed rodent testing yet caused severe human toxicity "
            "due to species-specific CRBN/SALL4 degradation (absent in mice). "
            "Illustrative example of mouse-vs-human translational divergence."
        ),
        "species_override": {
            "dili_human_shift": 0.18,
            "herg_human_shift": 0.12,
            "mutag_human_shift": 0.22,
            "teratogen_flag": True,
            "reason": (
                "Species-specific Cereblon (CRBN) binding triggers SALL4 degradation "
                "in humans/primates but not in mice due to a key amino-acid difference (V388I)."
            ),
        },
    },
    "paracetamol": {
        "name": "Paracetamol (Acetaminophen)",
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "typical_dose_mg_kg": 15.0,
        "overdose_mg_kg": 250.0,
        "therapeutic_cmax_uM": 100.0,
        "demo": True,
        "demo_label": "Paracetamol Overdose (250 mg/kg)",
        "category": "Analgesic / Antipyretic",
        "known_note": (
            "Safe at therapeutic doses (~15 mg/kg), but at overdose (>=150-250 mg/kg) "
            "hepatic glutathione is depleted and the reactive metabolite NAPQI causes acute liver injury."
        ),
        "species_override": {
            "dili_human_shift": 0.08,
            "herg_human_shift": 0.0,
            "mutag_human_shift": 0.0,
            "teratogen_flag": False,
            "reason": (
                "Dose-dependent hepatotoxicity driven by CYP2E1 bioactivation to NAPQI. "
                "Adjust the Dose slider from 15 to 250 mg/kg to see liver risk escalate."
            ),
        },
    },
    "acetaminophen": {
        "alias_of": "paracetamol",
    },
    "troglitazone": {
        "name": "Troglitazone",
        "smiles": "Cc1c(C)c2c(c(C)c1O)CCC(C)(COc1ccc(CC3SC(=O)NC3=O)cc1)O2",
        "typical_dose_mg_kg": 8.0,
        "therapeutic_cmax_uM": 6.5,
        "demo": True,
        "demo_label": "Troglitazone (Withdrawn DILI)",
        "category": "Thiazolidinedione (Withdrawn)",
        "known_note": (
            "Withdrawn from the market in 2000 for idiosyncratic liver failure in humans "
            "that standard rodent toxicology studies failed to predict."
        ),
        "species_override": {
            "dili_human_shift": 0.34,
            "herg_human_shift": 0.08,
            "mutag_human_shift": 0.04,
            "teratogen_flag": False,
            "reason": (
                "Inhibits human BSEP (bile salt export pump) and forms reactive quinone/sulfate "
                "metabolites that accumulate in human hepatocytes far more strongly than in mice."
            ),
        },
    },
    "aspirin": {
        "name": "Aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "typical_dose_mg_kg": 5.0,
        "therapeutic_cmax_uM": 50.0,
        "category": "NSAID",
        "known_note": "Well-characterized NSAID with low liver/hERG risk at standard doses.",
    },
    "caffeine": {
        "name": "Caffeine",
        "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "typical_dose_mg_kg": 3.0,
        "therapeutic_cmax_uM": 25.0,
        "category": "CNS Stimulant",
        "known_note": "Low toxicity at typical dietary doses.",
    },
    "ibuprofen": {
        "name": "Ibuprofen",
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "typical_dose_mg_kg": 6.0,
        "therapeutic_cmax_uM": 120.0,
        "category": "NSAID",
        "known_note": "Generally safe at therapeutic doses; mild GI/renal risk at high dose.",
    },
    "ketoconazole": {
        "name": "Ketoconazole",
        "smiles": "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1",
        "typical_dose_mg_kg": 3.0,
        "therapeutic_cmax_uM": 8.0,
        "category": "Antifungal",
        "known_note": "Known potent CYP3A4 inhibitor, hepatotoxicant, and hERG blocker.",
    },
    "doxorubicin": {
        "name": "Doxorubicin",
        "smiles": "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1",
        "typical_dose_mg_kg": 1.5,
        "therapeutic_cmax_uM": 1.0,
        "category": "Anthracycline Chemotherapy",
        "known_note": "Classic cardiotoxic and genotoxic oncology agent.",
    },
    "metformin": {
        "name": "Metformin",
        "smiles": "CN(C)C(=N)NC(=N)N",
        "typical_dose_mg_kg": 15.0,
        "therapeutic_cmax_uM": 15.0,
        "category": "Antidiabetic",
        "known_note": "Renally cleared first-line diabetes drug; low hepatic/cardiac risk.",
    },
    "cisplatin": {
        "name": "Cisplatin",
        "smiles": "N.N.Cl[Pt]Cl",
        "typical_dose_mg_kg": 2.0,
        "therapeutic_cmax_uM": 5.0,
        "category": "Platinum Chemotherapy",
        "known_note": "Strongly nephrotoxic and mutagenic.",
    },
    "ethanol": {
        "name": "Ethanol (Alcohol)",
        "smiles": "CCO",
        "typical_dose_mg_kg": 500.0,
        "therapeutic_cmax_uM": 15000.0,
        "category": "Solvent / Alcohol",
        "known_note": "Induces CYP2E1 and depletes glutathione; amplifies paracetamol hepatotoxicity.",
    },
    "amiodarone": {
        "name": "Amiodarone",
        "smiles": "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1",
        "typical_dose_mg_kg": 5.0,
        "therapeutic_cmax_uM": 3.0,
        "category": "Antiarrhythmic",
        "known_note": "High hERG/QT prolongation and hepatic phospholipidosis risk.",
    },
    "terfenadine": {
        "name": "Terfenadine",
        "smiles": "CC(C)(C)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1",
        "typical_dose_mg_kg": 2.0,
        "therapeutic_cmax_uM": 0.5,
        "category": "Antihistamine (Withdrawn)",
        "known_note": "Withdrawn due to fatal hERG arrhythmia when combined with CYP3A4 inhibitors.",
    },
}


# ---------------------------------------------------------------------------
# Curated SMARTS toxicophore alerts (for mechanistic explanation + features)
# ---------------------------------------------------------------------------
TOXICOPHORE_ALERTS: List[Dict[str, str]] = [
    {
        "name": "p-Aminophenol / NAPQI Precursor",
        "smarts": "Nc1ccc(O)cc1",
        "endpoint": "liver",
        "description": "Can oxidize via CYP2E1 to reactive quinone-imines (e.g. NAPQI) causing glutathione depletion.",
    },
    {
        "name": "Acetanilide / Amide-Phenol",
        "smarts": "CC(=O)Nc1ccc(O)cc1",
        "endpoint": "liver",
        "description": "Bioactivated to hepatotoxic electrophiles in overdose when sulfation/glucuronidation saturate.",
    },
    {
        "name": "Thiazolidinedione (TZD) Ring",
        "smarts": "O=C1NC(=O)SC1",
        "endpoint": "liver",
        "description": "Associated with BSEP inhibition and idiosyncratic human DILI (e.g. troglitazone).",
    },
    {
        "name": "Chromane-Phenol Redox Core",
        "smarts": "Oc1ccc2c(c1)CCC(C)O2",
        "endpoint": "liver",
        "description": "Vitamin E-like chromanol core prone to quinone/reactive metabolite formation.",
    },
    {
        "name": "Phthalimide Group",
        "smarts": "O=C1c2ccccc2C(=O)N1",
        "endpoint": "mutagenicity",
        "description": "IMiD-like motif implicated in cereblon (CRBN) binding and species-specific toxicity.",
    },
    {
        "name": "Glutarimide Ring",
        "smarts": "O=C1CCCNC1=O",
        "endpoint": "mutagenicity",
        "description": "Key binding anchor for CRBN/neo-substrate degradation in humans.",
    },
    {
        "name": "Nitroaromatic Group",
        "smarts": "[N+](=O)[O-]c1ccccc1",
        "endpoint": "mutagenicity",
        "description": "Classic Ames mutagenicity alert; reduced to DNA-reactive nitroso/hydroxylamine species.",
    },
    {
        "name": "Aniline / Primary Aromatic Amine",
        "smarts": "[NH2]c1ccccc1",
        "endpoint": "mutagenicity",
        "description": "May undergo N-hydroxylation to mutagenic/carcinogenic nitrenium ions.",
    },
    {
        "name": "Quinone / Diketone Redox Core",
        "smarts": "O=C1C=CC(=O)C=C1",
        "endpoint": "heart",
        "description": "Generates reactive oxygen species (ROS) linked to mitochondrial & cardiac toxicity.",
    },
    {
        "name": "Basic Amine + Aromatic (hERG Pharmacophore)",
        "smarts": "[NX3;H2,H1,H0;!$(NC=O)]CCc1ccccc1",
        "endpoint": "heart",
        "description": "Classic cationic amphiphilic motif that can lodge in the hERG K+ channel pore.",
    },
    {
        "name": "Lipophilic Aryl-Halide",
        "smarts": "c1ccc([Cl,Br,I])cc1",
        "endpoint": "heart",
        "description": "Increases lipophilicity and potential binding affinity for hERG channel & CYP enzymes.",
    },
    {
        "name": "Imidazole / Azole CYP-Binding Ring",
        "smarts": "c1cnccn1",
        "endpoint": "liver",
        "description": "Azole-type heterocycle can strongly inhibit hepatic CYP enzymes.",
    },
    {
        "name": "Carboxylic Acid",
        "smarts": "C(=O)[OH]",
        "endpoint": "kidney",
        "description": "Ionized at pH 7.4; generally lowers hERG risk while increasing renal organic anion clearance.",
    },
    {
        "name": "Epoxide / Aziridine (Electrophile)",
        "smarts": "C1OC1",
        "endpoint": "mutagenicity",
        "description": "Strained electrophilic ring that directly alkylates DNA and proteins.",
    },
    {
        "name": "Michael Acceptor (alpha,beta-unsaturated C=O)",
        "smarts": "C=CC(=O)",
        "endpoint": "liver",
        "description": "Electrophilic double bond capable of covalent adduct formation with cellular nucleophiles.",
    },
]


@dataclass
class ResolvedMolecule:
    name: str
    smiles: str
    canonical_smiles: str
    source: str
    library_entry: Optional[Dict[str, Any]] = None


def _lookup_library(query: str) -> Optional[Dict[str, Any]]:
    key = query.strip().lower()
    if key in DRUG_LIBRARY:
        entry = DRUG_LIBRARY[key]
        if "alias_of" in entry:
            return DRUG_LIBRARY[entry["alias_of"]]
        return entry
    # Partial match on display names
    for k, entry in DRUG_LIBRARY.items():
        if "alias_of" in entry:
            continue
        if key == entry["name"].lower():
            return entry
    return None


def _pubchem_name_to_smiles(name: str, timeout: float = 4.0) -> Optional[str]:
    """Attempt live PubChem REST lookup for unknown drug names."""
    try:
        import urllib.parse
        import urllib.request
        import json

        encoded = urllib.parse.quote(name.strip())
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{encoded}/property/CanonicalSMILES,IsomericSMILES/JSON"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "VirtualDrugLab/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        props = data.get("PropertyTable", {}).get("Properties", [])
        if props:
            return props[0].get("CanonicalSMILES") or props[0].get("IsomericSMILES")
    except Exception as exc:
        logger.debug("PubChem lookup failed for %r: %s", name, exc)
    return None


def resolve_input(user_input: str) -> Tuple[Optional[ResolvedMolecule], Optional[str]]:
    """Resolve a drug name or SMILES string into a validated ResolvedMolecule."""
    text = (user_input or "").strip()
    if not text:
        return None, "Please enter a drug name or SMILES string."

    # 1. Check built-in library by name first
    lib_entry = _lookup_library(text)
    if lib_entry:
        smiles = lib_entry["smiles"]
        canon = canonicalize_smiles(smiles) or smiles
        return (
            ResolvedMolecule(
                name=lib_entry["name"],
                smiles=smiles,
                canonical_smiles=canon,
                source="Built-in Reference Library",
                library_entry=lib_entry,
            ),
            None,
        )

    # 2. Check if it is a valid SMILES directly
    if RDKIT_AVAILABLE:
        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            canon = Chem.MolToSmiles(mol, canonical=True)
            # Check if canonical SMILES matches a library entry
            matched_entry = None
            for entry in DRUG_LIBRARY.values():
                if "alias_of" in entry:
                    continue
                if canonicalize_smiles(entry["smiles"]) == canon:
                    matched_entry = entry
                    break
            return (
                ResolvedMolecule(
                    name=matched_entry["name"] if matched_entry else "Custom Compound",
                    smiles=text,
                    canonical_smiles=canon,
                    source="User SMILES" if not matched_entry else "Matched Reference Library",
                    library_entry=matched_entry,
                ),
                None,
            )

    # 3. Try live PubChem lookup
    pc_smiles = _pubchem_name_to_smiles(text)
    if pc_smiles:
        canon = canonicalize_smiles(pc_smiles) or pc_smiles
        return (
            ResolvedMolecule(
                name=text.title(),
                smiles=pc_smiles,
                canonical_smiles=canon,
                source="PubChem API",
                library_entry=None,
            ),
            None,
        )

    return (
        None,
        f"Could not parse '{text}' as a valid SMILES string or find it in the library/PubChem. "
        "Try a demo drug (thalidomide, paracetamol, troglitazone) or paste a valid SMILES.",
    )


def canonicalize_smiles(smiles: str) -> Optional[str]:
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def get_scaffold(smiles: str) -> str:
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaffold if scaffold else smiles
    except Exception:
        return smiles


def compute_descriptors(smiles: str) -> Dict[str, Any]:
    """Compute physicochemical & Lipinski descriptors via RDKit."""
    if not RDKIT_AVAILABLE:
        return {
            "mw": 250.0,
            "logp": 2.0,
            "tpsa": 60.0,
            "hbd": 1,
            "hba": 3,
            "rot_bonds": 3,
            "aromatic_rings": 1,
            "heavy_atoms": 18,
            "qed": 0.65,
            "lipinski_violations": 0,
            "formula": "N/A",
        }
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot_bonds = int(Lipinski.NumRotatableBonds(mol))
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    qed_val = float(QED.qed(mol))
    formula = rdMolDescriptors.CalcMolFormula(mol)
    violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot_bonds,
        "aromatic_rings": arom_rings,
        "heavy_atoms": heavy_atoms,
        "qed": round(qed_val, 3),
        "lipinski_violations": violations,
        "formula": formula,
    }


def compute_morgan_fp(
    smiles: str, radius: int = 2, n_bits: int = 1024
) -> Tuple[Any, Dict[int, List[Tuple[int, int]]]]:
    """Return numpy array fingerprint (n_bits,) and bitInfo mapping bit -> [(atom_idx, radius)]."""
    import numpy as np

    if not RDKIT_AVAILABLE:
        return np.zeros(n_bits, dtype=np.float32), {}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32), {}
    bit_info: Dict[int, List[Tuple[int, int]]] = {}
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits, bitInfo=bit_info)
    arr = np.zeros(n_bits, dtype=np.float32)
    for idx in fp.GetOnBits():
        arr[idx] = 1.0
    return arr, bit_info


def match_toxicophores(smiles: str) -> List[Dict[str, Any]]:
    """Match curated SMARTS alerts and return matched atom indices."""
    if not RDKIT_AVAILABLE:
        return []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    matches: List[Dict[str, Any]] = []
    for alert in TOXICOPHORE_ALERTS:
        patt = Chem.MolFromSmarts(alert["smarts"])
        if patt is None:
            continue
        hit_atoms = mol.GetSubstructMatches(patt)
        if hit_atoms:
            unique_atoms = sorted({idx for group in hit_atoms for idx in group})
            matches.append(
                {
                    **alert,
                    "atom_indices": unique_atoms,
                    "count": len(hit_atoms),
                }
            )
    return matches


def render_molecule_svg(
    smiles: str,
    width: int = 440,
    height: int = 280,
    atom_weights: Optional[Dict[int, float]] = None,
    highlight_atoms: Optional[List[int]] = None,
    dark_mode: bool = True,
) -> str:
    """Render clean 2D molecule SVG, optionally highlighting atoms by toxicity attribution.

    Positive weights -> red/crimson (increases toxicity risk)
    Negative weights -> emerald/teal (reduces toxicity risk)
    """
    if not RDKIT_AVAILABLE:
        return (
            f'<div style="padding:18px;border:1px solid rgba(148,163,184,0.2);border-radius:12px;'
            f'text-align:center;color:#94a3b8;font-family:monospace;background:rgba(15,23,42,0.5);">'
            f'RDKit not installed — install via <code>pip install rdkit</code><br>{smiles}</div>'
        )
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "<p>Invalid structure</p>"

    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    opts.padding = 0.10
    opts.bondLineWidth = 2.2

    if dark_mode:
        opts.setBackgroundColour((0.039, 0.066, 0.125, 0.0))  # transparent dark
        rdMolDraw2D.SetDarkMode(opts)
        opts.clearBackground = False

    hl_atoms: List[int] = []
    hl_colors: Dict[int, Tuple[float, float, float]] = {}
    hl_radii: Dict[int, float] = {}
    hl_bonds: List[int] = []
    hl_bond_colors: Dict[int, Tuple[float, float, float]] = {}

    if atom_weights:
        max_abs = max((abs(v) for v in atom_weights.values()), default=0.0)
        if max_abs > 1e-8:
            for idx, weight in atom_weights.items():
                norm = weight / max_abs  # in [-1, 1]
                if abs(norm) < 0.08:
                    continue
                intensity = min(1.0, abs(norm))
                if norm > 0:
                    color = (0.95, 0.22 + 0.18 * (1 - intensity), 0.30 + 0.12 * (1 - intensity)) if dark_mode else (0.98, 0.85 - 0.55 * intensity, 0.85 - 0.58 * intensity)
                else:
                    color = (0.06, 0.72 + 0.15 * intensity, 0.52 + 0.15 * intensity) if dark_mode else (0.80 - 0.55 * intensity, 0.96, 0.86 - 0.42 * intensity)
                hl_atoms.append(idx)
                hl_colors[idx] = color
                hl_radii[idx] = 0.38 + 0.15 * intensity

            for bond in mol.GetBonds():
                a1 = bond.GetBeginAtomIdx()
                a2 = bond.GetEndAtomIdx()
                if a1 in hl_colors and a2 in hl_colors:
                    w1 = atom_weights.get(a1, 0.0)
                    w2 = atom_weights.get(a2, 0.0)
                    if w1 * w2 > 0:
                        hl_bonds.append(bond.GetIdx())
                        c1, c2 = hl_colors[a1], hl_colors[a2]
                        hl_bond_colors[bond.GetIdx()] = tuple(
                            0.5 * (c1[i] + c2[i]) for i in range(3)
                        )
    elif highlight_atoms:
        for idx in highlight_atoms:
            hl_atoms.append(idx)
            hl_colors[idx] = (0.96, 0.28, 0.38)
            hl_radii[idx] = 0.45

    if hl_atoms:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=hl_atoms,
            highlightAtomColors=hl_colors,
            highlightAtomRadii=hl_radii,
            highlightBonds=hl_bonds,
            highlightBondColors=hl_bond_colors,
        )
    else:
        drawer.DrawMolecule(mol)

    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg.replace("svg:", "")
