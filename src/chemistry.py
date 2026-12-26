import json
import logging
import os
import urllib.parse
import urllib.request

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    Lipinski,
    MACCSkeys,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold

logger = logging.getLogger(__name__)
PUBCHEM_URL = os.getenv("PUBCHEM_URL", "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name")
PUBCHEM_TIMEOUT = 4.0

DRUG_LIBRARY = {
    "thalidomide": {
        "name": "Thalidomide",
        "smiles": "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1",
        "typical_dose_mg_kg": 2.0,
        "therapeutic_cmax_uM": 3.5,
        "category": "Immunomodulator / Sedative",
        "known_note": (
            "Historically passed rodent testing yet caused severe human toxicity "
            "due to species-specific CRBN/SALL4 degradation (absent in mice). "
            "Literature note only — ML scores below do not use hardcoded species overrides."
        ),
    },
    "paracetamol": {
        "name": "Paracetamol (Acetaminophen)",
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "typical_dose_mg_kg": 15.0,
        "overdose_mg_kg": 250.0,
        "therapeutic_cmax_uM": 100.0,
        "category": "Analgesic / Antipyretic",
        "known_note": (
            "Safe at therapeutic doses (~15 mg/kg); at overdose (>=150–250 mg/kg) "
            "hepatic glutathione is depleted and CYP2E1 forms reactive NAPQI."
        ),
    },
    "acetaminophen": {
        "alias_of": "paracetamol",
    },
    "troglitazone": {
        "name": "Troglitazone",
        "smiles": "Cc1c(C)c2c(c(C)c1O)CCC(C)(COc1ccc(CC3SC(=O)NC3=O)cc1)O2",
        "typical_dose_mg_kg": 8.0,
        "therapeutic_cmax_uM": 6.5,
        "category": "Thiazolidinedione (Withdrawn)",
        "known_note": (
            "Withdrawn in 2000 for idiosyncratic human liver failure (BSEP inhibition "
            "and reactive metabolites) missed by standard rodent studies."
        ),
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
}


TOXICOPHORE_ALERTS = [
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
        "smarts": "[n;r5]1c[c,n][c,n]c1",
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
        "smarts": "C1[O,N]C1",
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


class Molecule:
    def __init__(self, name, smiles, canonical_smiles, source, entry=None):
        self.name = name
        self.smiles = smiles
        self.canonical_smiles = canonical_smiles
        self.source = source
        self.entry = entry


def lookup_library(query):
    key = query.strip().lower()
    if key in DRUG_LIBRARY:
        entry = DRUG_LIBRARY[key]
        return DRUG_LIBRARY[entry["alias_of"]] if "alias_of" in entry else entry
    for entry in DRUG_LIBRARY.values():
        if "alias_of" not in entry and key == entry["name"].lower():
            return entry
    return None


def lookup_pubchem(name, timeout=PUBCHEM_TIMEOUT):
    try:
        encoded = urllib.parse.quote(name.strip())
        url = f"{PUBCHEM_URL}/{encoded}/property/CanonicalSMILES,IsomericSMILES/JSON"
        request = urllib.request.Request(url, headers={"User-Agent": "ToxicityScreening/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        properties = data.get("PropertyTable", {}).get("Properties", [])
        if properties:
            return properties[0].get("CanonicalSMILES") or properties[0].get("IsomericSMILES")
    except Exception as error:
        logger.debug("PubChem lookup failed for %r: %s", name, error)
    return None


def resolve(query):
    text = (query or "").strip()
    if not text:
        return None, "Please enter a drug name or SMILES string."

    entry = lookup_library(text)
    if entry:
        smiles = entry["smiles"]
        canonical = clean_smiles(smiles) or smiles
        return Molecule(entry["name"], smiles, canonical, "Built-in Reference Library", entry), None

    molecule = Chem.MolFromSmiles(text)
    if molecule is not None:
        canonical = Chem.MolToSmiles(molecule, canonical=True)
        matched = next(
            (item for item in DRUG_LIBRARY.values() if "alias_of" not in item and clean_smiles(item["smiles"]) == canonical),
            None,
        )
        name = matched["name"] if matched else "Custom Compound"
        source = "Matched Reference Library" if matched else "User SMILES"
        return Molecule(name, text, canonical, source, matched), None

    found = lookup_pubchem(text)
    if found:
        canonical = clean_smiles(found) or found
        return Molecule(text.title(), found, canonical, "PubChem API", None), None

    return None, f"Could not resolve '{text}'. Enter a valid SMILES or known drug name."


def clean_smiles(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def scaffold(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return smiles
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False) or smiles
    except Exception as error:
        logger.debug("Scaffold extraction failed for %r: %s", smiles, error)
        return smiles


def descriptors(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mw = float(Descriptors.MolWt(molecule))
    logp = float(Crippen.MolLogP(molecule))
    tpsa = float(rdMolDescriptors.CalcTPSA(molecule))
    hbd = int(Lipinski.NumHDonors(molecule))
    hba = int(Lipinski.NumHAcceptors(molecule))
    return {
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(molecule)),
        "aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(molecule)),
        "heavy_atoms": int(molecule.GetNumHeavyAtoms()),
        "qed": round(float(QED.qed(molecule)), 3),
        "violations": int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10),
        "formula": rdMolDescriptors.CalcMolFormula(molecule),
    }


def morgan_vector(smiles, radius=2, size=2048):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size, includeChirality=True)
    extra = rdFingerprintGenerator.AdditionalOutput()
    extra.AllocateBitInfoMap()
    fingerprint = generator.GetFingerprint(molecule, additionalOutput=extra)
    vector = np.zeros(size, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fingerprint, vector)
    return vector, {int(bit): list(atoms) for bit, atoms in extra.GetBitInfoMap().items()}


def maccs_vector(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fingerprint = MACCSkeys.GenMACCSKeys(molecule)
    vector = np.zeros(len(fingerprint), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fingerprint, vector)
    return vector


def descriptor_names():
    return [name for name, _ in Descriptors._descList]


MORGAN_BITS = 2048
MACCS_BITS = 167


def rdkit_features(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    values = []
    for _, compute in Descriptors._descList:
        try:
            value = float(compute(molecule))
        except Exception:
            value = 0.0
        values.append(np.clip(value if np.isfinite(value) else 0.0, -1e6, 1e6))
    return np.array(values, dtype=np.float32)


def featurize(smiles):
    morgan, bit_map = morgan_vector(smiles, radius=2, size=MORGAN_BITS)
    maccs = maccs_vector(smiles)
    extra = rdkit_features(smiles)
    summary = descriptors(smiles)
    return np.concatenate([morgan, maccs, extra]).astype(np.float32), bit_map, summary, morgan


def feature_names():
    return (
        [f"fp_{index}" for index in range(MORGAN_BITS)]
        + [f"maccs_{index}" for index in range(MACCS_BITS)]
        + [f"desc_{name}" for name in descriptor_names()]
    )


def max_tanimoto(vector, matrix):
    if matrix is None or len(matrix) == 0:
        return 0.0
    query = (vector > 0).astype(np.float32)
    reference = (matrix > 0).astype(np.float32)
    overlap = reference @ query
    union = reference.sum(axis=1) + query.sum() - overlap
    return float(np.max(np.where(union > 0, overlap / union, 0.0)))


def find_alerts(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    matches = []
    for alert in TOXICOPHORE_ALERTS:
        pattern = Chem.MolFromSmarts(alert["smarts"])
        if pattern is None:
            continue
        hits = molecule.GetSubstructMatches(pattern)
        if hits:
            matches.append({
                **alert,
                "atoms": sorted({atom for group in hits for atom in group}),
                "count": len(hits),
            })
    return matches


def render_molecule(smiles, width=440, height=280, atom_weights=None, marked_atoms=None):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    AllChem.Compute2DCoords(molecule)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    rdMolDraw2D.SetDarkMode(options)
    options.clearBackground = False
    options.addStereoAnnotation = True
    options.padding = 0.08
    options.bondLineWidth = 2.0

    atoms = []
    colors = {}
    radii = {}
    bonds = []
    bond_colors = {}

    if atom_weights:
        peak = max((abs(value) for value in atom_weights.values()), default=0.0)
        if peak > 1e-8:
            for index, weight in atom_weights.items():
                scaled = weight / peak
                if abs(scaled) < 0.08:
                    continue
                strength = min(1.0, abs(scaled))
                if scaled > 0:
                    color = (0.35 + 0.40 * strength, 0.12, 0.12)
                else:
                    color = (0.10, 0.28 + 0.30 * strength, 0.18)
                atoms.append(index)
                colors[index] = color
                radii[index] = 0.38 + 0.14 * strength

            for bond in molecule.GetBonds():
                start = bond.GetBeginAtomIdx()
                end = bond.GetEndAtomIdx()
                if start in colors and end in colors:
                    if atom_weights.get(start, 0.0) * atom_weights.get(end, 0.0) > 0:
                        bonds.append(bond.GetIdx())
                        left, right = colors[start], colors[end]
                        bond_colors[bond.GetIdx()] = tuple(0.5 * (left[i] + right[i]) for i in range(3))
    elif marked_atoms:
        for index in marked_atoms:
            atoms.append(index)
            colors[index] = (0.72, 0.18, 0.18)
            radii[index] = 0.45

    if atoms:
        drawer.DrawMolecule(
            molecule,
            highlightAtoms=atoms,
            highlightAtomColors=colors,
            highlightAtomRadii=radii,
            highlightBonds=bonds,
            highlightBondColors=bond_colors,
        )
    else:
        drawer.DrawMolecule(molecule)

    drawer.FinishDrawing()
    return drawer.GetDrawingText().replace("svg:", "")
