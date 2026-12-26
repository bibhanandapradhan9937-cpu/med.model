import numpy as np
import shap

from src.chemistry import MORGAN_BITS, render_molecule


def shap_values(model, matrix):
    values = shap.TreeExplainer(model).shap_values(matrix)
    if isinstance(values, list):
        return np.asarray(values[1][0], dtype=float)
    if getattr(values, "ndim", 0) == 3:
        return np.asarray(values[0, :, 1], dtype=float)
    return np.asarray(values[0], dtype=float)


def atom_weights(vector, effects, bit_map):
    weights = {}
    for index in range(min(MORGAN_BITS, len(vector))):
        if vector[index] <= 0 or index not in bit_map:
            continue
        effect = float(effects[index])
        if abs(effect) < 1e-6:
            continue
        for atom, radius in bit_map[index]:
            weights[atom] = weights.get(atom, 0.0) + effect
    return weights


def top_features(vector, effects, names, bit_map, limit=8):
    rows = []
    for index, effect in enumerate(effects):
        if index < MORGAN_BITS and vector[index] <= 0:
            continue
        if abs(effect) < 1e-4 or index >= len(names):
            continue
        name = names[index]
        if name.startswith("desc_"):
            label = f"Descriptor: {name.removeprefix('desc_')}"
        elif name.startswith("maccs_"):
            label = f"MACCS #{name.removeprefix('maccs_')}"
        else:
            bit = int(name.removeprefix("fp_"))
            atoms = sorted({atom for atom, _ in bit_map.get(bit, [])})
            label = f"Morgan #{bit} (atoms {atoms[:4]})"
        rows.append({
            "feature": label,
            "contribution": round(float(effect), 4),
            "direction": "Increases Risk" if effect > 0 else "Lowers Risk",
        })
    rows.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    return rows[:limit]


def explain(smiles, models, vector, bit_map, names):
    matrix = vector.reshape(1, -1)
    effects = np.mean([shap_values(model, matrix) for model in models], axis=0)
    weights = atom_weights(vector, effects, bit_map)
    return {
        "method": "SHAP TreeExplainer (XGBoost branch, base ML pre-PK)",
        "atom_weights": weights,
        "top_features": top_features(vector, effects, names, bit_map),
        "image": render_molecule(smiles, width=480, height=300, atom_weights=weights or None),
    }
