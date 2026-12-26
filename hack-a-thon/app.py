"""Virtual Drug Testing Lab — Streamlit Web App.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.chemistry import (
    RDKIT_AVAILABLE,
    render_molecule_svg,
    resolve_input,
)
from src.explain import explain_prediction
from src.models import (
    load_or_train_models,
    predict_toxicity_profile,
    risk_tier,
)
from src.organ_svg import render_organ_diagram_svg
from src.pk_model import simulate_pk

try:
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Page config & minimal styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Virtual Drug Testing Lab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px; }
    .disclaimer-bar {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.65rem 1rem;
        font-size: 0.88rem;
        color: #1e3a8a;
        margin-bottom: 1rem;
    }
    .risk-card {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        background: #ffffff;
    }
    .risk-title { font-size: 0.88rem; color: #64748b; font-weight: 600; margin-bottom: 0.25rem; }
    .risk-value { font-size: 2rem; font-weight: 800; line-height: 1.15; }
    .risk-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-top: 0.35rem;
    }
    .trap-alert {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #dc2626;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #7f1d1d;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.92rem;
    }
    .warn-alert {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #78350f;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.92rem;
    }
    .section-card {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        background: #ffffff;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading toxicity models...")
def get_models():
    return load_or_train_models()


def _init_state():
    if "drug_query" not in st.session_state:
        st.session_state.drug_query = "thalidomide"
    if "dose_mg_kg" not in st.session_state:
        st.session_state.dose_mg_kg = 2.0
    if "species" not in st.session_state:
        st.session_state.species = "Human"


def _set_demo(name: str, dose: float, species: str = "Human"):
    st.session_state.drug_query = name
    st.session_state.dose_mg_kg = float(dose)
    st.session_state.species = species


def _render_risk_card(title: str, score: float, subtitle: str = ""):
    tier, color = risk_tier(score)
    bg_map = {"Low": "#dcfce7", "Moderate": "#fef9c3", "High": "#fee2e2"}
    txt_map = {"Low": "#166534", "Moderate": "#854d0e", "High": "#991b1b"}
    st.markdown(
        f"""
        <div class="risk-card">
          <div class="risk-title">{title}</div>
          <div class="risk-value" style="color:{color};">{score:.1f}%</div>
          <span class="risk-badge" style="background:{bg_map[tier]};color:{txt_map[tier]};">{tier} Risk</span>
          <div style="font-size:0.78rem;color:#64748b;margin-top:0.45rem;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plot_comparison(mouse: dict, human: dict):
    labels = ["Liver (DILI)", "Heart (hERG)", "Mutagenicity (Ames)", "Kidney (PK)"]
    m_vals = [mouse["dili"], mouse["herg"], mouse["ames"], mouse["kidney"]]
    h_vals = [human["dili"], human["herg"], human["ames"], human["kidney"]]

    if PLOTLY_AVAILABLE:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Mouse",
                x=labels,
                y=m_vals,
                marker_color="#64748b",
                text=[f"{v:.1f}%" for v in m_vals],
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Human",
                x=labels,
                y=h_vals,
                marker_color="#2563eb",
                text=[f"{v:.1f}%" for v in h_vals],
                textposition="outside",
            )
        )
        fig.add_hline(y=50, line_dash="dash", line_color="#dc2626", annotation_text="High-concern threshold (50%)")
        fig.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 112], title="Risk Score (%)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=35, b=20),
            height=330,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        x = range(len(labels))
        w = 0.35
        ax.bar([i - w / 2 for i in x], m_vals, width=w, label="Mouse", color="#64748b")
        ax.bar([i + w / 2 for i in x], h_vals, width=w, label="Human", color="#2563eb")
        ax.axhline(50, color="#dc2626", linestyle="--", linewidth=1, label="50% threshold")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Risk Score (%)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)


def _plot_pk(pk_selected: dict, pk_other: dict | None, ther_cmax: float):
    if PLOTLY_AVAILABLE:
        fig = go.Figure()
        t = pk_selected["time_h"]
        sp = pk_selected["species"]
        fig.add_trace(
            go.Scatter(
                x=t,
                y=pk_selected["c_blood_uM"],
                name=f"Blood ({sp})",
                line=dict(color="#2563eb", width=2.8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=pk_selected["c_liver_uM"],
                name=f"Liver ({sp})",
                line=dict(color="#dc2626", width=2.4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=pk_selected["c_kidney_uM"],
                name=f"Kidney ({sp})",
                line=dict(color="#d97706", width=2.2),
            )
        )
        if pk_other is not None:
            osp = pk_other["species"]
            fig.add_trace(
                go.Scatter(
                    x=pk_other["time_h"],
                    y=pk_other["c_blood_uM"],
                    name=f"Blood ({osp})",
                    line=dict(color="#94a3b8", width=1.8, dash="dot"),
                )
            )
        fig.add_hline(
            y=ther_cmax * 2.5,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text="Estimated tox exposure",
        )
        fig.update_layout(
            xaxis_title="Time (hours)",
            yaxis_title="Concentration (µM)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=35, b=20),
            height=340,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        t = pk_selected["time_h"]
        sp = pk_selected["species"]
        ax.plot(t, pk_selected["c_blood_uM"], label=f"Blood ({sp})", color="#2563eb", linewidth=2.2)
        ax.plot(t, pk_selected["c_liver_uM"], label=f"Liver ({sp})", color="#dc2626", linewidth=2.0)
        ax.plot(t, pk_selected["c_kidney_uM"], label=f"Kidney ({sp})", color="#d97706", linewidth=1.8)
        if pk_other is not None:
            ax.plot(
                pk_other["time_h"],
                pk_other["c_blood_uM"],
                label=f"Blood ({pk_other['species']})",
                color="#94a3b8",
                linestyle=":",
                linewidth=1.6,
            )
        ax.axhline(ther_cmax * 2.5, color="#ef4444", linestyle="--", linewidth=1, label="Est. tox exposure")
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Concentration (µM)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
def main():
    _init_state()
    bundle, metrics = get_models()

    # ---------------------- SIDEBAR: SINGLE INPUT PANEL --------------------
    with st.sidebar:
        st.markdown("## Virtual Drug Lab")
        st.caption("Input Panel")

        drug_input = st.text_input(
            "Drug name or SMILES string",
            key="drug_query",
            placeholder="e.g., thalidomide or CC(=O)Nc1ccc(O)cc1",
        )

        species = st.radio(
            "Species",
            options=["Human", "Mouse"],
            horizontal=True,
            key="species",
        )

        dose_mg_kg = st.slider(
            "Dose (mg/kg)",
            min_value=0.5,
            max_value=400.0,
            step=0.5,
            key="dose_mg_kg",
            help="Adjust dose to observe PK exposure and overdose toxicity (try Paracetamol at 15 vs 250 mg/kg).",
        )

        st.markdown("---")
        st.markdown("**Quick Demo Examples**")
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            if st.button("Thalidomide", use_container_width=True):
                _set_demo("thalidomide", 2.0, "Human")
                st.rerun()
        with col_d2:
            if st.button("Troglitazone", use_container_width=True):
                _set_demo("troglitazone", 8.0, "Human")
                st.rerun()
        if st.button("Paracetamol Overdose (250 mg/kg)", use_container_width=True):
            _set_demo("paracetamol", 250.0, "Human")
            st.rerun()
        if st.button("Paracetamol Safe Dose (15 mg/kg)", use_container_width=True):
            _set_demo("paracetamol", 15.0, "Human")
            st.rerun()

        st.markdown("---")
        explain_target = st.selectbox(
            "Explain toxicity endpoint",
            options=["Liver Toxicity (DILI)", "Heart Toxicity (hERG)", "Mutagenicity (Ames)"],
            index=0,
        )
        overlay_other_pk = st.checkbox("Overlay other species PK (Blood)", value=True)

        st.caption(
            "Other built-in drugs: aspirin, caffeine, ibuprofen, ketoconazole, "
            "doxorubicin, metformin, cisplatin."
        )

    # ---------------------- MAIN: SINGLE RESULTS DASHBOARD -----------------
    st.markdown("# Virtual Drug Testing Lab")
    st.markdown(
        '<div class="disclaimer-bar">'
        "<strong>Pre-screening tool only:</strong> This app predicts toxicity and PK exposure "
        "in silico to help prioritize candidates early. It is <strong>not</strong> a replacement "
        "for wet-lab toxicology studies or human clinical trials."
        "</div>",
        unsafe_allow_html=True,
    )

    if not RDKIT_AVAILABLE:
        st.warning(
            "RDKit is not installed in this Python environment, so structure rendering and "
            "fingerprint features are running in limited mode. Run `pip install -r requirements.txt`."
        )

    resolved, err = resolve_input(drug_input)
    if err or resolved is None:
        st.error(err or "Invalid input.")
        st.stop()

    lib = resolved.library_entry or {}
    ther_cmax = float(lib.get("therapeutic_cmax_uM", 15.0))

    # Run PK simulations for BOTH species
    from src.chemistry import compute_descriptors

    desc = compute_descriptors(resolved.canonical_smiles)
    pk_mouse = simulate_pk("Mouse", dose_mg_kg, desc["mw"], desc["logp"], desc["tpsa"])
    pk_human = simulate_pk("Human", dose_mg_kg, desc["mw"], desc["logp"], desc["tpsa"])

    # Run Toxicity predictions
    pred = predict_toxicity_profile(
        smiles=resolved.canonical_smiles,
        dose_mg_kg=dose_mg_kg,
        pk_mouse=pk_mouse,
        pk_human=pk_human,
        bundle=bundle,
        library_entry=lib if lib else None,
    )

    active_scores = pred["human"] if species == "Human" else pred["mouse"]
    pk_selected = pk_human if species == "Human" else pk_mouse
    pk_other = (pk_mouse if species == "Human" else pk_human) if overlay_other_pk else None

    # Molecule summary header
    h_left, h_right = st.columns([2.2, 1])
    with h_left:
        st.markdown(f"### {resolved.name}")
        st.caption(
            f"Source: {resolved.source}  •  Species: **{species}**  •  Dose: **{dose_mg_kg:g} mg/kg**"
        )
        st.code(resolved.canonical_smiles, language=None)
        if lib.get("known_note"):
            st.info(lib["known_note"])
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("MW", f"{desc['mw']:.1f}")
        m2.metric("cLogP", f"{desc['logp']:.2f}")
        m3.metric("TPSA", f"{desc['tpsa']:.1f} Å²")
        m4.metric("QED", f"{desc['qed']:.2f}")
        m5.metric("Lipinski", "Pass" if desc["lipinski_violations"] == 0 else f"{desc['lipinski_violations']} viol.")
    with h_right:
        st.markdown(
            render_molecule_svg(resolved.canonical_smiles, width=320, height=190),
            unsafe_allow_html=True,
        )

    # 1. Toxicity Prediction Cards
    st.markdown("---")
    st.markdown(f"### 1. Toxicity Prediction — Virtual {species}")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_risk_card(
            "Liver Toxicity (DILI)",
            active_scores["dili"],
            f"Model base: {pred['base_model_probs']['dili']:.1f}% • Dose-adjusted",
        )
    with c2:
        _render_risk_card(
            "Heart Toxicity (hERG)",
            active_scores["herg"],
            f"Model base: {pred['base_model_probs']['herg']:.1f}% • Dose-adjusted",
        )
    with c3:
        _render_risk_card(
            "Mutagenicity (Ames)",
            active_scores["ames"],
            f"Model base: {pred['base_model_probs']['ames']:.1f}% • Dose-adjusted",
        )
    with c4:
        _render_risk_card(
            "Kidney Exposure Risk",
            active_scores["kidney"],
            f"PK AUC(0–24h): {pk_selected['auc_kidney_uM_h']:.1f} µM·h",
        )

    # Species divergence callout (if any)
    if pred["species_alerts"]:
        for sa in pred["species_alerts"]:
            cls = "trap-alert" if sa["severity"] == "critical" else "warn-alert"
            icon = "🚨" if sa["severity"] == "critical" else "⚠️"
            st.markdown(
                f'<div class="{cls}">'
                f"{icon} <strong>Species Translation Alert — {sa['endpoint']}:</strong> "
                f"Appears lower risk in <strong>Mouse ({sa['mouse']:.1f}%)</strong> "
                f"but elevated in <strong>Human ({sa['human']:.1f}%)</strong> "
                f"(Δ +{sa['delta']:.1f}%). {pred['translation_reason']}"
                f"</div>",
                unsafe_allow_html=True,
            )

    # 2 & 3. Mouse vs Human Comparison + Virtual Organ View
    st.markdown("---")
    col_cmp, col_org = st.columns([1.35, 1])

    with col_cmp:
        st.markdown("### 2. Mouse vs Human Comparison")
        _plot_comparison(pred["mouse"], pred["human"])
        cmp_df = pd.DataFrame(
            [
                {
                    "Endpoint": "Liver (DILI)",
                    "Mouse (%)": pred["mouse"]["dili"],
                    "Human (%)": pred["human"]["dili"],
                    "Δ (Human − Mouse)": round(pred["human"]["dili"] - pred["mouse"]["dili"], 1),
                },
                {
                    "Endpoint": "Heart (hERG)",
                    "Mouse (%)": pred["mouse"]["herg"],
                    "Human (%)": pred["human"]["herg"],
                    "Δ (Human − Mouse)": round(pred["human"]["herg"] - pred["mouse"]["herg"], 1),
                },
                {
                    "Endpoint": "Mutagenicity (Ames)",
                    "Mouse (%)": pred["mouse"]["ames"],
                    "Human (%)": pred["human"]["ames"],
                    "Δ (Human − Mouse)": round(pred["human"]["ames"] - pred["mouse"]["ames"], 1),
                },
                {
                    "Endpoint": "Kidney (PK)",
                    "Mouse (%)": pred["mouse"]["kidney"],
                    "Human (%)": pred["human"]["kidney"],
                    "Δ (Human − Mouse)": round(pred["human"]["kidney"] - pred["mouse"]["kidney"], 1),
                },
            ]
        )
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    with col_org:
        st.markdown(f"### 3. Virtual Organ View ({species})")
        organ_svg = render_organ_diagram_svg(
            species=species,
            liver_score=active_scores["dili"],
            heart_score=active_scores["herg"],
            kidney_score=active_scores["kidney"],
        )
        st.markdown(organ_svg, unsafe_allow_html=True)

    # 4. PK Simulation
    st.markdown("---")
    st.markdown(f"### 4. Drug Concentration vs Time (ODE PK Simulation — {species})")
    pk_col_chart, pk_col_stats = st.columns([2.2, 1])
    with pk_col_chart:
        _plot_pk(pk_selected, pk_other, ther_cmax=ther_cmax)
    with pk_col_stats:
        st.markdown("**PK Parameters (0–24 h)**")
        st.metric("Blood Cmax", f"{pk_selected['cmax_blood_uM']:.2f} µM")
        st.metric("Liver Cmax", f"{pk_selected['cmax_liver_uM']:.2f} µM")
        st.metric("Kidney Cmax", f"{pk_selected['cmax_kidney_uM']:.2f} µM")
        st.metric("Tmax", f"{pk_selected['tmax_h']:.2f} h")
        st.metric("AUC (0–24h, Blood)", f"{pk_selected['auc_blood_uM_h']:.1f} µM·h")
        st.metric("Est. t½", f"{pk_selected['t_half_h']:.2f} h")
        st.caption(
            f"3-compartment SciPy ODE (`solve_ivp` Radau): Gut → Blood ↔ Liver / Kidney. "
            f"Kp(liver)={pk_selected['kp_liver']}, Kp(kidney)={pk_selected['kp_kidney']}."
        )

    # 5. Structural Explainability
    st.markdown("---")
    st.markdown(f"### 5. Structural Explanation — {explain_target}")
    ep_key = (
        "dili"
        if "Liver" in explain_target
        else "herg"
        if "Heart" in explain_target
        else "ames"
    )
    exp = explain_prediction(
        smiles=resolved.canonical_smiles,
        model=bundle["models"][ep_key],
        x=pred["features"],
        bit_info=pred["bit_info"],
        feature_names=bundle["feature_names"],
        endpoint_label=explain_target,
        alerts=pred["alerts"],
    )

    ex_left, ex_right = st.columns([1.15, 1])
    with ex_left:
        st.markdown(exp["highlighted_svg"], unsafe_allow_html=True)
        st.caption(
            f"Method: **{exp['method']}**. "
            "Red atoms/bonds drive higher toxicity risk; green reduces predicted risk."
        )
    with ex_right:
        if pred["alerts"]:
            st.markdown("**Matched Structural Alerts (SMARTS)**")
            for a in pred["alerts"]:
                st.markdown(
                    f"- **{a['name']}** (*{a['endpoint']}*): {a['description']}"
                )
        else:
            st.markdown("**Matched Structural Alerts:** None from curated SMARTS panel.")

        if exp["top_features"]:
            st.markdown("**Top Contributing Features**")
            st.dataframe(pd.DataFrame(exp["top_features"]), use_container_width=True, hide_index=True)

    # Honest Model Performance Section
    st.markdown("---")
    with st.expander("Model Accuracy (Honest Held-Out Evaluation) & Data Provenance", expanded=False):
        st.caption(
            "Metrics below are evaluated honestly on held-out test molecules "
            "(never training data). Run `python train_models.py --download-real` to retrain "
            "on full TDC / DeepChem / MoleculeNet / DILIrank datasets."
        )
        rows = []
        ep_names = {"dili": "Liver (DILI)", "herg": "Heart (hERG)", "ames": "Mutagenicity (Ames)"}
        for ep, info in metrics.items():
            rows.append(
                {
                    "Endpoint": ep_names.get(ep, ep),
                    "ROC-AUC (Held-Out)": info["roc_auc"],
                    "PR-AUC": info["pr_auc"],
                    "Accuracy": info["accuracy"],
                    "Train / Test": f"{info['n_train']} / {info['n_test']}",
                    "Split": info["split"],
                    "Model Backend": info["backend"],
                    "Data Source": info["source"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "PyTorch Geometric GNN (`GNNToxicityModel`) is implemented in `src/models.py` "
            "and can be enabled when `torch-geometric` is installed in your environment."
        )


if __name__ == "__main__":
    main()
