"""Virtual Drug Testing Lab — Dark Premium Multi-Drug Streamlit App with 3D Hologram.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.chemistry import RDKIT_AVAILABLE, render_molecule_svg
from src.combo import COMBO_PRESETS, evaluate_cocktail
from src.explain import explain_prediction
from src.hologram_3d import build_hologram_html
from src.models import load_or_train_models, risk_tier

try:
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Page config & Dark Premium Glassmorphism CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Virtual Drug Testing Lab • BioSim 3D",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Global Dark Obsidian Canvas */
    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(34, 211, 238, 0.10) 0%, transparent 36%),
            radial-gradient(circle at 92% 8%, rgba(99, 102, 241, 0.10) 0%, transparent 34%),
            linear-gradient(180deg, #050912 0%, #070d1a 55%, #050811 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070d1a 0%, #0a1224 100%);
        border-right: 1px solid rgba(34, 211, 238, 0.16);
    }
    .block-container { padding-top: 1.2rem; padding-bottom: 2.2rem; max-width: 1380px; }

    /* Hero Header */
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #f8fafc 0%, #67e8f9 55%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.15rem;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.94rem;
        margin-bottom: 0.85rem;
    }

    /* Disclaimer Banner */
    .disclaimer-bar {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(34, 211, 238, 0.24);
        border-left: 3px solid #22d3ee;
        border-radius: 10px;
        padding: 0.62rem 1rem;
        font-size: 0.84rem;
        color: #cbd5e1;
        margin-bottom: 1.1rem;
        backdrop-filter: blur(10px);
    }

    /* Glass Risk KPI Cards */
    .risk-card {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.82), rgba(9, 15, 28, 0.88));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .risk-card:hover { border-color: rgba(34, 211, 238, 0.42); }
    .risk-title { font-size: 0.80rem; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }
    .risk-value { font-size: 2.05rem; font-weight: 800; line-height: 1.2; margin: 0.2rem 0; }
    .risk-badge {
        display: inline-block;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .risk-sub { font-size: 0.76rem; color: #64748b; margin-top: 0.48rem; }

    /* Section Header */
    .sec-head {
        font-size: 1.08rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: 0.01em;
        margin: 0.4rem 0 0.6rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .sec-pill {
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        background: rgba(34, 211, 238, 0.12);
        color: #67e8f9;
        border: 1px solid rgba(34, 211, 238, 0.28);
    }

    /* Alert Cards */
    .trap-alert {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.36), rgba(30, 10, 20, 0.72));
        border: 1px solid rgba(244, 63, 94, 0.48);
        border-left: 4px solid #f43f5e;
        border-radius: 10px;
        padding: 0.72rem 1rem;
        color: #ffe4e6;
        margin: 0.45rem 0;
        font-size: 0.89rem;
    }
    .warn-alert {
        background: linear-gradient(135deg, rgba(120, 53, 15, 0.34), rgba(28, 18, 8, 0.70));
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 0.72rem 1rem;
        color: #fef3c7;
        margin: 0.45rem 0;
        font-size: 0.89rem;
    }
    .ddi-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(244, 63, 94, 0.34);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.55rem;
    }
    .mol-chip {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.5rem;
    }

    hr { border-color: rgba(148, 163, 184, 0.14) !important; margin: 1.15rem 0 !important; }
    .stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(34, 211, 238, 0.28);
        background: rgba(15, 23, 42, 0.85);
        color: #e2e8f0;
        font-weight: 600;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        border-color: #22d3ee;
        background: rgba(34, 211, 238, 0.14);
        color: #67e8f9;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing toxicity models...")
def get_models():
    return load_or_train_models()


def _init_state():
    if "cocktail" not in st.session_state:
        st.session_state.cocktail = [
            {"query": "paracetamol", "dose_mg_kg": 100.0},
            {"query": "ethanol", "dose_mg_kg": 1500.0},
        ]
    if "species" not in st.session_state:
        st.session_state.species = "Human"


def _apply_preset(preset_name: str):
    st.session_state.cocktail = [dict(row) for row in COMBO_PRESETS[preset_name]]


def _dark_risk_color(score: float) -> tuple[str, str, str, str]:
    tier, _ = risk_tier(score)
    if tier == "Low":
        return tier, "#10b981", "rgba(16,185,129,0.16)", "#6ee7b7"
    if tier == "Moderate":
        return tier, "#f59e0b", "rgba(245,158,11,0.16)", "#fcd34d"
    return tier, "#f43f5e", "rgba(244,63,94,0.18)", "#fda4af"


def _render_risk_card(title: str, score: float, subtitle: str = ""):
    tier, color, bg, txt = _dark_risk_color(score)
    st.markdown(
        f"""
        <div class="risk-card" style="border-top: 2px solid {color};">
          <div class="risk-title">{title}</div>
          <div class="risk-value" style="color:{color};">{score:.1f}%</div>
          <span class="risk-badge" style="background:{bg};color:{txt};border:1px solid {color}55;">{tier} Risk</span>
          <div class="risk-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plot_comparison(mouse: dict, human: dict):
    labels = ["Liver (DILI)", "Heart (hERG)", "Mutagenicity", "Kidney (PK)"]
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
                textfont=dict(color="#cbd5e1"),
            )
        )
        fig.add_trace(
            go.Bar(
                name="Human",
                x=labels,
                y=h_vals,
                marker_color="#22d3ee",
                text=[f"{v:.1f}%" for v in h_vals],
                textposition="outside",
                textfont=dict(color="#67e8f9"),
            )
        )
        fig.add_hline(
            y=50,
            line_dash="dash",
            line_color="#f43f5e",
            annotation_text="High-concern threshold (50%)",
            annotation_font_color="#fda4af",
        )
        fig.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            yaxis=dict(range=[0, 114], title="Risk Score (%)", gridcolor="rgba(148,163,184,0.12)"),
            xaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=16, r=16, t=36, b=16),
            height=320,
            font=dict(color="#cbd5e1"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        fig.patch.set_facecolor("#070d1a")
        ax.set_facecolor("#0f172a")
        x = range(len(labels))
        w = 0.35
        ax.bar([i - w / 2 for i in x], m_vals, width=w, label="Mouse", color="#64748b")
        ax.bar([i + w / 2 for i in x], h_vals, width=w, label="Human", color="#22d3ee")
        ax.axhline(50, color="#f43f5e", linestyle="--", linewidth=1)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, color="#e2e8f0")
        ax.tick_params(colors="#cbd5e1")
        ax.set_ylim(0, 110)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)


def _plot_pk(result: dict, species: str, overlay_agents: bool = True, overlay_other: bool = True):
    pk_sel = result["pk_total_human"] if species == "Human" else result["pk_total_mouse"]
    pk_oth = result["pk_total_mouse"] if species == "Human" else result["pk_total_human"]
    t = pk_sel["time_h"]

    if PLOTLY_AVAILABLE:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=t,
                y=pk_sel["c_blood_uM"],
                name=f"Total Blood ({species})",
                line=dict(color="#22d3ee", width=3.0),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=pk_sel["c_liver_uM"],
                name=f"Total Liver ({species})",
                line=dict(color="#f43f5e", width=2.4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=pk_sel["c_kidney_uM"],
                name=f"Total Kidney ({species})",
                line=dict(color="#f59e0b", width=2.2),
            )
        )
        if overlay_other:
            fig.add_trace(
                go.Scatter(
                    x=pk_oth["time_h"],
                    y=pk_oth["c_blood_uM"],
                    name=f"Total Blood ({pk_oth['species']})",
                    line=dict(color="#94a3b8", width=1.8, dash="dot"),
                )
            )
        if overlay_agents and result["is_combo"]:
            palette = ["#a78bfa", "#34d399", "#fb7185", "#fbbf24", "#60a5fa"]
            for idx, it in enumerate(result["items"]):
                pk_it = it["pk_human"] if species == "Human" else it["pk_mouse"]
                fig.add_trace(
                    go.Scatter(
                        x=pk_it["time_h"],
                        y=pk_it["c_blood_uM"],
                        name=f"{it['resolved'].name} ({it['dose_mg_kg']:g} mg/kg)",
                        line=dict(color=palette[idx % len(palette)], width=1.5, dash="dash"),
                        opacity=0.82,
                    )
                )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            xaxis=dict(title="Time (hours)", gridcolor="rgba(148,163,184,0.10)"),
            yaxis=dict(title="Concentration (µM)", gridcolor="rgba(148,163,184,0.10)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=16, r=16, t=36, b=16),
            height=345,
            font=dict(color="#cbd5e1"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        fig.patch.set_facecolor("#070d1a")
        ax.set_facecolor("#0f172a")
        ax.plot(t, pk_sel["c_blood_uM"], label=f"Blood ({species})", color="#22d3ee", linewidth=2.2)
        ax.plot(t, pk_sel["c_liver_uM"], label=f"Liver ({species})", color="#f43f5e", linewidth=2.0)
        ax.plot(t, pk_sel["c_kidney_uM"], label=f"Kidney ({species})", color="#f59e0b", linewidth=1.8)
        ax.tick_params(colors="#cbd5e1")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    _init_state()
    bundle, metrics = get_models()

    # ---------------------- SIDEBAR: MULTI-DRUG INPUT PANEL ----------------
    with st.sidebar:
        st.markdown("## 🧬 BioSim Control Panel")
        species = st.radio(
            "Target Virtual Species",
            options=["Human", "Mouse"],
            horizontal=True,
            key="species",
        )

        st.markdown("---")
        preset = st.selectbox(
            "Quick Preset / Cocktail",
            options=["— Custom —"] + list(COMBO_PRESETS.keys()),
            index=0,
        )
        if preset != "— Custom —":
            if st.button("Load Preset", use_container_width=True):
                _apply_preset(preset)
                st.rerun()

        st.markdown("---")
        st.markdown("**Active Drugs & Chemicals**")
        st.caption("Add multiple agents at exact doses (mg/kg) to simulate combined toxicity & DDI.")

        to_remove = None
        for idx, row in enumerate(st.session_state.cocktail):
            with st.container():
                c_q, c_del = st.columns([4.2, 1])
                with c_q:
                    new_q = st.text_input(
                        f"Agent #{idx + 1}",
                        value=row["query"],
                        key=f"q_{idx}",
                        placeholder="drug name or SMILES",
                        label_visibility="collapsed",
                    )
                with c_del:
                    if st.button("✕", key=f"del_{idx}", help="Remove agent", use_container_width=True):
                        if len(st.session_state.cocktail) > 1:
                            to_remove = idx
                new_d = st.number_input(
                    f"Dose #{idx + 1} (mg/kg)",
                    min_value=0.1,
                    max_value=5000.0,
                    value=float(row["dose_mg_kg"]),
                    step=1.0,
                    key=f"d_{idx}",
                )
                st.session_state.cocktail[idx] = {"query": new_q, "dose_mg_kg": float(new_d)}

        if to_remove is not None:
            st.session_state.cocktail.pop(to_remove)
            st.rerun()

        if st.button("+ Add Drug / Chemical", use_container_width=True):
            st.session_state.cocktail.append({"query": "aspirin", "dose_mg_kg": 10.0})
            st.rerun()

        st.markdown("---")
        explain_target = st.selectbox(
            "Explain toxicity endpoint",
            options=["Liver Toxicity (DILI)", "Heart Toxicity (hERG)", "Mutagenicity (Ames)"],
            index=0,
        )
        overlay_agents = st.checkbox("Show individual PK curves", value=True)
        overlay_other = st.checkbox("Overlay other species Blood PK", value=True)

        st.caption(
            "Built-in library: thalidomide, paracetamol, troglitazone, ethanol, "
            "ketoconazole, amiodarone, terfenadine, aspirin, caffeine, ibuprofen, "
            "doxorubicin, metformin, cisplatin — or any valid SMILES."
        )

    # ---------------------- MAIN: PREMIUM DARK DASHBOARD -------------------
    st.markdown('<div class="hero-title">Virtual Drug Testing Lab</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">In-silico multi-drug toxicology, Drug-Drug Interaction (DDI) screening, '
        'ODE pharmacokinetics &amp; interactive 3D Bio-Hologram</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer-bar">'
        "<strong>Pre-screening tool only:</strong> Predicts toxicity, exposure, and interaction risks "
        "in silico to prioritize candidates early. <strong>Not</strong> a replacement for wet-lab "
        "toxicology studies or human clinical trials."
        "</div>",
        unsafe_allow_html=True,
    )

    if not RDKIT_AVAILABLE:
        st.warning("RDKit is not installed in this environment. Install `requirements.txt` for full features.")

    result, errors = evaluate_cocktail(st.session_state.cocktail, bundle)
    for e in errors:
        st.warning(e)
    if result is None:
        st.error("Please enter at least one valid drug name or SMILES string in the sidebar.")
        st.stop()

    active_scores = result["human"] if species == "Human" else result["mouse"]
    pk_sel = result["pk_total_human"] if species == "Human" else result["pk_total_mouse"]
    items = result["items"]
    has_ddi = len(result["interactions"]) > 0

    # Active Cocktail Summary Chips
    chip_cols = st.columns(min(len(items), 4))
    for i, it in enumerate(items):
        with chip_cols[i % len(chip_cols)]:
            st.markdown(
                f"""
                <div class="mol-chip">
                  <div style="font-size:0.72rem;color:#67e8f9;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;">
                    Agent #{i + 1} • {it['dose_mg_kg']:g} mg/kg
                  </div>
                  <div style="font-size:1.0rem;font-weight:700;color:#f8fafc;margin-top:0.15rem;">
                    {it['resolved'].name}
                  </div>
                  <div style="font-size:0.74rem;color:#94a3b8;font-family:monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                    {it['resolved'].canonical_smiles}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 1. Combined Toxicity KPI Cards
    mode_tag = f"COCKTAIL ({len(items)} AGENTS)" if result["is_combo"] else "SINGLE AGENT"
    st.markdown(
        f'<div class="sec-head">1. Toxicity Risk Profile — Virtual {species} '
        f'<span class="sec-pill">{mode_tag}</span></div>',
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4 = st.columns(4)
    syn = result["synergy"]
    with k1:
        extra = f" • DDI +{syn['dili']:.0f}%" if syn["dili"] > 0 else ""
        _render_risk_card("Liver Toxicity (DILI)", active_scores["dili"], f"Liver Cmax: {pk_sel['cmax_liver_uM']:.1f} µM{extra}")
    with k2:
        extra = f" • DDI +{syn['herg']:.0f}%" if syn["herg"] > 0 else ""
        _render_risk_card("Heart Toxicity (hERG)", active_scores["herg"], f"Blood Cmax: {pk_sel['cmax_blood_uM']:.1f} µM{extra}")
    with k3:
        extra = f" • DDI +{syn['ames']:.0f}%" if syn["ames"] > 0 else ""
        _render_risk_card("Mutagenicity (Ames)", active_scores["ames"], f"DNA / Genotoxicity risk{extra}")
    with k4:
        extra = f" • DDI +{syn['kidney']:.0f}%" if syn["kidney"] > 0 else ""
        _render_risk_card("Kidney Exposure Risk", active_scores["kidney"], f"AUC(0–24h): {pk_sel['auc_kidney_uM_h']:.1f} µM·h{extra}")

    # Species & DDI Alerts
    if result["species_alerts"]:
        for sa in result["species_alerts"]:
            cls = "trap-alert" if sa["severity"] == "critical" else "warn-alert"
            icon = "🚨" if sa["severity"] == "critical" else "⚠️"
            st.markdown(
                f'<div class="{cls}">{icon} <strong>Species Translation Alert — {sa["endpoint"]}:</strong> '
                f'Lower in <strong>Mouse ({sa["mouse"]:.1f}%)</strong> vs <strong>Human ({sa["human"]:.1f}%)</strong> '
                f'(Δ +{sa["delta"]:.1f}%). {result["translation_reason"]}</div>',
                unsafe_allow_html=True,
            )

    if has_ddi:
        st.markdown(
            '<div class="sec-head" style="margin-top:0.8rem;">Detected Drug-Drug / Chemical Interactions '
            '<span class="sec-pill" style="color:#fda4af;border-color:rgba(244,63,94,0.4);background:rgba(244,63,94,0.12);">SYNERGY</span></div>',
            unsafe_allow_html=True,
        )
        for inter in result["interactions"]:
            badge_col = "#f43f5e" if inter["severity"] == "critical" else "#f59e0b"
            st.markdown(
                f"""
                <div class="ddi-card" style="border-left:3px solid {badge_col};">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="color:#f8fafc;">{inter['pair']} — <span style="color:{badge_col};">{inter['endpoint']}</span></strong>
                    <span style="font-size:0.78rem;font-weight:700;color:{badge_col};background:{badge_col}22;padding:2px 8px;border-radius:999px;">{inter['shift_pct']}</span>
                  </div>
                  <div style="font-size:0.84rem;color:#cbd5e1;margin-top:0.25rem;">{inter['mechanism']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 2. Interactive 3D Hologram + 3. Mouse vs Human Comparison
    st.markdown("---")
    col_holo, col_cmp = st.columns([1.05, 1.15])

    with col_holo:
        st.markdown(
            f'<div class="sec-head">2. Interactive 3D Bio-Hologram <span class="sec-pill">HUMAN / MOUSE</span></div>',
            unsafe_allow_html=True,
        )
        holo_html = build_hologram_html(
            species=species,
            liver_score=active_scores["dili"],
            heart_score=active_scores["herg"],
            kidney_score=active_scores["kidney"],
            compound_count=len(items),
            has_ddi=has_ddi,
            height_px=470,
        )
        components.html(holo_html, height=480, scrolling=False)

    with col_cmp:
        st.markdown(
            '<div class="sec-head">3. Mouse vs Human Comparison</div>',
            unsafe_allow_html=True,
        )
        _plot_comparison(result["mouse"], result["human"])
        cmp_df = pd.DataFrame(
            [
                {
                    "Endpoint": "Liver (DILI)",
                    "Mouse (%)": result["mouse"]["dili"],
                    "Human (%)": result["human"]["dili"],
                    "Δ (Human−Mouse)": round(result["human"]["dili"] - result["mouse"]["dili"], 1),
                },
                {
                    "Endpoint": "Heart (hERG)",
                    "Mouse (%)": result["mouse"]["herg"],
                    "Human (%)": result["human"]["herg"],
                    "Δ (Human−Mouse)": round(result["human"]["herg"] - result["mouse"]["herg"], 1),
                },
                {
                    "Endpoint": "Mutagenicity",
                    "Mouse (%)": result["mouse"]["ames"],
                    "Human (%)": result["human"]["ames"],
                    "Δ (Human−Mouse)": round(result["human"]["ames"] - result["mouse"]["ames"], 1),
                },
                {
                    "Endpoint": "Kidney (PK)",
                    "Mouse (%)": result["mouse"]["kidney"],
                    "Human (%)": result["human"]["kidney"],
                    "Δ (Human−Mouse)": round(result["human"]["kidney"] - result["mouse"]["kidney"], 1),
                },
            ]
        )
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    # Individual Agent Breakdown (when 2+ drugs are added)
    if result["is_combo"]:
        st.markdown("---")
        st.markdown('<div class="sec-head">Individual Compound Contributions</div>', unsafe_allow_html=True)
        breakdown = []
        for it in items:
            sp_sc = it["pred"]["human"] if species == "Human" else it["pred"]["mouse"]
            breakdown.append(
                {
                    "Compound": it["resolved"].name,
                    "Dose (mg/kg)": it["dose_mg_kg"],
                    "MW": it["desc"]["mw"],
                    "cLogP": it["desc"]["logp"],
                    f"{species} Liver (%)": sp_sc["dili"],
                    f"{species} Heart (%)": sp_sc["herg"],
                    f"{species} Ames (%)": sp_sc["ames"],
                    f"{species} Kidney (%)": sp_sc["kidney"],
                }
            )
        st.dataframe(pd.DataFrame(breakdown), use_container_width=True, hide_index=True)

    # 4. PK Simulation
    st.markdown("---")
    st.markdown(
        f'<div class="sec-head">4. Multi-Drug PK Simulation (3-Compartment ODE — {species})</div>',
        unsafe_allow_html=True,
    )
    pk_chart, pk_stats = st.columns([2.2, 1])
    with pk_chart:
        _plot_pk(result, species=species, overlay_agents=overlay_agents, overlay_other=overlay_other)
    with pk_stats:
        st.metric("Total Blood Cmax", f"{pk_sel['cmax_blood_uM']:.2f} µM")
        st.metric("Total Liver Cmax", f"{pk_sel['cmax_liver_uM']:.2f} µM")
        st.metric("Total Kidney Cmax", f"{pk_sel['cmax_kidney_uM']:.2f} µM")
        st.metric("Tmax", f"{pk_sel['tmax_h']:.2f} h")
        st.metric("Blood AUC (0–24h)", f"{pk_sel['auc_blood_uM_h']:.1f} µM·h")
        st.metric("Avg Est. t½", f"{pk_sel['t_half_h']:.2f} h")

    # 5. Structural Explainability (per selected compound)
    st.markdown("---")
    st.markdown(
        f'<div class="sec-head">5. Structural Explanation — {explain_target} <span class="sec-pill">SHAP</span></div>',
        unsafe_allow_html=True,
    )
    if len(items) > 1:
        pick_idx = st.selectbox(
            "Inspect toxicophore drivers for compound:",
            options=list(range(len(items))),
            format_func=lambda i: f"{items[i]['resolved'].name} ({items[i]['dose_mg_kg']:g} mg/kg)",
        )
    else:
        pick_idx = 0

    sel_item = items[pick_idx]
    ep_key = "dili" if "Liver" in explain_target else "herg" if "Heart" in explain_target else "ames"
    exp = explain_prediction(
        smiles=sel_item["resolved"].canonical_smiles,
        model=bundle["models"][ep_key],
        x=sel_item["pred"]["features"],
        bit_info=sel_item["pred"]["bit_info"],
        feature_names=bundle["feature_names"],
        endpoint_label=explain_target,
        alerts=sel_item["pred"]["alerts"],
    )

    ex_left, ex_right = st.columns([1.1, 1])
    with ex_left:
        st.markdown(
            f'<div style="background:rgba(10,16,30,0.8);border:1px solid rgba(34,211,238,0.2);'
            f'border-radius:14px;padding:0.6rem;text-align:center;">{exp["highlighted_svg"]}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Method: **{exp['method']}** • Red atoms drive higher toxicity risk; emerald reduces risk."
        )
    with ex_right:
        if sel_item["pred"]["alerts"]:
            st.markdown("**Matched Structural Alerts (SMARTS)**")
            for a in sel_item["pred"]["alerts"]:
                st.markdown(f"- **{a['name']}** (*{a['endpoint']}*): {a['description']}")
        else:
            st.markdown("**Matched Structural Alerts:** None from curated SMARTS panel.")
        if exp["top_features"]:
            st.markdown("**Top Contributing Features**")
            st.dataframe(pd.DataFrame(exp["top_features"]), use_container_width=True, hide_index=True)

    # Model Honesty Panel
    st.markdown("---")
    with st.expander("Model Accuracy (Honest Held-Out Evaluation) & Data Provenance", expanded=False):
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
                    "Backend": info["backend"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "Curated offline benchmark metrics shown above. Run `python train_models.py --download-real` "
            "after installing `PyTDC` / `deepchem` / `torch-geometric` to retrain on full external datasets."
        )


if __name__ == "__main__":
    main()
