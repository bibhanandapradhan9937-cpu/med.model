import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.chemistry import DRUG_LIBRARY, descriptors, render_molecule, resolve
from src.explain import explain
from src.models import load_models, predict_risk, risk_tier
from src.organs import render_organs
from src.pharmacokinetics import simulate

ENDPOINTS = [
    ("dili", "Liver (DILI)", "Liver Toxicity (DILI)"),
    ("herg", "Heart (hERG)", "Heart Toxicity (hERG)"),
    ("ames", "Mutagenicity (Ames)", "Mutagenicity (Ames)"),
]

st.set_page_config(page_title="Toxicity Screening", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return load_models()


def init_state():
    defaults = {"drug_query": "", "dose": 10.0, "species": "Human"}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def show_sidebar():
    with st.sidebar:
        st.header("Inputs")
        query = st.text_input(
            "Drug name or SMILES",
            key="drug_query",
            placeholder="thalidomide or CC(=O)Nc1ccc(O)cc1",
        )
        species = st.radio("Species", options=["Human", "Mouse"], horizontal=True, key="species")
        dose = st.slider("Dose (mg/kg)", min_value=0.5, max_value=400.0, step=0.5, key="dose")
        st.divider()
        show_other = st.checkbox("Overlay other species blood PK", value=True)
        with st.expander("Built-in library"):
            names = sorted(item["name"] for item in DRUG_LIBRARY.values() if "alias_of" not in item)
            st.write(", ".join(names))
    return query, species, dose, show_other


def show_compound(molecule, summary, species, dose):
    entry = molecule.entry or {}
    lipinski = "Pass" if summary["violations"] == 0 else f"{summary['violations']} viol."
    with st.container(border=True):
        left, right = st.columns([2.2, 1], vertical_alignment="center")
        with left:
            st.subheader(molecule.name)
            category = f" · {entry['category']}" if entry.get("category") else ""
            st.caption(f"{molecule.source}{category} · {species} · {dose:g} mg/kg")
            st.code(molecule.canonical_smiles, language=None)
            if entry.get("known_note"):
                st.info(entry["known_note"])
            columns = st.columns(5)
            columns[0].metric("MW", f"{summary['mw']:.1f}")
            columns[1].metric("cLogP", f"{summary['logp']:.2f}")
            columns[2].metric("TPSA", f"{summary['tpsa']:.1f} Å²")
            columns[3].metric("QED", f"{summary['qed']:.2f}")
            columns[4].metric("Lipinski", lipinski)
        with right:
            st.image(render_molecule(molecule.canonical_smiles, width=320, height=190), width="stretch")


def show_risks(active, other, other_species, prediction, curve):
    cards = [
        ("dili", "Liver (DILI)", active["dili"], other["dili"]),
        ("herg", "Heart (hERG)", active["herg"], other["herg"]),
        ("ames", "Ames", active["ames"], other["ames"]),
        ("kidney", "Kidney (PK)", active["kidney"], other["kidney"]),
    ]
    for column, (key, label, score, other_score) in zip(st.columns(4), cards):
        tier, _ = risk_tier(score)
        with column:
            with st.container(border=True):
                st.metric(label, f"{score:.1f}%", delta=f"{score - other_score:+.1f} vs {other_species}", delta_color="inverse")
                if key == "kidney":
                    st.caption(f"{tier} · PK AUC {curve['kidney_auc']:.1f} µM·h (no ML model)")
                else:
                    domain = prediction["domain"][key]
                    base = prediction["base_risk"][key]
                    spread = prediction["uncertainty"][key]
                    st.caption(f"{tier} · ML {base:.1f}% ± {spread:.1f} · {domain['status']} (sim {domain['similarity']:.2f})")


def plot_comparison(mouse, human):
    labels = ["Liver (DILI)", "Heart (hERG)", "Ames", "Kidney (PK)"]
    mouse_values = [mouse["dili"], mouse["herg"], mouse["ames"], mouse["kidney"]]
    human_values = [human["dili"], human["herg"], human["ames"], human["kidney"]]
    figure = go.Figure()
    figure.add_trace(go.Bar(name="Mouse", x=labels, y=mouse_values, text=[f"{value:.1f}%" for value in mouse_values], textposition="outside"))
    figure.add_trace(go.Bar(name="Human", x=labels, y=human_values, text=[f"{value:.1f}%" for value in human_values], textposition="outside"))
    figure.add_hline(y=50, line_dash="dash", annotation_text="50% threshold")
    figure.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 112], title="Risk (%)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=16, r=16, t=30, b=16),
        height=300,
    )
    st.plotly_chart(figure, width="stretch")


def plot_kinetics(selected, other, reference):
    times = selected["times"]
    species = selected["species"]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=times, y=selected["blood"], name=f"Blood ({species})"))
    figure.add_trace(go.Scatter(x=times, y=selected["liver"], name=f"Liver ({species})"))
    figure.add_trace(go.Scatter(x=times, y=selected["kidney"], name=f"Kidney ({species})"))
    if other is not None:
        figure.add_trace(go.Scatter(x=other["times"], y=other["blood"], name=f"Blood ({other['species']})", line=dict(dash="dot")))
    figure.add_hline(y=reference * 2.5, line_dash="dash", annotation_text="Est. tox exposure")
    figure.update_layout(
        xaxis_title="Time (h)",
        yaxis_title="Concentration (µM)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=16, r=16, t=30, b=16),
        height=340,
    )
    st.plotly_chart(figure, width="stretch")


def show_overview(prediction, species, active):
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Mouse vs Human Risk**")
            plot_comparison(prediction["mouse"], prediction["human"])
            rows = [
                {
                    "Endpoint": label,
                    "Mouse (%)": prediction["mouse"][key],
                    "Human (%)": prediction["human"][key],
                    "Δ (H − M)": round(prediction["human"][key] - prediction["mouse"][key], 1),
                }
                for key, label in [("dili", "Liver (DILI)"), ("herg", "Heart (hERG)"), ("ames", "Mutagenicity (Ames)"), ("kidney", "Kidney (PK)")]
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with right:
        with st.container(border=True):
            st.markdown(f"**Virtual {species} Organs**")
            st.image(render_organs(species, active["dili"], active["herg"], active["kidney"]), width="stretch")


def show_kinetics(selected, other, species, reference):
    chart_column, stats_column = st.columns([2.2, 1])
    with chart_column:
        with st.container(border=True):
            st.markdown(f"**Concentration vs Time — {species}**")
            plot_kinetics(selected, other, reference)
    with stats_column:
        with st.container(border=True):
            st.markdown("**PK Parameters (0–24 h)**")
            items = [
                ("Blood Cmax", f"{selected['blood_peak']:.2f} µM"),
                ("Liver Cmax", f"{selected['liver_peak']:.2f} µM"),
                ("Kidney Cmax", f"{selected['kidney_peak']:.2f} µM"),
                ("Tmax", f"{selected['peak_time']:.2f} h"),
                ("Blood AUC", f"{selected['blood_auc']:.1f} µM·h"),
                ("Est. t½", f"{selected['half_life']:.2f} h"),
            ]
            first, second = st.columns(2)
            for index, (label, value) in enumerate(items):
                (first if index % 2 == 0 else second).metric(label, value)
            st.caption(f"3-compartment ODE (`Radau`): Kp(L)={selected['liver_partition']}, Kp(K)={selected['kidney_partition']}.")


def show_explain(molecule, prediction, bundle):
    labels = [item[1] for item in ENDPOINTS]
    picked = st.radio("Endpoint", options=labels, horizontal=True)
    key, _, title = next(item for item in ENDPOINTS if item[1] == picked)
    report = explain(
        molecule.canonical_smiles,
        bundle["endpoints"][key]["branches"]["xgboost"],
        prediction["features"],
        prediction["bit_map"],
        bundle["feature_names"],
    )

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            st.markdown(f"**Atom Attribution — {title}**")
            st.image(report["image"], width="stretch")
            st.caption(f"{report['method']} · Red increases risk · Green lowers risk")
    with right:
        with st.container(border=True):
            st.markdown("**Ensemble Branch Predictions**")
            branch_rows = [{"Branch": name.upper(), "Base Risk (%)": value} for name, value in prediction["branch_scores"][key].items()]
            st.dataframe(pd.DataFrame(branch_rows), width="stretch", hide_index=True)
            st.markdown("**Matched SMARTS Alerts**")
            if prediction["alerts"]:
                for alert in prediction["alerts"]:
                    st.markdown(f"- **{alert['name']}** (`{alert['endpoint']}`): {alert['description']}")
            else:
                st.caption("None matched.")
            st.markdown("**Top Features**")
            if report["top_features"]:
                st.dataframe(pd.DataFrame(report["top_features"]), width="stretch", hide_index=True)
            else:
                st.caption("No strong local attributions.")


def show_metrics(metrics):
    names = {"dili": "Liver (DILI)", "herg": "Heart (hERG)", "ames": "Mutagenicity (Ames)"}
    with st.container(border=True):
        st.markdown("**Out-of-Fold Scaffold CV Metrics**")
        rows = [
            {
                "Endpoint": names[key],
                "ROC-AUC": f"{item['roc_auc']:.3f} ± {item['roc_std']:.3f}",
                "PR-AUC": f"{item['pr_auc']:.3f} ± {item['pr_std']:.3f}",
                "Brier": item["brier"],
                "ECE": item["ece"],
                "Accuracy": item["accuracy"],
                "Samples": item["samples"],
                "Tier": item["tier"],
            }
            for key, item in metrics.items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        with st.expander("Per-branch scores & learned weights"):
            for key, item in metrics.items():
                st.markdown(f"**{names[key]}**")
                branch_rows = [{"Branch": name.upper(), **values} for name, values in item["branches"].items()]
                st.dataframe(pd.DataFrame(branch_rows), width="stretch", hide_index=True)
        st.caption("Source: " + " | ".join(sorted({item["source"] for item in metrics.values()})))


def main():
    init_state()
    try:
        bundle, metrics = get_models()
    except FileNotFoundError as error:
        st.title("Toxicity Screening")
        st.error(str(error))
        st.stop()
    query, species, dose, show_other = show_sidebar()

    st.title("Toxicity Screening")
    st.caption("In-silico pre-screening only. Not a substitute for wet-lab toxicology or clinical trials.")

    if not query.strip():
        st.info("Enter a drug name or SMILES string in the sidebar to begin.")
        st.stop()

    molecule, error = resolve(query)
    if error or molecule is None:
        st.error(error)
        st.stop()

    entry = molecule.entry or {}
    reference = float(entry.get("therapeutic_cmax_uM", 15.0))
    summary = descriptors(molecule.canonical_smiles)
    mouse_curve = simulate("Mouse", dose, summary["mw"], summary["logp"], summary["tpsa"])
    human_curve = simulate("Human", dose, summary["mw"], summary["logp"], summary["tpsa"])
    prediction = predict_risk(molecule.canonical_smiles, mouse_curve, human_curve, bundle, entry or None)

    is_human = species == "Human"
    active, other = (prediction["human"], prediction["mouse"]) if is_human else (prediction["mouse"], prediction["human"])
    selected_curve = human_curve if is_human else mouse_curve
    other_curve = (mouse_curve if is_human else human_curve) if show_other else None

    show_compound(molecule, summary, species, dose)
    show_risks(active, other, "Mouse" if is_human else "Human", prediction, selected_curve)

    for diff in prediction["differences"]:
        st.warning(f"**{diff['endpoint']}:** Mouse {diff['mouse']:.1f}% vs Human {diff['human']:.1f}% (Δ {diff['delta']:+.1f}%). {prediction['difference_reason']}")

    overview_tab, pk_tab, explain_tab, metrics_tab = st.tabs(["Overview", "PK Curve", "Explain", "Metrics"])
    with overview_tab:
        show_overview(prediction, species, active)
    with pk_tab:
        show_kinetics(selected_curve, other_curve, species, reference)
    with explain_tab:
        show_explain(molecule, prediction, bundle)
    with metrics_tab:
        show_metrics(metrics)


if __name__ == "__main__":
    main()
