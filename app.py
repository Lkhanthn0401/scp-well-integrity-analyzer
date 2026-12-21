"""
SCP Well Integrity Analyzer: Streamlit dashboard.

    streamlit run app.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data_generator import PRESETS, generate
from src.diagnostics import LABELS, WellLimits, _exp, diagnose
from src.report_builder import build_pdf

st.set_page_config(page_title="SCP Well Integrity Analyzer", page_icon="🛢️", layout="wide")
st.markdown("""<style>
.status {padding:14px 18px;border-radius:12px;color:white;font-weight:700;font-size:1.15rem;margin-bottom:6px}
.sub {color:#6b7280}
</style>""", unsafe_allow_html=True)
COL = {"ACCEPTABLE": "#1a7f37", "WARNING": "#b35900", "CRITICAL": "#c62828"}

st.sidebar.header("🛢️ Well")
well = st.sidebar.text_input("Well name", "X-1")
source = st.sidebar.radio("Data", ["Demo well", "Upload CSV"])
if source == "Demo well":
    preset = st.sidebar.selectbox("Scenario", list(PRESETS))
    df = generate(PRESETS[preset])
    default_ann = "A" if "A-annulus" in preset else "B"
else:
    up = st.sidebar.file_uploader("CSV: timestamp, annulus_pressure_psi [, tubing_pressure_psi, wellhead_temp_F, bleed_valve_open]", type="csv")
    if up is None:
        st.info("Upload a CSV, or switch to a demo well. Sample files are in `sample_data/`.")
        st.stop()
    df = pd.read_csv(up)
    default_ann = "B"

st.sidebar.header("📏 API RP 90 limits")
ann = st.sidebar.selectbox("Annulus", ["A", "B", "C", "D"], index=["A", "B", "C", "D"].index(default_ann))
burst = st.sidebar.number_input("Burst (MIYP) of this casing, psi", 500, 20000, 7240 if ann == "A" else 5750, 10)
outer = st.sidebar.number_input("Burst of next outer casing, psi", 500, 20000, 5750 if ann == "A" else 3520, 10)
collapse = st.sidebar.number_input("Collapse of next inner tubular, psi", 500, 20000, 7020 if ann == "A" else 6350, 10)
lim = WellLimits(ann, burst, outer, collapse)

try:
    d = diagnose(df, lim)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not analyse this file: {e}")
    st.stop()

st.title("Sustained Casing Pressure Diagnostics")
st.markdown(f"<span class='sub'>Well {well} · {ann}-annulus · bleed-down / build-up test per API RP 90</span>", unsafe_allow_html=True)
c = d.compliance
st.markdown(f"<div class='status' style='background:{COL[c['status']]}'>API RP 90 status: {c['status']}</div>", unsafe_allow_html=True)
st.write(c["message"])

m = st.columns(4)
m[0].metric("Diagnosis", d.label)
m[1].metric("Confidence", f"{100 * d.confidence:.0f}%")
m[2].metric("Max pressure", f"{c['max_pressure_psi']:.0f} psi", f"MAWOP {c['mawop_psi']:.0f} psi", delta_color="off")
m[3].metric("Rebuild, 1st hour", f"{d.features['rebuild_rate_first_hour_psi_hr']:.0f} psi/h")

t = (pd.to_datetime(df.timestamp) - pd.to_datetime(df.timestamp).iloc[0]).dt.total_seconds() / 3600
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
fig.add_trace(go.Scatter(x=t, y=df.annulus_pressure_psi, name="Annulus pressure", line=dict(color="#257de0", width=1.5)), 1, 1)
if "tubing_pressure_psi" in df:
    fig.add_trace(go.Scatter(x=t, y=df.tubing_pressure_psi, name="Tubing pressure", line=dict(color="#9c9c9c", dash="dash")), 1, 1)
b0, b1 = d.phases["bleed_start_h"], d.phases["bleed_end_h"]
tb = t[t >= b1] - b1
e = d.fit["exp"]
fig.add_trace(go.Scatter(x=tb + b1, y=_exp(tb, e["p_inf"], e["p0"], e["tau_h"]).clip(lower=0), name=f"Exponential fit (τ {e['tau_h']:.1f} h)",
                         line=dict(color="#191919", dash="dot")), 1, 1)
fig.add_vrect(x0=b0, x1=b1, fillcolor="#f47230", opacity=0.2, line_width=0, annotation_text="bleed-down", row=1, col=1)
fig.add_vrect(x0=b1, x1=float(t.iloc[-1]), fillcolor="#257de0", opacity=0.05, line_width=0, annotation_text="build-up", row=1, col=1)
fig.add_hline(y=c["mawop_psi"], line=dict(color="#c62828", dash="dashdot"), annotation_text="MAWOP", row=1, col=1)
fig.add_hline(y=c["twenty_pct_burst_psi"], line=dict(color="#b35900", dash="dot"), annotation_text="20% burst", row=1, col=1)
if "wellhead_temp_F" in df:
    fig.add_trace(go.Scatter(x=t, y=df.wellhead_temp_F, name="Wellhead temperature", line=dict(color="#f47230")), 2, 1)
fig.update_yaxes(title="psi", row=1, col=1); fig.update_yaxes(title="°F", row=2, col=1)
fig.update_xaxes(title="Time (h)", row=2, col=1)
fig.update_layout(height=620, legend=dict(orientation="h", y=1.08), margin=dict(t=40))
st.plotly_chart(fig, width="stretch")

l, r = st.columns(2)
with l:
    st.subheader("Why this diagnosis")
    st.bar_chart(pd.Series({LABELS[k]: v for k, v in d.scores.items()}, name="evidence score"), horizontal=True)
    st.markdown(f"**Recommended action:** {d.remediation}")
with r:
    st.subheader("Test features")
    f = d.features
    st.dataframe(pd.DataFrame({"Value": {
        "Pressure before bleed-down": f"{f['pressure_before_bleed_psi']:.0f} psi",
        "Lowest while bleeding": f"{f['min_during_bleed_psi']:.0f} psi",
        "Bled to zero": "yes" if f["bled_to_zero"] else "NO",
        "Rebuilt in first hour": f"{100 * f['recharge_fraction_first_hour']:.0f}% of final",
        "Build-up time constant τ": f"{e['tau_h']:.1f} h (R² {e['r2']:.3f})",
        "Temperature explains build-up": f"R² {f['temperature_fit_r2']:.3f}",
        "Final / tubing pressure": f"{f['plateau_over_tubing']:.2f}",
        "MAWOP governed by": c["mawop_governed_by"]}}), width="stretch")

st.download_button("📄 Download PDF integrity report", build_pdf(df, d, lim, well_name=well),
                   file_name=f"SCP_report_{well}.pdf", mime="application/pdf", type="primary")
