"""Automated PDF Well Integrity Assessment (ReportLab + Matplotlib)."""
from __future__ import annotations

import io
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .diagnostics import Diagnosis, WellLimits, _exp

STATUS_COLORS = {"ACCEPTABLE": colors.HexColor("#1a7f37"), "WARNING": colors.HexColor("#b35900"),
                 "CRITICAL": colors.HexColor("#c62828")}


def diagnostic_plot(df: pd.DataFrame, d: Diagnosis, dpi=150):
    t = (pd.to_datetime(df.timestamp) - pd.to_datetime(df.timestamp).iloc[0]).dt.total_seconds() / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(t, df.annulus_pressure_psi, color="#257de0", lw=1, label="Annulus pressure")
    if "tubing_pressure_psi" in df:
        a1.plot(t, df.tubing_pressure_psi, color="#9c9c9c", lw=1, ls="--", label="Tubing pressure")
    b0, b1 = d.phases["bleed_start_h"], d.phases["bleed_end_h"]
    a1.axvspan(b0, b1, color="#f47230", alpha=0.25, label="Bleed-down")
    tb = np.linspace(0, t.iloc[-1] - b1, 300)
    e = d.fit["exp"]
    a1.plot(tb + b1, np.clip(_exp(tb, e["p_inf"], e["p0"], e["tau_h"]), 0, None), color="#191919", lw=1.2, ls=":",
            label=f"Exponential fit (tau = {e['tau_h']:.1f} h)")
    a1.axhline(d.compliance["mawop_psi"], color="#c62828", lw=1, ls="-.", label="MAWOP")
    a1.set_ylabel("Pressure (psi)"); a1.legend(fontsize=7.5, loc="best", frameon=False)
    a1.spines[["top", "right"]].set_visible(False)
    if "wellhead_temp_F" in df:
        a2.plot(t, df.wellhead_temp_F, color="#f47230", lw=1)
    a2.set_ylabel("Wellhead T (°F)"); a2.set_xlabel("Time (h)")
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); plt.close(fig); buf.seek(0)
    return buf


def build_pdf(df: pd.DataFrame, d: Diagnosis, limits: WellLimits, well_name="Well X-1", field="Demo field") -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.2 * cm,
                            bottomMargin=1.2 * cm, title=f"SCP Integrity Assessment {well_name}")
    ss = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=ss["Heading2"], textColor=colors.HexColor("#1f3b73"))
    body = ss["BodyText"]
    tstyle = TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8.5),
                         ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                         ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                         ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f4f8")),
                         ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
    st = d.compliance["status"]
    f = d.features
    story = [Paragraph("Sustained Casing Pressure: Well Integrity Assessment", ss["Title"]),
             Paragraph(f"{well_name} &nbsp;|&nbsp; {field} &nbsp;|&nbsp; {limits.annulus}-annulus &nbsp;|&nbsp; "
                       f"generated {date.today():%d %b %Y}", body), Spacer(1, 8)]
    status_tbl = Table([[f"API RP 90 STATUS: {st}"], [Paragraph(d.compliance["message"], body)]], colWidths=[17 * cm])
    status_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), STATUS_COLORS[st]),
                                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 12),
                                    ("FONT", (0, 1), (-1, 1), "Helvetica", 9), ("BOX", (0, 0), (-1, -1), 0.6, STATUS_COLORS[st])]))
    story += [status_tbl, Spacer(1, 10), Paragraph("1. Diagnosis", h)]
    story.append(Table([["Most likely source", d.label], ["Confidence", f"{100 * d.confidence:.0f}%"],
                        ["Recommended action", Paragraph(d.remediation, body)]], colWidths=[5 * cm, 12 * cm], style=tstyle))
    story += [Spacer(1, 6), Paragraph("2. Bleed-down / build-up test", h)]
    rows = [["Pressure before bleed-down", f"{f['pressure_before_bleed_psi']:.0f} psi"],
            ["Lowest pressure while bleeding", f"{f['min_during_bleed_psi']:.0f} psi ({'bled to zero' if f['bled_to_zero'] else 'did NOT bleed to zero'})"],
            ["Bleed-down duration", f"{f['bleed_duration_h']:.1f} h"],
            ["Rebuild, first hour", f"{f['rebuild_rate_first_hour_psi_hr']:.0f} psi/h ({100 * f['recharge_fraction_first_hour']:.0f}% of final)"],
            ["Exponential fit", f"plateau {d.fit['exp']['p_inf']:.0f} psi, tau {d.fit['exp']['tau_h']:.1f} h, R^2 {d.fit['exp']['r2']:.3f}"],
            ["Linear fit", f"{d.fit['lin']['slope_psi_hr']:.1f} psi/h, R^2 {d.fit['lin']['r2']:.3f}"],
            ["Temperature explains build-up", f"R^2 {f['temperature_fit_r2']:.3f} ({f['psi_per_degF']:.1f} psi/°F)"],
            ["Final pressure / tubing pressure", f"{f['plateau_over_tubing']:.2f}"]]
    story.append(Table(rows, colWidths=[6 * cm, 11 * cm], style=tstyle))
    story += [Spacer(1, 6), Image(diagnostic_plot(df, d), width=13 * cm, height=8.1 * cm), Paragraph("3. API RP 90 limits", h)]
    story.append(Table([["MAWOP", f"{d.compliance['mawop_psi']:.0f} psi (governed by {d.compliance['mawop_governed_by']})"],
                        ["20% of casing burst", f"{d.compliance['twenty_pct_burst_psi']:.0f} psi"],
                        ["Maximum recorded", f"{d.compliance['max_pressure_psi']:.0f} psi"],
                        ["Casing ratings used", f"burst {limits.miyp_psi:.0f} / next outer burst {limits.miyp_outer_psi:.0f} / "
                                                 f"inner collapse {limits.collapse_inner_psi:.0f} psi"]],
                       colWidths=[6 * cm, 11 * cm], style=tstyle))
    story += [Spacer(1, 10), Paragraph(
        "<i>Screening tool for engineering study. Limits follow API RP 90 (MAWOP) and the 20%-of-burst / 24 h "
        "bleed-down screening rule; confirm against the current editions and the operator's well integrity "
        "management system before any operational decision.</i>", body)]
    doc.build(story)
    return buf.getvalue()
