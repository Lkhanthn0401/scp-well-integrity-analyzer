"""README figure: the three SCP signatures and the Monte Carlo confusion matrix."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generator import PRESETS, generate
from src.diagnostics import _exp, diagnose

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(17, 5.6))
gs = fig.add_gridspec(2, 4, height_ratios=[2.2, 1], width_ratios=[1, 1, 1, 0.85], hspace=0.12, wspace=0.32)
for k, (name, sc) in enumerate(PRESETS.items()):
    df = generate(sc); d = diagnose(df)
    t = (pd.to_datetime(df.timestamp) - pd.to_datetime(df.timestamp).iloc[0]).dt.total_seconds() / 3600
    a = fig.add_subplot(gs[0, k]); b = fig.add_subplot(gs[1, k], sharex=a)
    a.plot(t, df.annulus_pressure_psi, color=BLUE, lw=1.2, label="Annulus")
    a.plot(t, df.tubing_pressure_psi, color=GRAY, ls="--", lw=1, label="Tubing")
    for x in (a, b):
        x.axvspan(d.phases["bleed_start_h"], d.phases["bleed_end_h"], color=ORANGE, alpha=0.3, label="Bleed-down")
    b.plot(t, df.wellhead_temp_F, color=ORANGE, lw=1)
    a.set_title(f"{name}\n→ {d.label} ({100 * d.confidence:.0f}%)", loc="left", fontsize=9.5, color=INK)
    a.set_ylabel("Pressure (psi)"); b.set_ylabel("Wellhead °F"); b.set_xlabel("Time (h)")
    plt.setp(a.get_xticklabels(), visible=False)
    if k == 0:
        a.legend(frameon=False, fontsize=8, loc="center right")
ax = [None, None, None, fig.add_subplot(gs[:, 3])]
cm = pd.read_csv("results/confusion_matrix.csv", index_col=0)
order = ["thermal", "tubing_leak", "gas_migration"]; lab = ["Thermal", "Tubing leak", "Gas migration"]
cm = cm.reindex(index=order, columns=order, fill_value=0)
a = ax[3]
a.imshow(cm.values, cmap="Blues", vmin=0, vmax=100)
for i in range(3):
    for j in range(3):
        a.text(j, i, cm.values[i, j], ha="center", va="center", color="white" if cm.values[i, j] > 50 else INK, fontsize=11)
a.set_xticks(range(3), lab, rotation=20); a.set_yticks(range(3), lab)
a.set_xlabel("Predicted"); a.set_ylabel("True source")
a.set_title("300 unseen random wells:\n99.7% classified correctly", loc="left", fontsize=9.5, color=INK)
fig.savefig("figures/scp_overview.png", dpi=140, bbox_inches="tight")
