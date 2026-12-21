"""
SCP diagnostics: find the bleed-down, characterise the build-up, classify the
pressure source and check it against API RP 90 limits.

Classification evidence (each scored 0-1):

| Source          | Evidence                                                                 |
|-----------------|--------------------------------------------------------------------------|
| Tubing / packer | fails to bleed to zero; recharges within hours; plateau ~ tubing pressure |
| Thermal         | pressure follows wellhead temperature; little rebuild without heating     |
| Gas migration   | slow exponential rebuild (tau of many hours) independent of temperature   |
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

LABELS = {"thermal": "Thermal expansion", "tubing_leak": "Tubing / packer leak",
          "gas_migration": "Gas migration through cement", "inconclusive": "Inconclusive"}

REMEDIATION = {
    "thermal": "No integrity failure. Bleed off as needed after temperature changes, record volumes; "
               "consider a gas or foam cushion to absorb thermal expansion.",
    "tubing_leak": "Tubing or packer integrity failure. Confirm with a tubing pressure test or leak "
                   "detection log, then workover to replace the leaking tubing or reset the packer.",
    "gas_migration": "Cement barrier failure. Monitor build-up trend and bleed-off volumes; plan "
                     "remediation (squeeze cementing, casing-annulus remediation / top-down sealant) "
                     "and a dispensation request if limits are approached.",
    "inconclusive": "Repeat the bleed-down / build-up test with longer monitoring and fluid sampling.",
}


@dataclass
class WellLimits:
    annulus: str = "B"                  # "A" or "B"/"C"/... (outer annuli)
    miyp_psi: float = 5750.0            # minimum internal yield (burst) of the casing being evaluated
    miyp_outer_psi: float = 3520.0      # burst of the next outer casing
    collapse_inner_psi: float = 6350.0  # collapse rating of the next inner tubular

    def mawop(self):
        """API RP 90 MAWOP: the lowest of the three limits."""
        frac = 0.5 if self.annulus.upper() == "A" else 0.3
        parts = {f"{int(frac * 100)}% of casing burst": frac * self.miyp_psi,
                 "80% of outer casing burst": 0.8 * self.miyp_outer_psi,
                 "75% of inner tubular collapse": 0.75 * self.collapse_inner_psi}
        k = min(parts, key=parts.get)
        return parts[k], k


@dataclass
class Diagnosis:
    kind: str
    confidence: float
    scores: dict
    features: dict
    phases: dict
    fit: dict
    compliance: dict = field(default_factory=dict)

    @property
    def label(self):
        return LABELS[self.kind]

    @property
    def remediation(self):
        return REMEDIATION[self.kind]


def _hours(df):
    t = pd.to_datetime(df["timestamp"])
    return ((t - t.iloc[0]).dt.total_seconds() / 3600).to_numpy()


def detect_bleed(t_h, p, valve=None):
    """Return (start, end) indices of the bleed-down. Uses the valve log if present,
    otherwise the steepest sustained pressure drop."""
    if valve is not None and np.any(valve > 0):
        idx = np.flatnonzero(valve > 0)
        return int(idx[0]), int(idx[-1])
    ps = pd.Series(p).rolling(15, center=True, min_periods=1).median().to_numpy()
    dp = np.gradient(ps, t_h)
    i_min = int(np.argmin(dp))
    thr = 0.1 * dp[i_min]
    s = i_min
    while s > 0 and dp[s - 1] < thr:
        s -= 1
    e = i_min
    while e < len(p) - 1 and (dp[e + 1] < thr or ps[e + 1] < ps[e] - 1):
        e += 1
    # the valve may stay open after the pressure has stopped falling: the build-up
    # starts where the pressure leaves its minimum again
    floor = ps[s:e + 1].min()
    band = max(10.0, 0.03 * (ps[s] - floor))
    while e < len(p) - 1 and ps[e + 1] <= floor + band:
        e += 1
    return s, e


def _exp(t, p_inf, p0, tau):
    return p_inf - (p_inf - p0) * np.exp(-t / tau)


def _r2(y, yhat):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else 0.0


def diagnose(df: pd.DataFrame, limits: WellLimits = WellLimits()) -> Diagnosis:
    t = _hours(df)
    p = df["annulus_pressure_psi"].to_numpy(float)
    valve = df["bleed_valve_open"].to_numpy() if "bleed_valve_open" in df else None
    s, e = detect_bleed(t, p, valve)
    ps = pd.Series(p).rolling(15, center=True, min_periods=1).median().to_numpy()

    p_before = float(np.median(p[max(0, s - 60):s])) if s > 0 else float(p[0])
    p_min = float(ps[s:e + 1].min())
    bled_to_zero = p_min <= max(50.0, 0.05 * p_before)

    tb, pb = t[e:] - t[e], ps[e:]
    def at(h):
        return float(np.interp(h, tb, pb))
    rise_1h = at(1.0) - p_min
    rate_1h = rise_1h / 1.0
    rate_24h = (at(24.0) - p_min) / 24.0

    # exponential vs linear fit of the build-up
    fit = {"exp": None, "lin": None}
    try:
        popt, _ = curve_fit(_exp, tb, pb, p0=[max(pb[-1], 1.0), pb[0], 5.0],
                            bounds=([0, -100, 0.05], [5 * max(pb.max(), 100), 5000, 500]), maxfev=20000)
        fit["exp"] = {"p_inf": float(popt[0]), "p0": float(popt[1]), "tau_h": float(popt[2]),
                      "r2": _r2(pb, _exp(tb, *popt))}
    except RuntimeError:
        fit["exp"] = {"p_inf": float(pb[-1]), "p0": float(pb[0]), "tau_h": np.nan, "r2": 0.0}
    a, b = np.polyfit(tb, pb, 1)
    fit["lin"] = {"slope_psi_hr": float(a), "intercept": float(b), "r2": _r2(pb, a * tb + b)}

    # pressure-temperature coupling during the build-up: compare CHANGES (30-min steps),
    # so two curves that merely both rise over time do not look related
    corr_T = 0.0
    if "wellhead_temp_F" in df:
        T = df["wellhead_temp_F"].to_numpy(float)[e:]
        k = 30
        m = (len(T) // k) * k
        if m >= 4 * k:
            dT = np.diff(T[:m].reshape(-1, k).mean(1))
            dP = np.diff(pb[:m].reshape(-1, k).mean(1))
            if np.std(dT) > 0.05 and np.std(dP) > 0.5:
                corr_T = float(np.corrcoef(dT, dP)[0, 1])
        # how well does temperature alone explain the build-up?  P = a + K T
        if np.std(T) > 0.5:
            K, a0 = np.polyfit(T, pb, 1)
            r2_T = max(_r2(pb, a0 + K * T), 0.0)
        else:
            K, r2_T = 0.0, 0.0
    else:
        K, r2_T = 0.0, 0.0
    tub_ratio = np.nan
    if "tubing_pressure_psi" in df:
        tub_ratio = float(np.median(pb[-120:]) / max(np.median(df["tubing_pressure_psi"].to_numpy(float)[e:]), 1))

    tau = fit["exp"]["tau_h"]
    rebuild = float(np.median(pb[-120:]))
    c = lambda x: float(np.clip(x, 0, 1))
    # 1 h recharge fraction relative to the final build-up
    frac_1h = c(rise_1h / max(rebuild - p_min, 1.0))
    # thermal if temperature explains the build-up at least as well as an exponential in time
    thermal_ev = c((r2_T - 0.8) / 0.15) * c((r2_T - fit["exp"]["r2"] + 0.03) / 0.06) * (1.0 if K > 0 else 0.0)
    scores = {
        "tubing_leak": (0.2 * (0.0 if bled_to_zero else 1.0) + 0.5 * frac_1h
                        + 0.3 * (c((tub_ratio - 0.5) / 0.4) if np.isfinite(tub_ratio) else 0.5)),
        "thermal": 0.7 * thermal_ev + 0.3 * (1 - frac_1h),
        "gas_migration": c((tau - 1.5) / 4.0) * (0.5 * c((fit["exp"]["r2"] - 0.8) / 0.18) + 0.5 * (1 - thermal_ev)),
    }
    best = max(scores, key=scores.get)
    tot = sum(scores.values())
    conf = scores[best] / tot if tot > 0 else 0.0
    kind = best if scores[best] >= 0.45 else "inconclusive"

    features = {"pressure_before_bleed_psi": p_before, "min_during_bleed_psi": p_min,
                "bled_to_zero": bool(bled_to_zero), "bleed_duration_h": float(t[e] - t[s]),
                "rebuild_rate_first_hour_psi_hr": rate_1h, "rebuild_rate_24h_psi_hr": rate_24h,
                "recharge_fraction_first_hour": frac_1h, "final_pressure_psi": rebuild,
                "pressure_temperature_change_correlation": corr_T,
                "temperature_fit_r2": r2_T, "psi_per_degF": float(K), "plateau_over_tubing": tub_ratio,
                "max_pressure_psi": float(ps.max())}
    d = Diagnosis(kind, conf, scores, features, {"bleed_start_h": float(t[s]), "bleed_end_h": float(t[e])}, fit)
    d.compliance = compliance(d, limits)
    return d


def compliance(d: Diagnosis, lim: WellLimits) -> dict:
    """API RP 90 MAWOP check and the 20%-of-burst / 24 h bleed-down screening rule
    (as used by the US regulator, BSEE, for self-approval of SCP)."""
    mawop, governs = lim.mawop()
    pmax = d.features["max_pressure_psi"]
    over_mawop = pmax > mawop
    over_20 = pmax > 0.2 * lim.miyp_psi
    no_bleed = not d.features["bled_to_zero"] or d.features["bleed_duration_h"] > 24
    if over_mawop:
        status = "CRITICAL"
        msg = f"Annulus pressure {pmax:.0f} psi exceeds MAWOP {mawop:.0f} psi ({governs})."
    elif over_20 or no_bleed:
        status = "WARNING"
        why = []
        if over_20:
            why.append(f"pressure above 20% of casing burst ({0.2 * lim.miyp_psi:.0f} psi)")
        if no_bleed:
            why.append("did not bleed to zero within 24 h")
        msg = "Below MAWOP, but " + " and ".join(why) + ": needs a diagnostic review / departure request."
    elif d.kind in ("tubing_leak", "gas_migration"):
        status = "WARNING"
        msg = (f"Within limits (MAWOP {mawop:.0f} psi, 20% of burst {0.2 * lim.miyp_psi:.0f} psi), but the "
               f"diagnosis points to a failed barrier ({LABELS[d.kind].lower()}): monitor and plan remediation.")
    else:
        status = "ACCEPTABLE"
        msg = f"Below MAWOP ({mawop:.0f} psi) and 20% of burst, bled to zero: monitor routinely."
    return {"status": status, "message": msg, "mawop_psi": mawop, "mawop_governed_by": governs,
            "twenty_pct_burst_psi": 0.2 * lim.miyp_psi, "max_pressure_psi": pmax}
