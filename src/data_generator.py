"""
Synthetic 1-minute wellhead data for three sources of sustained casing pressure (SCP).

Each record runs 72 h: 12 h of normal operation, a bleed-down through a 1/2-inch
needle valve, then a 59 h build-up with the valve closed (the API RP 90
bleed-down / build-up diagnostic test).

Physics of each scenario (annulus pressure P, psi):
* thermal     : trapped liquid expands with temperature, dP = K_T dT with
                K_T = alpha / (c_fluid + c_annulus) (psi/degF). Bleeds to zero
                with a tiny volume and only rises again if the well heats up.
* tubing_leak : a tubing or packer leak connects the A-annulus to the tubing,
                dP/dt = (L (P_tub - P) - Q_valve) / C. The valve cannot out-run the
                leak, so it never bleeds to zero, and it recharges to near tubing
                pressure within hours.
* gas_migration: gas flows from a pressured zone through channels in the cement,
                dP/dt = (P_f - P) / tau (Darcy flow into a compressible annulus,
                Xu & Wojtanowicz 2001). Bleeds to zero but rebuilds slowly and
                exponentially toward the formation pressure over days.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KINDS = ("thermal", "tubing_leak", "gas_migration")


@dataclass
class Scenario:
    kind: str
    hours: float = 72.0
    bleed_at_h: float = 12.0
    bleed_h: float = 1.5
    p_tubing: float = 1800.0       # psi
    p_formation: float = 1200.0    # psi, gas-migration source
    tau_h: float = 20.0            # gas-migration build-up time constant
    leak_tau_h: float = 0.6        # tubing-leak recharge time constant
    k_thermal: float = 25.0        # psi/degF
    t_swing_f: float = 25.0        # wellhead temperature change after restart
    valve_coef: float = 6.0        # needle-valve bleed coefficient, psi/min per sqrt(psi)
    noise_psi: float = 4.0
    seed: int = 0
    meta: dict = field(default_factory=dict)


def _temperatures(t_h, sc, rng):
    ambient = 82 + 6 * np.sin(2 * np.pi * (t_h - 9) / 24) + rng.normal(0, 0.4, len(t_h))
    wellhead = 140 + 0.3 * (ambient - 82)
    restart = sc.bleed_at_h + sc.bleed_h + rng.uniform(4, 10)      # well brought back to full rate
    wellhead = wellhead + sc.t_swing_f * (1 - np.exp(-np.clip(t_h - restart, 0, None) / 3.0))
    wellhead = wellhead - 0.6 * sc.t_swing_f * ((t_h > sc.bleed_at_h - 6) & (t_h < restart))  # reduced rate
    return ambient, wellhead + rng.normal(0, 0.3, len(t_h))


def generate(sc: Scenario) -> pd.DataFrame:
    rng = np.random.default_rng(sc.seed)
    dt_min = 1.0
    n = int(sc.hours * 60) + 1
    t_h = np.arange(n) * dt_min / 60
    ambient, wellhead = _temperatures(t_h, sc, rng)
    p_tub = sc.p_tubing + 15 * np.sin(2 * np.pi * t_h / 24) + rng.normal(0, 3, n)
    valve = (t_h >= sc.bleed_at_h) & (t_h < sc.bleed_at_h + sc.bleed_h)
    P = np.zeros(n)

    if sc.kind == "thermal":
        P[0] = 450.0
        for i in range(1, n):
            dT = wellhead[i] - wellhead[i - 1]
            p = P[i - 1] + sc.k_thermal * dT
            if valve[i]:
                p -= sc.valve_coef * np.sqrt(max(p, 0)) * dt_min * 3      # liquid bleeds off fast
            P[i] = max(p, 0.0)
    elif sc.kind == "tubing_leak":
        L = 1 / (sc.leak_tau_h * 60)
        P[0] = 0.96 * sc.p_tubing
        for i in range(1, n):
            p = P[i - 1]
            dp = L * (p_tub[i] - p) * dt_min
            if valve[i]:
                dp -= sc.valve_coef * np.sqrt(max(p, 0)) * dt_min
            P[i] = max(p + dp, 0.0)
    elif sc.kind == "gas_migration":
        k = 1 / (sc.tau_h * 60)
        P[0] = sc.p_formation * 0.85
        for i in range(1, n):
            p = P[i - 1]
            dp = k * (sc.p_formation - p) * dt_min + 0.15 * sc.k_thermal * (wellhead[i] - wellhead[i - 1])
            if valve[i]:
                dp -= sc.valve_coef * 1.5 * np.sqrt(max(p, 0)) * dt_min   # gas bleeds off readily
            P[i] = max(p + dp, 0.0)
    else:
        raise ValueError(sc.kind)

    meas = np.round(P + rng.normal(0, sc.noise_psi, n))                    # gauge noise, 1 psi resolution
    meas = np.clip(meas, 0, None)
    start = pd.Timestamp("2026-03-01 00:00")
    return pd.DataFrame({
        "timestamp": start + pd.to_timedelta(t_h, unit="h"),
        "annulus_pressure_psi": meas,
        "tubing_pressure_psi": np.round(p_tub),
        "wellhead_temp_F": np.round(wellhead, 1),
        "ambient_temp_F": np.round(ambient, 1),
        "bleed_valve_open": valve.astype(int),
    })


PRESETS = {
    "B-annulus: thermal expansion": Scenario("thermal", seed=1),
    "A-annulus: tubing / packer leak": Scenario("tubing_leak", seed=2),
    "B-annulus: gas migration through cement": Scenario("gas_migration", seed=3),
}


def random_scenario(kind, seed):
    """Randomised scenario for the Monte Carlo accuracy test."""
    r = np.random.default_rng(10_000 + seed)
    return Scenario(kind, seed=seed, bleed_at_h=r.uniform(8, 16), bleed_h=r.uniform(1.0, 2.5),
                    p_tubing=r.uniform(1000, 3000), p_formation=r.uniform(500, 2000), tau_h=r.uniform(6, 48),
                    leak_tau_h=r.uniform(0.2, 2.5), k_thermal=r.uniform(10, 40), t_swing_f=r.uniform(8, 40),
                    valve_coef=r.uniform(3, 10), noise_psi=r.uniform(2, 10))


if __name__ == "__main__":
    import os
    os.makedirs("sample_data", exist_ok=True)
    for name, sc in PRESETS.items():
        generate(sc).to_csv(f"sample_data/{sc.kind}.csv", index=False)
    print("written sample_data/*.csv")
