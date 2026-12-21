import numpy as np
import pytest

from src.data_generator import KINDS, PRESETS, Scenario, generate, random_scenario
from src.diagnostics import WellLimits, diagnose, detect_bleed, _hours
from src.report_builder import build_pdf


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_classified_correctly(name):
    sc = PRESETS[name]
    assert diagnose(generate(sc)).kind == sc.kind


@pytest.mark.parametrize("kind", KINDS)
def test_random_wells_classified(kind):
    ok = sum(diagnose(generate(random_scenario(kind, s))).kind == kind for s in range(2000, 2010))
    assert ok >= 9


def test_bleed_detected_without_valve_log():
    df = generate(Scenario("gas_migration", seed=5, bleed_at_h=14.0))
    s, e = detect_bleed(_hours(df), df.annulus_pressure_psi.to_numpy(float))
    assert abs(_hours(df)[s] - 14.0) < 0.5


def test_classification_works_without_valve_log():
    df = generate(PRESETS["A-annulus: tubing / packer leak"]).drop(columns="bleed_valve_open")
    assert diagnose(df).kind == "tubing_leak"


def test_leak_does_not_bleed_to_zero_with_small_valve():
    d = diagnose(generate(Scenario("tubing_leak", seed=1, valve_coef=2.0)))
    assert not d.features["bled_to_zero"]


def test_gas_migration_time_constant_recovered():
    d = diagnose(generate(Scenario("gas_migration", seed=4, tau_h=20.0, noise_psi=2.0)))
    assert d.fit["exp"]["tau_h"] == pytest.approx(20.0, rel=0.25)


def test_mawop_rules():
    a = WellLimits("A", miyp_psi=7240, miyp_outer_psi=5750, collapse_inner_psi=7020)
    assert a.mawop()[0] == pytest.approx(min(0.5 * 7240, 0.8 * 5750, 0.75 * 7020))
    b = WellLimits("B", miyp_psi=5750, miyp_outer_psi=3520, collapse_inner_psi=6350)
    assert b.mawop() == (pytest.approx(0.3 * 5750), "30% of casing burst")


def test_critical_when_above_mawop():
    lim = WellLimits("A", miyp_psi=3000, miyp_outer_psi=3000, collapse_inner_psi=3000)   # MAWOP 1500 psi
    assert diagnose(generate(PRESETS["A-annulus: tubing / packer leak"]), lim).compliance["status"] == "CRITICAL"


def test_thermal_within_limits_is_acceptable():
    d = diagnose(generate(Scenario("thermal", seed=1, k_thermal=10)), WellLimits("B", 9000, 9000, 9000))
    assert d.compliance["status"] == "ACCEPTABLE"


def test_pdf_report_builds():
    df = generate(PRESETS["B-annulus: gas migration through cement"])
    pdf = build_pdf(df, diagnose(df), WellLimits())
    assert pdf[:4] == b"%PDF" and len(pdf) > 20_000
