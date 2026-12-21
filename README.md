# SCP Well Integrity Analyzer

Diagnoses **sustained casing pressure (SCP)** in oil and gas wells from a standard bleed-down / build-up test, then checks it against **API RP 90** limits and writes a **PDF well integrity report**. It answers the question every mature-field integrity engineer faces: *is this annulus pressure harmless thermal expansion, or a failed barrier?*

![Overview](figures/scp_overview.png)

## The problem

Every well has several annuli: A (tubing to production casing), then B, C and so on outwards. Pressure trapped in them is one of the most common well integrity issues in mature offshore fields such as the Malay Basin, Sabah and the North Sea. It comes from three very different causes:

| Source | What's happening | Risk | Signature in the test |
|---|---|---|---|
| **Thermal expansion** | trapped fluid expands when the well heats up | low, no barrier failure | bleeds to zero; any rebuild **follows the wellhead temperature** |
| **Tubing / packer leak** | the A-annulus is connected to the tubing | high, primary barrier failed | **won't bleed to zero**; rebuilds to **near tubing pressure within hours** |
| **Gas migration through cement** | gas channels up through poor cement into the annulus | high, cement barrier failed | bleeds to zero; **slow exponential rebuild** over days, independent of temperature |

## How it works

1. **Find the bleed-down:** from the valve log if one exists. Otherwise it's taken from the pressure alone: the steepest sustained drop, extended until the pressure starts rising again.
2. **Characterise the build-up:**
   - Fit an exponential, P(t) = P∞ − (P∞ − P₀)·e^(−t/τ), and a straight line with `scipy.optimize.curve_fit`.
   - Measure how much rebuilds in the first hour.
   - Compare the plateau with tubing pressure.
   - Test whether temperature alone explains the rise, P = a + K·T. Thermal SCP gives a high R² and a physical K in psi/°F.
3. **Classify:** each source gets an evidence score from 0 to 1, built from the signatures in the table above. The highest score wins, and the confidence is that score's share of the total.
4. **Check API RP 90 limits:**
   - **MAWOP** is the lowest of three values: 50% (A-annulus) or 30% (outer annuli) of the casing's burst rating; 80% of the next outer casing's burst; and 75% of the inner tubular's collapse rating.
   - **Screening rule:** pressure must stay under 20% of burst and bleed to zero within 24 h.
   - **Status:** CRITICAL above MAWOP. WARNING if it fails the screening rule **or** a barrier failure is diagnosed. Otherwise ACCEPTABLE.
5. **Report:** a PDF with well metadata, the status, diagnosis and remediation, the test features, the diagnostic plot and the limit check.

The synthetic data generator models each source physically:
- **Thermal:** ΔP = K·ΔT.
- **Tubing / packer leak:** leak inflow L·(P_tubing − P) against needle-valve outflow ∝ √P.
- **Gas migration:** dP/dt = (P_f − P)/τ, Darcy flow into a compressible annulus (Xu & Wojtanowicz 2001).

Each scenario is 72 h of 1-minute data with gauge noise, daily temperature cycles and a production shut-in and restart.

## Results

**Accuracy test:** 300 randomised wells, 100 per source. Pressures, time constants, thermal coefficient, temperature swing, valve size, bleed timing and gauge noise were all varied. None of these wells were used while setting the classification rules.

| | Correct |
|---|---|
| With the bleed-valve log | **299 / 300 (99.7%)** |
| From pressure alone (no valve log) | **299 / 300 (99.7%)** |

The one miss is a gas-migration well called thermal. Its fast build-up (τ ≈ 12 h) coincided with the well heating up after a restart, which is the hardest case to separate.

**Caveat:** the test data come from the same physical models the classifier was designed around, so **99.7% is an upper bound**. Real wells mix sources (for example, thermal *plus* a slow cement leak), and gauges drift. The next step is validation on field bleed-down records.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -v              # 14 tests
streamlit run app.py             # dashboard: demo wells or upload your own CSV
python -m src.evaluate           # Monte Carlo accuracy test (about 1 min)
python -m src.data_generator     # regenerate sample_data/*.csv
python make_figures.py
```

**CSV format:** `timestamp, annulus_pressure_psi` are required. `tubing_pressure_psi, wellhead_temp_F, bleed_valve_open` are optional and improve the diagnosis. The sample files are in `sample_data/`.

**The app:** choose a demo well or upload a CSV, enter the casing ratings, and you get:
- the API RP 90 status banner,
- the diagnosis with its confidence,
- an interactive chart with the bleed-down and build-up phases, the exponential fit, MAWOP and the 20% line,
- the evidence scores and test features, and
- a **Download PDF integrity report** button.

## Tests

| Test | Check |
|---|---|
| Presets | all three demo wells classified correctly |
| Random wells | ≥ 9/10 correct per source on extra unseen wells |
| No valve log | bleed-down found from pressure within 0.5 h; leak still identified |
| Leak physics | with a small valve, a leaking annulus cannot bleed to zero |
| Curve fit | the gas-migration time constant is recovered within 25% |
| MAWOP | API RP 90 rule for A and outer annuli |
| Status | above MAWOP → CRITICAL; a thermal well within limits → ACCEPTABLE |
| Report | a valid PDF is generated |

## Project structure

```
├── app.py                   Streamlit dashboard
├── make_figures.py
├── src/
│   ├── data_generator.py    physics-based synthetic wells (thermal / tubing leak / gas migration)
│   ├── diagnostics.py       bleed-down detection, curve fits, classification, API RP 90 limits
│   ├── report_builder.py    ReportLab PDF integrity report
│   └── evaluate.py          Monte Carlo accuracy test
├── sample_data/             example CSVs
├── results/                 confusion matrix and predictions
└── tests/
```

## Limitations

- Synthetic data only, one dominant source per well.
- The limits are simplified from API RP 90 and the 20%-of-burst / 24 h screening rule. Check them against the current editions and your operator's well integrity management system. This is a screening and study tool, not an operational decision tool.
- Not yet modelled: fluid returns (gas versus liquid volumes bled off), multiple bleed cycles and annulus-to-annulus communication.

## Design decisions

- **Rules, not machine learning.** There is very little labelled field data, and integrity decisions must be explainable. Every diagnosis comes with the evidence behind it.
- **Temperature regression, not just correlation.** Gas build-up and well heating both rise over time, so a simple correlation confuses them. Checking whether P = a + K·T explains the build-up as well as an exponential in time separates them.
- **A barrier failure is never "acceptable".** A leak or gas migration within the pressure limits is still flagged as WARNING, because the barrier has failed even though the pressure is legal.

## References

- API RP 90, *Annular Casing Pressure Management for Offshore Wells*.
- Xu, R. & Wojtanowicz, A. K. (2001). Diagnosis of sustained casing pressure from bleed-off/buildup testing patterns. SPE 67194.

## Author

Lakshmi Khanthn, Mechanical Engineering, Universiti Teknologi PETRONAS

## License

MIT
