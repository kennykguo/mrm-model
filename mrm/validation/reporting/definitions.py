# Files, target groups and plot labels used by the model evidence report.
from __future__ import annotations

import re

from mrm.validation import targets_io

# files
SCHEMA = "mrm.validation.report/1"                  # the ``schema`` of report_data.json
REPO = targets_io.REPO_DIR
DOC_PATH = targets_io.DOC_VALIDATION                # the reader guide also owns the frozen target hashes
DATA_ROOT = REPO / "runs" / "model-validation-results"            # writable results for this checkout
ARCHIVED_REPORTS = REPO / "archive" / "validation"  # original caches for the October studies
PRESETS_DIR = REPO / "mrm" / "params" / "presets"
COMPARE_FILE = REPO / "experiments" / "study-compare-locks.yaml"    # the section-5 compare experiment
# computed (cached) parts of the report data
PARTS = ("predictions", "identifiability", "sensitivity", "ranking")
LIGHTMATTER_2025_DEFAULT = "lightmatter_2025_single_ring_test_device"                    # LIGHTMATTER_2025 bench of lightmatter_2026_eight_ring_transmitter, and of a preset without a LIGHTMATTER_2025 companion
# JSON report stamp - commit, date, dirty, lightmatter_2025_preset and preset. io_read_stamp reads it back.
STAMP_RE = re.compile(r"<!-- report-stamp (\{.*?\}) -->")

# protocol sources whose changes make a cached part stale.
# The shared run inputs and measurement implementations are added when recording the calculation.
CODE_DEPS: dict[str, tuple[str, ...]] = {
    "predictions": ("mrm/validation/replicas.py", "mrm/validation/targets_io.py", "mrm/validation/report.py"),
    "identifiability": ("mrm/validation/replicas.py", "mrm/validation/targets_io.py", "mrm/validation/report.py"),
    "sensitivity": ("mrm/validation/sensitivity.py", "mrm/validation/report.py"),
    "ranking": ("experiments/study-compare-locks.yaml", "mrm/validation/reporting/ranking.py"),
}

# report contents
# scenario calibration replicas - exclude these from the plant-parameter Jacobian.
SCENARIO_REPLICAS = ("laser_line_statistics", "aggressor_trajectory")

# candidate parameters - (config path, calibration ids the parameter may explain).
# each leaf's ``range`` supplies its prior. See docs/research/07_DESIGN_CRITIQUE.md, 'Calibration targets'.
CAL_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("ring.optics.q_loaded", "CAL-1"),
    ("ring.optics.loss_budget.alpha_other_abs_db_per_cm", "CAL-2 (coupling branch)"),
    ("ring.optics.kappa_d_over_kappa", "CAL-2 (coupling branch)"),
    ("ring.optics.dln_alpha_dt_heater_per_k", "CAL-2 (ER mechanism)"),
    ("ring.heater.p_fsr_mw", "CAL-3a"),
    ("ring.heater.r_cold_ohm", "CAL-3b"),
    ("ring.heater.tcr_per_k", "CAL-4 (droop)"),
    ("ring.thermal.heater_self_ratio", "CAL-4 (droop)"),
    ("ring.junction.fill_fraction", "CAL-5"),
    ("ring.junction.eff_at_0v_pm_per_v", "CAL-5"),
    ("ring.optics.resonance_offset_nm", "CAL-7"),
    ("ring.monitor.gain_scale", "CAL-8"),
    ("optical_path.chip_input_loss_db", "CAL-8, CAL-14 (power at the ring)"),
    ("ring.heater.full_scale_v", "CAL-9 (DAC LSB under the voltage law)"),
    ("ring.junction.series_resistance_ohm", "CAL-10"),
    ("ring.junction.capacitance_at_0v_ff", "CAL-10"),
    ("driver.swing_pp_v", "CAL-14"),
    ("ring.monitor.responsivity_a_per_w", "CAL-11, CAL-8"),
)

# sensitivity metrics - (world_summary key, unit, transform applied before computing Sobol indices).
SENS_METRICS: tuple[tuple[str, str, str | None], ...] = (
    ("oma_penalty_db_worst", "dB", None),
    ("excursion_count", "", "log10(1+x)"),
    ("excursion_max_s", "s", None),
    ("wrong_line_rings", "rings", None),
    ("unlocked_rings", "rings", None),
    ("mean_reloma_db", "dB", None),
)
SENS_CONTROLLER = "pi_lock_c"           # the controller that runs in every section-4 world
SENS_TOP = 8                            # entries selected by the largest normalized tornado swing across metrics

# fixed caveats for target-table flags. Preserve these report strings.
# see archive/docs/handoff/replicas.md, 'Findings the predictions reveal' and 'Decisions and deviations'.
# the target split also requires caveats about shared evidence - docs/how-to/TRACE-A-NUMBER.md.
TARGET_FLAGS: dict[str, str] = {
    "CAL-3a": "R2 anchors P_FSR: close to the target by construction (replicas 4.6)",
    "CAL-3b": "R2 anchors V_FSR: close to the target by construction",
    "CAL-7": "R3 sets the cold offset: close to the target by construction",
    "CAL-13a": "scenario calibration residual (small by construction), not a prediction",
    "CAL-13b": "scenario calibration residual (small by construction), not a prediction",
    "CAL-14": "relOMA = one MRM's through port over the power into it; mrm.control.models reports OMA at "
              "the bus output: 0.35 dB lower (replicas 4.7)",
    "VAL-3b": "replica method changed after the comparison was visible (replicas handoff 5): treat a pass as weak",
    "VAL-4c": "not independent of VAL-4a/b (the map maximum is the CAL-14 level): not counted as a third "
              "independent pass; shares its printed spread with BND-4",
    "BND-4": "shares the printed '< 1 dB' spread with VAL-4c",
    "VAL-7a": "unverified: n_g 2.73 not re-read from de Cea 2019 (reported, not scored)",
    "VAL-7b": "definition conflict: energy fraction (primary) vs Robinson dn_eff/dn_Si (variant) (replicas 5)",
    "VAL-6": "deferred until the DAC law and full scale are known; its data are CAL-9",
    "VAL-8e": "cross-check (solver against imec's FE fit), never counted as validation",
    "VAL-8a": "a match of the interim thermal model with VAL-8 would be tautological; the replica reads the FEM "
              "extraction artefact",
    "BND-1": "a soft_fail (1 to 2 FWHM) is marginal, not a pass",
}

# closure rows - (anchor slug, quantity, conflicting published evidence). Preserve this transcribed evidence.
# see docs/research/07_DESIGN_CRITIQUE.md, 'Closure and conflict table', and the thermal physics review.
# _helper_closure_model_column computes the model column for each preset.
CLOSURE_ROWS: tuple[tuple[str, str, str], ...] = (
    ("dlambda-dt", "dlambda/dT", "86 pm/K (printed aside) . 62.5 (Lightmatter bench, inferred) . 62.54 (imec, "
     "measured, O-band) . 66 to 69 at 25 degC and 74 to 77 at 105 degC (FEM plus expansion) . materials ceiling "
     "71 to 80 . 50 (textbook, refuted)"),
    ("fsr", "FSR", "10.3 nm (1.8 THz design) . < 11.44 nm (patent) . 8.7 to 8.8 nm (15 um diameter, wafer maps) . "
     "9.0 to 9.3 nm (R = 7.5 um at the 160 nm film's n_g) . 11.2 nm (P_FSR x 0.44) . >= 14.1 nm (unsupported "
     "read-off)"),
    ("thickness", "Waveguide thickness", "200 nm (SMTAI render) . 160 nm (45SPCLO photonics layer)"),
    ("q", "Q", "3500 (talk) . 3900 to 4200 (linewidth read-off)"),
    ("heater-efficiency", "Heater efficiency", "0.44 nm/mW (printed) . 0.405 (median at 10.3 nm) . 0.348 (swept "
     "device at 1.195 V)"),
    ("rth", "R_th", "4.7 K/mW under H86 . about 6.1 K/mW under H_solver . 2.9 to 11.4 K/mW across heater families"),
    ("reloma-level", "relOMA level", "-2.1 to -3.0 dB printed . -5.9 to -8.1 dB for a LIGHTMATTER_2025-like drive . requires "
     "170 to 230 pm at Q 3500"),
    ("reloma-curvature", "relOMA curvature", "k about 0.67 dB/degC^2 implies FWHM/(dlambda/dT) about 6 to 8 K only, "
     "in tension with Q 3500 and every dlambda/dT hypothesis unless the swing or Q differ (k is a secant, EXC-4)"),
    ("aggressor-rate", "Aggressor rate", "808 degC/s x 100 ms = 80.8 K (a mean rate) . slide-10 peak about 2200 "
     "degC/s (rectified sine: 2127) . a symmetric triangle would need 1600 degC/s"),
    ("lightmatter_2025-topology", "LIGHTMATTER_2025 TX topology", "all-pass in the paper schematic . input/thru/drop micrograph on later "
     "slides"),
    ("eo-bandwidth", "EO bandwidth", "35.4 against 34.1 GHz at -2 V . 66.8 GHz (peaked, single device, generation "
     "unclear)"),
    ("rom-dc-scale", "rom_dc_scale", "reported per dlambda/dT hypothesis"),
    ("crosstalk-dynamics", "Ring-to-ring crosstalk and far floor",
     "imec, natural convection and an EIC on top (04 X1, X2): 3 % nearest, 1.3-2.6 % floor, first-order 4.1-9.0 ms "
     "poles at a 100 um pitch . in-ring FEM ROM, TEC-held package (R_pkg 2 K/W): 1.0 % at 50 um with t63 0.12 ms "
     "(0.36 ms at 100 um; not first order, 90 % at 2.7 ms), 0.17-0.34 % at 150-350 um, 0.09 % at 1 mm . the LIGHTMATTER_2026 "
     "package is unpublished (physics_thermal review 2026-10-16)"),
)


# presets that accept fit records with no ``preset`` field, including mrm/calibration/latest_fit.json.
# the fit starts from lightmatter_2026_eight_ring_transmitter and writes lightmatter_2026_eight_ring_transmitter_calibrated. Other presets require a record that names them.
FIT_RECORD_PRESETS = ("lightmatter_2026_eight_ring_transmitter", "lightmatter_2026_eight_ring_transmitter_calibrated")

# calibrated-preset flags - preserve the report text about protocol differences and unmet targets.
# see archive/docs/handoff/calibration.md, 'Results' and 'Deviations (please review)'.
CALIBRATED_FLAGS: dict[str, str] = {
    "CAL-2": "the fit adds an instrument notch-floor nuisance that the replica protocol does not model (calibration "
             "handoff 4.2): fails here, passes with the fitted floor; the fitted nominal world passes critical "
             "coupling during the heater sweep (over-coupled at the operating line)",
    "CAL-4": "fitted on the swept device (its own P_FSR, calibration handoff 4.1); the replica runs the median device",
    "CAL-9a": "not reached by any hypothesis; nothing written (calibration handoff 4.6)",
    "CAL-9b": "not reached by any hypothesis; nothing written (calibration handoff 4.6)",
    "CAL-9c": "not reached by any hypothesis; nothing written (calibration handoff 4.6)",
    "CAL-14": "not reached inside the swing prior; nothing written (calibration handoff 4.5)",
}

# chart colours - blue for below nominal, pass, identified, S1 and profile curves.
# orange marks above nominal, failed identification and ST. Grey marks references and missing nominal values.
# ink marks text, nominal values, thresholds and error bars.
C_BLUE, C_ORANGE, C_GREY, C_INK = "#2a78d6", "#eb6834", "#a8a7a0", "#0b0b0b"
