# Names, units, defaults and packed-array positions of the inputs a scenario can change.
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass


# an invalid signal, component definition or pending aggressor calibration.
class ScenarioError(ValueError):
    pass


# an invalid time compression or a missing convergence certificate.
# validation_compression_rates enforces the rate rule.
# validation_compression_certificate checks the certificate.
class CompressionError(ScenarioError):
    pass


# signal table (append-only ids)

LEVELS = ("die", "ring", "line", "aggressor")

# Lightmatter's resonance sensitivity in Hz/K, about 15 GHz/degC (LM26-P, section 1).
# use it to express laser-frequency rates in K/s for the compression rule. it does not set a plant parameter.
_LM_HZ_PER_K = 15.0e9


# define one signal and the limits used by the engine.
# id - fixed row index in the signal arrays.
# append new ids without changing existing ids.
# name - dotted signal name, such as `thermal.t_base_k`.
# level - die, ring, line or aggressor.
# the width per batch row is 1, N, L or A.
# unit - unit of the signal values.
# default - value used when no component sets an element.
# lo, hi - clip limits after the component sum.
# default_note records the source of the default.
# slow_eligible - allow time compression for slow external inputs, such as base temperature or laser drift.
# rate_to_k_per_s - convert the absolute signal rate to K/s for the compression rule.
# None permits only a warning.
# foh_tol - allowed error from a straight line between breaks, in signal units.
# this is a design choice.
# path, consumer, doc - display text for the disturbance path, plant reader and signal meaning.
# viewer writes path and doc into data files.
@dataclass(frozen=True)
class SignalSpec:
    id: int
    name: str
    level: str
    unit: str
    default: float
    default_note: str = ""
    lo: float = -math.inf
    hi: float = math.inf
    slow_eligible: bool = False
    rate_to_k_per_s: float | None = None
    foh_tol: float = 1e-3
    path: str = ""
    consumer: str = ""
    doc: str = ""


# signal ids select rows in sig_i64 and sig_f64.
# append new signals without changing existing ids.
SIG_T_BASE_K = 0
SIG_XPU_RISE_K = 1
SIG_AGGRESSOR_W = 2
SIG_LASER_DFREQ_HZ = 3
SIG_LASER_POWER_DELTA_DB = 4
SIG_LASER_LINE_ENABLE = 5
SIG_INPUT_LOSS_DELTA_DB = 6
SIG_ONES_DENSITY = 7
SIG_TRANSITION_DENSITY = 8
SIG_SWING_SCALE = 9
SIG_DRIVER_ENABLE = 10
SIG_BIAS_OFFSET_V = 11
SIG_BIAS_V = 12
SIG_FAULT_ADC_DROP = 13
SIG_FAULT_ADC_STUCK = 14
SIG_FAULT_ADC_SATURATE = 15
SIG_FAULT_DAC_GLITCH_CODES = 16
SIG_FAULT_CONTROLLER_RESET = 17

# path names the disturbance path, channel or fault.
# viewer copies this display text into its data files.
# keep the stored descriptions stable.
# see docs/research/07_DESIGN_CRITIQUE.md, "Disturbance paths".
SIGNALS: tuple[SignalSpec, ...] = (
    SignalSpec(SIG_T_BASE_K, "thermal.t_base_k", "die", "K", 298.15,
               default_note="assumed 25 degC (lower end of the LIGHTMATTER_2026 aggressor and soak labels, LM26-P); presets set "
                            "scenario.ambient_c",
               lo=0.0, slow_eligible=True, rate_to_k_per_s=1.0, foh_tol=1e-3,
               path="Disturbance path 1: package / TEC base temperature (s to h)",
               consumer="plant thermal: T_base of the ROM step (absolute K)",
               doc="Absolute base temperature of the die below the ROM (TEC set point, soak profile, ambient)."),
    SignalSpec(SIG_XPU_RISE_K, "thermal.xpu_rise_k", "die", "K", 0.0, default_note="no XPU event",
               rate_to_k_per_s=1.0, foh_tol=1e-3,
               path="Disturbance path 3: XPU / ASIC power events (10-120 degC/s within ~30 ms at the PIC)",
               consumer="plant thermal: added to T_base as a die-wide common-mode rise",
               doc="Temperature rise at the PIC caused by a processor power-state change (not the TEC, not the "
                   "on-die aggressor)."),
    SignalSpec(SIG_AGGRESSOR_W, "thermal.aggressor_w", "aggressor", "W", 0.0, default_note="aggressor off",
               lo=0.0, foh_tol=1e-6,
               path="Disturbance path 2: on-die aggressor heater power into the ROM aggressor column (given as power)",
               consumer="plant thermal: source power of each aggressor site (piecewise linear -> exact FOH)",
               doc="Power of each on-die aggressor heater, W, >= 0 (a heater can only heat: PAT-1 [0050])."),
    SignalSpec(SIG_LASER_DFREQ_HZ, "laser.dfreq_hz", "line", "Hz", 0.0, default_note="static line error only "
               "(laser.line_offset_ghz in the config)", slow_eligible=True, rate_to_k_per_s=1.0 / _LM_HZ_PER_K,
               foh_tol=1.0e6,
               path="Disturbance path 4: laser wavelength, optical only (sweep emulation, drift, failover)",
               consumer="plant optics: added to each line frequency (positive = higher frequency)",
               doc="Dynamic line frequency offset in Hz (positive = shorter wavelength). A heating-equivalent "
                   "sweep is positive: the line moves blue as the resonance would move red."),
    SignalSpec(SIG_LASER_POWER_DELTA_DB, "laser.power_delta_db", "line", "dB", 0.0, default_note="no change",
               slow_eligible=True, foh_tol=1e-4,
               path="Laser: power drift and failover power step (textbook A17)",
               consumer="plant optics: line power x 10**(value/10)",
               doc="Change of each line's power at the laser output, dB."),
    SignalSpec(SIG_LASER_LINE_ENABLE, "laser.line_enable", "line", "frac", 1.0, default_note="all lines on",
               lo=0.0, hi=1.0, foh_tol=1e-4,
               path="Laser: line enable laser_line_enable (T, B, L)",
               consumer="plant optics: line power factor in [0, 1] (0 = off; a ramp is a turn-on)",
               doc="Line enable as a power factor in [0, 1]."),
    SignalSpec(SIG_INPUT_LOSS_DELTA_DB, "optical.input_loss_delta_db", "die", "dB", 0.0,
               default_note="nominal optical_path.chip_input_loss_db", slow_eligible=True, foh_tol=1e-4,
               path="Scenario connector remate: fibre-loss step (connector re-mate)",
               consumer="plant optics: every line power x 10**(-value/10)",
               doc="Change of the laser-to-chip loss, dB (positive = more loss)."),
    SignalSpec(SIG_ONES_DENSITY, "data.ones_density", "ring", "frac", 0.5,
               default_note="assumed balanced (scrambled) traffic", lo=0.0, hi=1.0, foh_tol=1e-4,
               path="Data path: ones density of the transmitted data", consumer="plant datapath / optics (mark "
               "density of the two-level average)", doc="Fraction of ones in the transmitted bits."),
    SignalSpec(SIG_TRANSITION_DENSITY, "data.transition_density", "ring", "frac", 0.5,
               default_note="derived: random NRZ with ones density 0.5 has 2 p (1 - p) = 0.5 transitions per bit; "
                            "presets set datapath.transition_density", lo=0.0, hi=1.0, foh_tol=1e-4,
               path="Data-activity heat: transition_density (T, B, N)",
               consumer="plant electrical: CV^2 junction heat and driver energy per transition",
               doc="Transitions per bit."),
    SignalSpec(SIG_SWING_SCALE, "data.swing_scale", "ring", "frac", 1.0, default_note="nominal swing",
               lo=0.0, foh_tol=1e-4,
               path="Data-activity heat: swing_vpp (T, B, N) as a factor on driver.swing_vpp (squelch = 0)",
               consumer="plant electrical: junction swing = nominal swing x value",
               doc="Factor on the driver swing; 0 is squelch (modulation off, average kept)."),
    SignalSpec(SIG_DRIVER_ENABLE, "data.driver_enable", "ring", "frac", 1.0, default_note="driver on",
               lo=0.0, hi=1.0, foh_tol=1e-4, path="Data-activity heat: driver_enable (T, B, N)",
               consumer="plant electrical: driver static power and data on/off (>= 0.5 = on)",
               doc="Driver enable."),
    SignalSpec(SIG_BIAS_OFFSET_V, "tx.bias_offset_v", "ring", "V", 0.0, default_note="no offset (config "
               "scenario.bias_offset_v sets a constant)", foh_tol=1e-4,
               path="Bias channel: additive bias offset (ripple, droop), always allowed",
               consumer="plant electrical: BiasBank.physics_bias_tick(v_offset=...)", doc="Additive reverse-bias offset, V."),
    SignalSpec(SIG_BIAS_V, "tx.bias_v", "ring", "V", math.nan, default_note="NaN = not driven by the scenario "
               "(config scenario.bias_v sets it when the scenario owns tx.bias)", foh_tol=1e-4,
               path="Bias channel: absolute bias when tx.bias is bound to the scenario (scenario optical contrast map relOMA plane)",
               consumer="plant electrical: absolute reverse bias, V (only when Scenario.helper_owned_actuators has tx.bias)",
               doc="Absolute reverse bias set by the scenario."),
    SignalSpec(SIG_FAULT_ADC_DROP, "fault.adc_drop", "ring", "flag", 0.0, lo=0.0, hi=1.0,
               path="Fault mask: ADC sample dropped (adc_drop_mask)", consumer="plant sensing (>= 0.5: sample dropped, "
               "monitor_valid false)"),
    SignalSpec(SIG_FAULT_ADC_STUCK, "fault.adc_stuck", "ring", "flag", 0.0, lo=0.0, hi=1.0,
               path="Fault mask: ADC code stuck (adc_stuck)", consumer="plant sensing (>= 0.5: code frozen)"),
    SignalSpec(SIG_FAULT_ADC_SATURATE, "fault.adc_saturate", "ring", "flag", 0.0, lo=0.0, hi=1.0,
               path="Fault mask: ADC code at full scale (adc_saturate)",
               consumer="plant sensing (>= 0.5: code at full scale)"),
    SignalSpec(SIG_FAULT_DAC_GLITCH_CODES, "fault.dac_glitch_codes", "ring", "code", 0.0,
               path="Fault: heater DAC glitch (proposal: additive heater code after the DAC FIFO, per tick)",
               consumer="plant electrical (proposal; archive/docs/handoff/plant_electrical.md asked for the interface)"),
    SignalSpec(SIG_FAULT_CONTROLLER_RESET, "fault.controller_reset", "die", "flag", 0.0, lo=0.0, hi=1.0,
               path="Fault: controller reset (controller_reset_at)",
               consumer="runner (>= 0.5: reset the controller state at the next edge)"),
)
SIGNAL_BY_NAME: dict[str, SignalSpec] = {s.name: s for s in SIGNALS}
assert all(s.id == i for i, s in enumerate(SIGNALS))          # the id of each signal is its position in SIGNALS


# Translate an experiment's dotted signal name into the row used by its compiled scenario.
def helper_signal_index(
    name: str,  # name = signal (unitless) - dotted name as written in the scenario, e.g. thermal.t_base_k - type str
) -> (
    int  # return = i (index) - permanent zero-based row for this input in the packed scenario tables - type int
):
    entry = SIGNAL_BY_NAME.get(name)
    # Compiled scenarios use the same append-only row numbering as the signal register.
    if entry is not None:
        return entry.id

    near = difflib.get_close_matches(name, SIGNAL_BY_NAME, n=3)
    # A nearby spelling is usually more useful than the full list when a setup contains a typo.
    if near:
        raise ScenarioError(f"unknown scenario signal {name!r}; did you mean {near}?")
    # With no plausible match, list the registered inputs so the author can choose one.
    raise ScenarioError(f"unknown scenario signal {name!r}; known: {sorted(SIGNAL_BY_NAME)}")


# array layout constants (true constants, the kernels read them)

# generator kinds - comp_i64[c, CI_KIND].
# KINDS[k] names kind k.
K_CONST = 0
K_PWL = 1
K_TRAPEZOID = 2
K_RECT_SINE = 3
K_SINE = 4
K_SMOOTH_STEP = 5
K_RANDOM_WALK = 6
K_RANDOM_LEVELS = 7
K_SAMPLED = 8
K_WAVELENGTH_SWEEP = 9
KINDS = ("const", "pwl", "trapezoid", "rect_sine", "sine", "smooth_step", "random_walk", "random_levels", "sampled", "wavelength_sweep")

# output maps applied to the raw value - comp_i64[c, CI_MAP].
MAP_IDENTITY = 0
MAP_BERNOULLI_TD = 1         # 2 r (1 - r) - transition density of random bits with ones density r
MAPS = ("identity", "bernoulli_td")

# random_levels distributions - comp_i64[c, CI_DIST].
DIST_UNIFORM = 0             # uniform in [a, b]
DIST_NORMAL = 1              # normal, mean a, standard deviation b
DIST_CHOICE = 2              # one value of a table, each with the same probability
DISTS = ("uniform", "normal", "choice")

# Integer row of each component entry - comp_i64 has shape (C, NCI).
# C = number of entries (the compiler makes one entry per contiguous run of elements of a component), sorted by signal id.
CI_KIND = 0                  # generator kind, K_*
CI_SIGNAL = 1                # signal id, SIG_*
CI_E_LO = 2                  # first element of the signal that the component covers (inclusive)
CI_E_HI = 3                  # end element (exclusive)
CI_FLAGS = 4                 # bit set of FL_* flags
CI_MAP = 5                   # output map, MAP_*
CI_TAB_OFF = 6               # offset of the component's table in tab_f64 (column)
CI_TAB_LEN = 7               # pwl - points - sampled - samples per element - random_levels choice - number of choices
CI_SLOT = 8                  # counter-RNG slot (a 20-bit hash of the link, or of the signal, label and kind)
CI_CACHE_OFF = 9             # offset of the component's cache in the cache row (random walk - 3 floats per cached element, random levels - 2)
CI_DIST = 10                 # distribution of random_levels, DIST_*
NCI = 11                     # number of columns of comp_i64

# Float row of each component - comp_f64 has shape (Bs, C, NCF), Bs = 1 (shared by all worlds) or B (one row per world).
# every time here is in plant ticks - the compiler converted it from seconds.
CF_T0 = 0                    # window start on the component's time axis, ticks
CF_T1 = 1                    # window end, ticks (inf = the window never ends)
CF_AMP = 2                   # amplitude - factor on the raw value (units - see Component.amp)
CF_OFFSET = 3                # offset, signal units
CF_PERIOD = 4                # period, ticks (0 = not periodic)
CF_PHASE = 5                 # phase, ticks - local time x = t_axis - t0 + phase
CF_P0 = 6                    # kind-specific parameters p0 .. p4 (see Component.params)
CF_P1 = 7
CF_P2 = 8
CF_P3 = 9
CF_P4 = 10
CF_BURST_ON = 11             # on-time of the burst envelope, ticks (0 = no burst envelope)
CF_BURST_OFF = 12            # off-time of the burst envelope, ticks
CF_BURST_PHASE = 13          # phase of the burst envelope, ticks
CF_HSMOOTH = 14              # longest step on the time axis, ticks, over which a curved kind stays within its share of the signal's foh_tol of a straight line (inf for straight kinds)
NCF = 15                     # number of columns of comp_f64

# Rows of each signal - sig_i64 has shape (S, NSI) and sig_f64 has shape (S, NSF), S = len(SIGNALS).
SI_OFF = 0                   # offset of the signal's first element in the output row
SI_WIDTH = 1                 # number of elements of the signal (1, N, L or A)
SI_C0 = 2                    # index of the signal's first component in comp_i64
SI_NC = 3                    # number of components on the signal (0 - the signal keeps its default)
SI_CLIP = 4                  # 1 when the components may push the sum past a finite clip limit (next break every tick)
NSI = 5                      # number of SI_* columns of sig_i64 (S, NSI)
SF_LO = 0                    # lower clip limit, signal units
SF_HI = 1                    # upper clip limit, signal units
NSF = 2                      # number of SF_* columns of sig_f64 (S, NSF)

# Component flags - bits of comp_i64[c, CI_FLAGS].
FL_SLOW = 1                  # on the compressed time axis - t_axis = t * time_compression
FL_ABSOLUTE = 2              # sets the level - the signal default is replaced by 0 on the component's elements
FL_COMMON = 4                # random kinds - one draw shared by all elements
FL_HOLD_BEFORE = 8           # before t0, hold the value at t0 (otherwise add 0)
FL_HOLD_AFTER = 16           # at and after t1, hold the value just before t1 (otherwise add 0)
FL_PERIODIC = 32             # pwl and sampled - the table repeats
FL_LINEAR = 64               # sampled - linear between samples (otherwise zero-order hold)
FL_PER_ELEMENT = 128         # pwl and sampled - one table row per element

NO_BREAK = 2**62             # helper_last_linear_tick - no break ahead (inside the int64 tick range of mrm.core.timing)
