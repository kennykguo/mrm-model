# Values used by the named scenarios. Each group gives its units and the measurement or assumption behind it.

# layout site names of kind aggressor (lightmatter_2026_eight_ring_transmitter `layout.sites`).
# AGGRESSOR_SITE is the default site of nearby heater cycle, periodic heater ramp and aggressor_direct - lightmatter_2026_eight_ring_transmitter puts it at (0, -30) um, 55 um from ring 0's monitor PD.
# AGGRESSOR_PD_ADJACENT_SITE is the former lightmatter_2026_eight_ring_transmitter default (0, 30) um, 5 um from that PD - a STRESS site for the *_pd_adjacent scenarios only.
AGGRESSOR_SITE = "aggressor"
AGGRESSOR_PD_ADJACENT_SITE = "aggressor_pd_adjacent"

_DAY_S = 86400.0          # 24 h in s (exact)

# nearby heater cycle - the slide-10 on-die aggressor (LM26-S)
# LM26-S slide 10, "On Chip Thermal Aggressor".
# read off, then fitted (derived) as T(t) = HEATER_CYCLE_PEAK_C - HEATER_CYCLE_SWING_K |sin(pi t / HEATER_CYCLE_PERIOD_S)|, 0.34 degC rms (Lightmatter notes, verification log item 5).
# CAL-13a checks this trajectory.
# the raw peaks are 130.5 ms apart.
HEATER_CYCLE_PEAK_C = 113.6        # peak temperature, degC
HEATER_CYCLE_SWING_K = 88.5       # swing below the peak, K
HEATER_CYCLE_PERIOD_S = 0.1307      # period of the fit, s
HEATER_CYCLE_BASE_C = 25.0        # base temperature, degC - the printed lower end of the LIGHTMATTER_2026 aggressor runs ("between 25 degC and >105 degC", LM26-P section 3.2). the fit minimum is 25.1 degC (derived). Assumed to be the base.
# periodic heater ramp - the paper's 808 degC/s run (LM26-P section 3.2, Fig. 3(b))
HEATER_RAMP_RATE_K_PER_S = 808.0   # ramp rate, K/s, printed - "a temperature ramp rate of 808 degC/s within the MRM"
HEATER_RAMP_LOW_C = 25.0         # lower temperature, degC, printed - "ramped up and down between 25oC and >105oC"
HEATER_RAMP_HIGH_C = 105.0       # upper temperature, degC, printed (">105" - caption "105 degC")
HEATER_RAMP_PERIOD_S = 0.100       # period, s, printed - "with a period of 100ms"
# soak (LM26-S slide 10 left - Lightmatter notes 2.5)
# Lightmatter notes, "Two envelopes are one experiment" (verified) - the 30 h soak is one experiment.
SOAK_T_LOW_C = 33.0       # trough temperature, degC, read-off (troughs ~33 degC - the labels say 25 or 35)
SOAK_T_HIGH_C = 108.0     # peak temperature, degC, read-off (peaks ~107.5-108 degC - the labels say 105)
SOAK_CYCLE_S = 20.3 * 60  # cycle period, s, read-off - ~20.3 min
SOAK_N_CYCLES = 90        # number of cycles, read-off - ~90 (+-3) - 90 x 20.3 min = 30.45 h (verification log item 24)
# XPU power events (textbook REF.xpuPowerStepCPerS [MRVL] - thermal notes)
# Secondary source - a SemiAnalysis report of Marvell ECTC 2026, via the textbook (thermal notes, disturbance table, row "XPU power-state change at the PIC").
XPU_RATE_K_PER_S_RANGE = (10.0, 120.0)  # range of the peak temperature rate at the PIC, K/s, printed
XPU_T_PEAK_RATE_S = 0.030               # time to the peak rate, s - printed "within ~30 ms" (same source)
# laser drift (Guide VLSP limits after burn-in)
# YOLE via the textbook REF, not re-checked in the Lightmatter notes.
# CAL-12c and CAL-12d check the 24 h limits.
LASER_DRIFT_NM_PER_24H = 0.02           # wavelength drift limit, nm per 24 h, printed
LASER_POWER_DRIFT_PCT_PER_24H = 2.5     # power drift limit, % per 24 h, printed
# laser-sweep emulation (SIB Fig. 1 - Lightmatter notes section 2.5)
SWEEP_RATE_NM_PER_S = 50.0              # sweep rate, nm/s, printed
SWEEP_SPAN_NM = 4.0                     # sweep span, nm, printed
SWEEP_PERIOD_S = 0.44                   # period, s, read-off (trapezoid of the TX/RX heater traces) - ramps 0.08 s
# connector re-mates (textbook Ch17 connector remate / Ch18 A9)
REMATE_N = 10                           # number of insertions, printed (LM26-S via textbook Ch17 connector remate)
REMATE_MEAN_DB = 0.43                   # mean facet coupling loss per insertion, dB, literature ([ECTC] via Ch18)
REMATE_MEAN_PLUS_3SIGMA_DB = 1.48       # mean + 3 sigma of that loss per facet, dB, literature ([ECTC] via Ch18)
# data path
SUN_STEP_S = 0.200                      # time between ones-density changes, s, printed (Sun et al. VLSI 2015 Fig. 5)
SQUELCH_OMA_DBM = -15.0                 # squelch limit, dBm OMA, printed normative - modulation <= -15 dBm OMA with the average power kept (OCI via OCP)
# operating ranges
JUNCTION_RANGE_C = (0.0, 105.0)         # closed-loop junction range, degC, printed (LM26-S slide 9 - HC slide 16)
BIAS_RANGE_V = (1.0, 3.75)              # LIGHTMATTER_2026 bias axis, V, printed (LM26-S slide 9)
