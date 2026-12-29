# ADC layouts, sensor conventions, noise slots, and published hardware examples.
from __future__ import annotations



# enums and flags
AFE_RC = 0                 # same codes as mrm.params.realize.MonitorParams.afe_type (0 rc, 1 integrate_dump)
AFE_INTEGRATE_DUMP = 1
AFE_TYPES = {"rc": AFE_RC, "integrate_dump": AFE_INTEGRATE_DUMP}

# fault mask bits - one int8 per (B, N) per tick, from the scenario signals fault.* (see packing_ring_fault_flags)
FAULT_ADC_DROP = 1         # the sample is lost - not delivered - monitor_valid goes False
FAULT_ADC_STUCK = 2        # the converter repeats its last good code - monitor_valid goes False if flagged
FAULT_ADC_SATURATE = 4     # the converter output is forced to full scale - adc_overrange goes True
FAULT_DAC_GLITCH = 8       # a DAC output code glitch for that tick (see physics_dac_glitch_row)

# flags carried with each sample through the latency FIFO.
# a FIFO entry is one int64 -
# entry = code | (flags << SAMPLE_FLAG_SHIFT),   code = entry & SAMPLE_CODE_MASK
SAMPLE_OVERRANGE = 1       # the conversion clipped, or the converter was forced to full scale
SAMPLE_INVALID = 2         # the sample must not be trusted - a dropped sample, or a stuck converter when stuck_flagged
SAMPLE_DROPPED = 4         # the sample was lost - no code reaches the controller
SAMPLE_FLAG_SHIFT = 40     # bit position of the flags in a FIFO entry (codes have at most 32 bits)
SAMPLE_CODE_MASK = (1 << 40) - 1   # the code bits of a FIFO entry

TEMP_SENSOR_TYPES = {"diode": 0, "rtd": 1, "thermistor": 2}

# where the monitor ADC's voltage reference sits (ring.monitor.adc_ref_site) - the temperature its tempco sees
ADC_REF_PACKAGE_BASE = 0   # thermal.t_base_k + thermal.xpu_rise_k (converter on its own die beside the PIC)
ADC_REF_MONITOR_PD = 1     # the ring's monitor_pd observer (converter next to the PD - one converter per ring)
ADC_REF_SITES = {"package_base": ADC_REF_PACKAGE_BASE, "monitor_pd": ADC_REF_MONITOR_PD}

# packed per-ring float parameters of a monitor bank, pr (B, N, NPR)
PR_RESP = 0       # responsivity, A/W
PR_BG = 1         # background (stray light) fraction of the bus power, 1
PR_IBASE = 2      # analog baseline current subtracted before the PGA, A
PR_GAIN_ERR = 3   # ADC gain error, fraction
PR_OFFSET = 4     # ADC offset, codes
PR_INL_BOW = 5    # INL bow amplitude, LSB (per device - equal for the rings of one converter)
PR_ADC_UNIT = 6   # index of the converter that serves the ring (adc_mux - n // channels_per_adc), an exact small
# integer stored as a float - it keys the DNL thresholds
NPR = 7   # number of PR_* columns of the per-ring monitor parameters pr (B, N, NPR)
# packed per-world float parameters, pw (B, NPW)
PW_GAIN_SCALE = 0  # lumped monitor-gain nuisance factor, 1
PW_DARK_I0 = 1     # dark current at T0, A
PW_DARK_T0 = 2     # reference temperature of the dark current, K
PW_DARK_EA = 3     # activation energy, J
PW_S_TIA = 4       # input-referred white current noise, one-sided A^2/Hz
PW_LSB = 5         # ADC LSB at PGA gain 1, A per code
PW_TEMPCO = 6      # ADC reference tempco, 1/K
PW_T_REF = 7       # temperature at which the ADC reference is exact, K
PW_DNL = 8         # DNL threshold spread, LSB (peak |DNL| < this value)
PW_A_TICK = 9      # rc AFE - exp(-dt/tau) (unused for integrate_dump)
PW_MU = 10         # rc AFE - 1/tau, 1/s (0 for integrate_dump)
PW_DT = 11         # plant tick, s
NPW = 12           # number of PW_* columns of the per-world monitor parameters pw (B, NPW)

# per-monitor-ring float state sf (B, N, NSF) and int state si (B, N, NSI)
_SF_ACC_I = 0         # integrate_dump - sum of i_k over the window ticks, A
_SF_ACC_VAR_SHOT = 1  # shot noise - int-dump sum of S_k/2 (A^2/Hz) - rc - decayed variance since the last sample (A^2)
_SF_ACC_VAR_TIA = 2   # TIA white noise - same as above
_SF_ACC_TICKS = 3     # integrate_dump - ticks accumulated in the window
_SF_Y_SIGNAL = 4      # rc - noiseless (deterministic) output, A
_SF_Y_SHOT = 5        # rc - shot-noise part of the output at the last sample, A
_SF_Y_TIA = 6         # rc - TIA-noise part of the output at the last sample, A
_SF_DECAY = 7         # rc - exp(-mu (t - t_last_sample)), the decay since the last sample
NSF = 8               # number of _SF_* columns of the per-ring float state sf (B, N, NSF)
_SI_PRIMED = 0        # 1 once the channel state is initialized (first tick after a reset)
_SI_LAST_CODE = 1     # last good code (what a stuck converter repeats)
NSI = 2               # number of _SI_* columns of the per-ring int state si (B, N, NSI)

# columns of one flicker pole's coefficient row, coef[j, :] (shape (J, N_FLICKER_COEF)) - see physics_update_flicker_poles
# new (x, c) = P (x, c) + L z,  P = [[P00, P01], [P10, P11]],  L lower-triangular, z two standard normals
# stationary start (x, c) = S z, S lower-triangular
_FL_P00 = 0
_FL_P01 = 1
_FL_P10 = 2
_FL_P11 = 3
_FL_L00 = 4
_FL_L10 = 5
_FL_L11 = 6
_FL_S00 = 7
_FL_S10 = 8
_FL_S11 = 9
N_FLICKER_COEF = 10   # number of _FL_* columns of one flicker pole's coefficient row

# counter-RNG slots - offsets inside one bank - a bank adds its slot_base
_SLOT_WHITE = 0
_SLOT_FLICKER = 16          # + pole index j (j < 1024)
_SLOT_FL_INIT = 2048        # + pole index j
_SLOT_INL = 0
REF_TAP_SLOT_BASE = 1 << 16  # slot offset of a reference-tap bank (design choice - < rng.SLOT_MAX)

# heater readback - the V and I codes share one int64 FIFO entry, entry = v_code | (i_code << _RB_I_SHIFT)
_RB_I_SHIFT = 32

# hardware constants (provenance stated)
PAT2_T_INT_S = 2e-6          # printed example, PAT-2 (US11409045) - T_int = 2 us = 400 x 5 ns (range 1-10 us)
PAT2_C_INT_F = 16e-12        # printed example, PAT-2 - integration capacitor 16 pF (range 10-20 pF)
PAT2_V_REF_V = 0.5           # printed, PAT-2 - Vref about 500 mV
ADC_REF_T_K_DEFAULT = 298.15  # assumed - the ADC reference is trimmed at 25 C (the LIGHTMATTER_2025 wafer maps of CAL-3, the heater P_FSR / V_FSR calibration target, are at 25 C)
_DEFAULT_DARK_EA_EV = 0.37   # inferred, docs/research/02_MATERIALS.md section 10 / mrm.materials.physics_dark_current_activation_energy()
# (range 0.35-0.38 eV)
_DEFAULT_T0_K = 298.15       # printed, GF - dark current specified at 25 C
_FLICKER_F_MIN_HZ = 1e-3     # assumed - lowest flicker pole (~17 min) - below it 1/f noise acts as a static offset
_FLICKER_PER_DECADE = 2      # design choice - 2 per decade - < 0.05 dB ripple in band, -0.27 dB a decade from an edge
# (tested)
_TEMP_GAIN_REF_K = 298.15    # assumed - a temperature sensor's gain error pivots about its 25 C trim point
_RC_NUDGE = 1e-4             # design choice - an OU corner within 1e-4 of the RC corner is moved by 1e-4 (closed forms are singular at lambda = mu - the model error is ~1e-4 of one pole's variance)
