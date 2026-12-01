# Physical channels, accumulator indices and configuration slots used by scoring.
from __future__ import annotations

# truth fields
# Per-ring Truth fields that the kernel writes every tick (mrm.plant.plant.Truth - the index is the position in this tuple).
# the unit is in the name.
TRUTH_FIELDS: tuple[str, ...] = (
    "t_ring_k",            # 0  mode-weighted ring temperature (ROM observer ring_mode_weighted), K
    "t_heater_k",          # 1  heater-resistor observer temperature, K
    "t_pd_k",              # 2  monitor PD observer temperature, K
    "p_heater_w",          # 3  heater electrical power (tick average), W
    "p_abs_w",             # 4  absorbed (heat) optical power, every line, order and direction, W
    "lam_res_m",           # 5  resonance of the order nearest the declared line (mean of the two NRZ levels), m
    "detuning_m",          # 6  lam_res - lam_line of the declared line, m (positive = resonance red of the line)
    "detuning_hwhm",       # 7  detuning in half-linewidths (HWHM = lam_line^2 fwhm_hz / (2 c))
    "p_drop_w",            # 8  monitor optical input (CW drop, every line and order, NRZ averaged), W
    "i_monitor_a",         # 9  monitor photocurrent incl. dark current at the PD temperature, A
    "p_in_w",              # 10 power at the ring input at its declared line, W
    "oma_w",               # 11 bus-output OMA of the declared line (|P_out,1 - P_out,0|), W
    "reloma",              # 12 relOMA = |P_thru,1 - P_thru,0| / P_in at the ring's own through port, linear
    "er_db",               # 13 extinction ratio at the ring's through port, 10 log10(max/min level), dB
    "il_db",               # 14 insertion loss of the high level at the ring's through port, dB
    "heater_code",         # 15 latched heater DAC register (applied code)
    "bias_v",              # 16 tick-average bias voltage at the junction (reverse positive), V
    "order",               # 17 longitudinal order index of the resonance nearest the declared line
    "line_on",             # 18 line the ring sits on within the wrong-line window (-1 none)
    "t_base_k",            # 19 base temperature incl. the XPU rise (die level, replicated per ring), K
    "monitor_code",        # 20 latest released monitor ADC code (sensor, for records)
    "oracle_reloma",       # 21 oracle relOMA (stable points) at the last oracle evaluation, linear
    "ber",                 # 22 instantaneous BER of the declared line from oma_w
    "declared_line",       # 23 declared line index of the ring (tx.assignment or channel_plan.ring_to_line)
)
TR = {name: i for i, name in enumerate(TRUTH_FIELDS)}      # Truth field name -> row index
N_TR = len(TRUTH_FIELDS)   # number of Truth fields

# accumulator slots
# Float accumulators af (B, N, NAF).
# "x h" means weighted by the ticks h of the step (a tick-weighted sum).
AF_SUM_DET = 0          # sum of detuning d x h, m ticks
AF_SUM_DET2 = 1         # sum of d^2 x h, m^2 ticks
AF_MAX_ABS_DET = 2      # max |d|, m
AF_SUM_RELOMA = 3       # sum of relOMA x h, relOMA linear
AF_SUM_ORACLE = 4       # sum of oracle relOMA x h - oracle relOMA - the best relOMA among the open-loop-stable points
AF_SUM_ORACLE_UNR = 5   # sum of unrestricted oracle relOMA x h - the best relOMA over every point
AF_HEATER_ENERGY = 6    # heater energy, sum of P_heater x dt, J
AF_EXP_ERRORS = 7       # expected bit errors, sum of BER x bits
AF_BITS = 8             # bits sent
AF_WIN_ERRORS = 9       # expected errors in the current BER window
AF_WIN_BITS = 10        # bits in the current BER window
AF_MAX_WIN_BER = 11     # largest BER of a complete window
AF_PEAK_SLEW = 12       # demanded peak slew of the heater register, codes/s
AF_SUM_PABS = 13        # sum of P_abs x h, W ticks
AF_MAX_ABS_ERR = 14     # max |lock error|, m
AF_SUM_ERR2 = 15        # sum of lock error^2 x h, m^2 ticks
AF_MONITOR_MIN_A = 16   # lowest monitor current since the start of scoring, A
AF_MONITOR_MAX_A = 17   # highest monitor current since the start of scoring, A
NAF = 18                # number of AF_* float accumulators per ring
# Integer accumulators ai (B, N, NAI)
AI_TICKS = 0            # ticks counted since the reset
AI_LOCKED = 1           # lock state with hysteresis, 0/1
AI_EVER_LOCKED = 2      # 1 after the first lock
AI_EXC_COUNT = 3        # excursions - locked -> unlocked after the first lock
AI_RUN_CUR = 4          # length of the current excursion, ticks
AI_RUN_MAX = 5          # longest completed excursion, ticks
AI_TICKS_UNLOCKED = 6   # ticks unlocked after the first lock
AI_FIRST_LOCK = 7       # tick of the first lock entry, -1 before it
AI_LAST_LOCK = 8        # tick at which the current / last locked run started, -1 before the first lock
AI_WRONG_TICKS = 9      # ticks on a foreign line
AI_WRONG_EVENTS = 10    # entries onto a foreign line
AI_WRONG_STATE = 11     # on a foreign line now, 0/1
AI_ORDER_LOCK = 12      # resonance order of the previous lock
AI_FSR_HOPS = 13        # locks on an order other than the one of the previous lock
AI_SAT_HI = 14          # ticks with the heater register at code_max
AI_SAT_LO = 15          # ticks with the heater register at code_min
AI_CODE_MIN = 16        # lowest heater register seen
AI_CODE_MAX = 17        # highest heater register seen
AI_PREV_POP_REG = 18    # heater register at the previous controller latch
AI_PREV_POP_TICK = 19   # tick of the previous controller latch
AI_BER_WINDOWS = 20     # complete BER windows
AI_BER_OVER = 21        # complete BER windows above ber_limit
AI_WIN_TICKS = 22       # ticks in the current BER window
AI_T0 = 23              # reset tick
AI_ABOVE0 = 24          # ticks above time_above threshold i at AI_ABOVE0 + i, up to N_ABOVE_MAX
N_ABOVE_MAX = 4         # the most time_above thresholds
AI_ORDER_PREV = AI_ABOVE0 + N_ABOVE_MAX     # order nearest the declared line at the end of the previous step
AI_ORDER_CHANGES = AI_ORDER_PREV + 1        # steps whose order differs from the previous step's, lock or not
NAI = AI_ORDER_CHANGES + 1                  # number of AI_* integer accumulators per ring
N_RUNHIST = 48          # log2 run-length bins (2^47 ticks = 4.5 years at 1 us)

# metric settings
# Float settings mpf (NMP_F,), SI units
MP_DT = 0               # plant tick, s
MP_THR = 1              # lock threshold, m
MP_HYST = 2             # lock hysteresis, m
MP_BER_LIMIT = 3        # BER limit of one window
MP_FINE_W = 4           # histogram fine half-width, m
MP_FINE_BIN = 5         # histogram fine bin width, m
MP_COARSE_W = 6         # histogram coarse half-width, m
MP_COARSE_BIN = 7       # histogram coarse bin width, m
MP_ABOVE0 = 8           # time_above threshold i at MP_ABOVE0 + i (m, up to N_ABOVE_MAX)
NMP_F = MP_ABOVE0 + N_ABOVE_MAX # number of MP_* float settings
# Integer settings mpi (NMP_I,)
MPI_HIST = 0            # 1 - histogram on
MPI_NFINE = 1           # fine histogram bins over -fine_w..+fine_w (both sides together)
MPI_NCOARSE = 2         # coarse histogram bins per side
MPI_BER_WIN = 3         # ticks per BER window (0 - none)
MPI_N_ABOVE = 4         # number of time_above thresholds
MPI_CODE_LO = 5         # heater code_min
MPI_CODE_HI = 6         # heater code_max
NMP_I = 8               # integer settings - MPI_* use columns 0-6 - column 7 is spare (always 0)
