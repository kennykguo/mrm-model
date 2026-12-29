# Thermal array axes, source and observer kinds, units and reference data.
from __future__ import annotations

from numpy.typing import NDArray
from typing import TypeAlias
import numpy as np


SCHEMA_ROM = "thermal_rom/1"


# kind names of the sources (heat inputs) and observers (temperatures read).
# the codes below index these tuples
SOURCE_KINDS = ("heater", "waveguide_absorption", "junction", "driver", "aggressor")


OBSERVER_KINDS = ("ring_mode_weighted", "heater_resistor", "monitor_pd", "temp_sensor")


SRC_HEATER, SRC_WG, SRC_JUNCTION, SRC_DRIVER, SRC_AGGRESSOR = 0, 1, 2, 3, 4


OBS_RING, OBS_HEATER, OBS_PD, OBS_TEMP = 0, 1, 2, 3


# lag kinds - which input drives the lag in mrm.plant.selfheat.solver_coupled_temperatures (thermal_step ignores the kind).
LAG_EXOGENOUS = 0        # heater, junction, driver, aggressor - u0/u1 given by the caller


LAG_OPT_SELF = 1         # waveguide absorption of ring k -> ring k mode temperature - solved implicitly


LAG_OPT_CROSS_RING = 2   # waveguide absorption of ring j -> ring k != j mode temperature - lags one substep


LAG_OPT_OTHER = 3        # waveguide absorption -> any non-ring observer - uses the newly solved P_abs


# pair types - source and observer on the same ring, on two different rings, or one of them a free site
PAIR_SELF, PAIR_CROSS, PAIR_SITE = 0, 1, 2


# layers of the time-constant scaling - ring and oxide (fast), die and package (slow)
LAYER_FAST, LAYER_SLOW = 0, 1


# scaling hypotheses of ThermalScales.scaling_hypothesis.
# an int-coded per-world array uses these indices.
SCALING_HYPOTHESES = ("resistance", "capacitance", "independent")


# assign lags below this time constant to the fast ring and oxide layer.
# assign the remaining lags to the slow die and package layer.
# the source ranges are 1-124 us and 0.1-9 ms in thermal notes section 2.3.
# assumed - the boundary between L1 and L2.
DEFAULT_TAU_SPLIT_S = 3.0e-4


# sidecar acceptance thresholds of a FEM ROM (the extraction targets, docs/reference/ARCHITECTURE.md section 5.3).
ROM_STEP_ERR_MAX = 0.02          # max |dT - dT_FEM| / dT_ss, 10 ns .. 10 ms


ROM_FREQ_DB_MAX = 0.3            # |H| error, DC .. 1 MHz


ROM_FREQ_DEG_MAX = 3.0           # phase error, DC .. 1 MHz


ROM_SUPERPOSITION_MAX = 0.10     # 8-ring bank superposition error on the crosstalk residues


ROM_TAU_FAST_MAX_S = 1.0e-6      # the ROM must carry a pole below 1 us (waveguide-core self-heating)


ROM_TAU_SLOW_MIN_S = 1.0e-3      # the shared tau set must include the millisecond crosstalk poles


# crosstalk times follow Coenen et al. 2022, Table II, for neighbours 1 through 7.
# the ring pitch is 100 um and the first source-to-victim distance is 60 um.
# the tabulated values use undercut - values without undercut differ by at most 1.3 percent.
# the distance convention is heat source to victim, as in thermal notes section 2.5.
# subtracting two inferred 20 um ring radii gives 60 um at a 100 um pitch.
# crosstalk_tau_s takes them in that convention, and the interim assembly converts its centre distances (_interim_lags).
# the distances 160..660 um assume that the 100 um pitch continues (inferred).
XT_TABLE_D_UM = np.array([60.0, 160.0, 260.0, 360.0, 460.0, 560.0, 660.0])


XT_TABLE_TAU_S = np.array([4.14, 5.67, 6.57, 7.21, 7.82, 8.48, 8.99]) * 1e-3


_FOH_SERIES_Y = 1.0e-3   # below this y = h/tau the FOH coefficients use their Taylor series (numerics only)


# array types specify storage precision - each parameter states its physical shape.
Float64Array: TypeAlias = NDArray[np.float64]


Complex128Array: TypeAlias = NDArray[np.complex128]


Int64Array: TypeAlias = NDArray[np.int64]


BoolArray: TypeAlias = NDArray[np.bool_]


NumericArray: TypeAlias = NDArray[np.generic]


RealValue: TypeAlias = float | np.floating | NDArray[np.floating]


# report a thermal ROM schema, checksum, or array-integrity failure.
class RomIntegrityError(ValueError):
    pass
