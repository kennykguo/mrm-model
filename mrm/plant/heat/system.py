# Inspect the assembled source-to-observer paths, their gains and their time constants.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from dataclasses import dataclass
from dataclasses import field
import numpy as np
from mrm.plant.heat.constants import (
    Float64Array, Int64Array, OBSERVER_KINDS, SOURCE_KINDS,
)
from mrm.plant.heat.steps import (
    physics_linear_hold_coefficients, physics_write_observer_temperatures,
)


# section 6 - assembled system

# the assembled MIMO thermal plant of one bank for B uncertainty worlds.
# arrays (numba-ready) - taus_s, res_k_per_w (B, M) s and K/W.
# lag_src, lag_obs, lag_kind, lag_pair, lag_layer, lag_tail (M,) int64, lags sorted by observer with obs_ptr (O+1,).
# src_kind, src_ring (S,) and obs_kind, obs_ring (O,) int64 (ring -1 for free sites).
# per-ring index maps ring_obs, heater_obs, pd_obs, heater_src, wg_src, junction_src, driver_src (N,) (-1 when absent).
# temp_obs (T,), aggressor_src (A,).
# opt_lags (M_opt,) the lags of kind LAG_OPT_SELF or LAG_OPT_OTHER (the second pass of selfheat.solver_coupled_temperatures).
# names - src_names, obs_names.
# transport_delay_s (B,) s - ThermalScales.transport_delay_s, for the heater actuator FIFO (not applied here).
@dataclass(frozen=True, eq=False)
class ThermalSystem:
    taus_s: Float64Array
    res_k_per_w: Float64Array
    lag_src: Int64Array
    lag_obs: Int64Array
    lag_kind: Int64Array
    lag_pair: Int64Array
    lag_layer: Int64Array
    lag_tail: Int64Array
    obs_ptr: Int64Array
    src_kind: Int64Array
    src_ring: Int64Array
    src_names: tuple[str, ...]
    obs_kind: Int64Array
    obs_ring: Int64Array
    obs_names: tuple[str, ...]
    ring_obs: Int64Array
    heater_obs: Int64Array
    pd_obs: Int64Array
    temp_obs: Int64Array
    heater_src: Int64Array
    wg_src: Int64Array
    junction_src: Int64Array
    driver_src: Int64Array
    aggressor_src: Int64Array
    opt_lags: Int64Array
    n_rings: int
    meta: dict[str, Any] = field(default_factory=dict)
    transport_delay_s: Float64Array | None = None

    # number of worlds B.
    @property
    def helper_world_count(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
    ) -> (
        int  # return = B (1) - number of worlds - type int scalar
    ):
        return self.taus_s.shape[0]

    # number of lags M.
    @property
    def helper_lag_count(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
    ) -> (
        int  # return = M (1) - number of thermal lag states - type int scalar
    ):
        return self.taus_s.shape[1]

    # number of sources S.
    @property
    def helper_source_count(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
    ) -> (
        int  # return = S (1) - number of heat sources - type int scalar
    ):
        return self.src_kind.shape[0]

    # number of observers O.
    @property
    def helper_observer_count(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
    ) -> (
        int  # return = O (1) - number of temperature observers - type int scalar
    ):
        return self.obs_kind.shape[0]

    # exact FOH coefficients (a, c0, c1), each (B, M), for a step h_s (s).
    # see foh_coefficients.
    # axes - B = simulated worlds, M = thermal lags.
    def physics_linear_hold_coefficients(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
        h_s: float,  # h_s = h (s) - thermal step duration - type float scalar
    ) -> tuple[
        Float64Array,  # return[0] = a (1) - retained state fractions - type float64 ndarray, shape (B, M)
        Float64Array,  # return[1] = c_start (K/W) - starting-power gains - type float64 ndarray, shape (B, M)
        Float64Array,  # return[2] = c_end (K/W) - ending-power gains - type float64 ndarray, shape (B, M)
    ]:
        # convert each lag's time constant and settled rise per watt into coefficients for the requested linear power step.
        return physics_linear_hold_coefficients(self.taus_s, self.res_k_per_w, h_s)

    # all-zero lag states (B, M) (every observer at T_base).
    # axes - B = simulated worlds, M = thermal lags.
    def helper_zero_state(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
        batch: int | None = None,  # batch = B (1) - optional number of worlds - type int or None
    ) -> (
        Float64Array  # return = x (K) - zero initial temperature rises - type float64 ndarray, shape (B, M)
    ):
        # allocate one zero rise per lag for either the model batch or the caller's requested number of worlds.
        return np.zeros((self.helper_world_count if batch is None else int(batch), self.helper_lag_count))

    # lag states (B, M) in steady state for constant source powers u_w (B|1, S) W - x_m = r_m u_src(m).
    # axes - B = simulated worlds, S = heat sources, M = thermal lags.
    def physics_steady_state(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
        u_w: ArrayLike,  # u_w = P_source (W) - constant source powers - type array-like, shape (S,) or (B, S)
    ) -> (
        Float64Array  # return = x_ss (K) - steady lag-state temperature rises - type float64 ndarray, shape (B, M)
    ):
        # u is the matrix of steady source powers in watts, one row per world.
        u = np.atleast_2d(np.asarray(u_w, dtype=np.float64))
        # dx_m/dt = 0 gives x_m = r_m*P_source. lag_src selects that power for each lag.
        return self.res_k_per_w * u[:, self.lag_src]

    # observer temperatures (B, O) = t_base_k + sum of lag states (Python form of thermal_outputs).
    # axes - B = simulated worlds, O = temperature observers, M = thermal lags.
    def physics_observer_temperatures(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
        x: ArrayLike,  # x = x (K) - lag-state temperature rises - type array-like, shape (B, M)
        t_base_k: ArrayLike = 0.0,  # t_base_k = T_base (K) - base temperature of each world - type array-like, scalar or shape (1 or B,)
    ) -> (
        Float64Array  # return = T_observer (K) - absolute observer temperatures - type float64 ndarray, shape (B, O)
    ):
        x = np.atleast_2d(x)
        out = np.zeros((x.shape[0], self.helper_observer_count))
        physics_write_observer_temperatures(x, self.obs_ptr, np.atleast_1d(np.asarray(t_base_k, np.float64)), out)
        return out

    # index of a source by kind and ring (or by name for aggressors).
    def helper_source_index(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
        kind: str,  # kind = kind (1) - source or observer kind name - type str
        ring: int | None = None,  # ring = k (1) - physical ring index or no ring filter - type int or None
        name: str | None = None,  # name = name (1) - optional exact element name - type str or None
    ) -> (
        int  # return = s (1) - matching heat-source index - type int scalar
    ):
        # map a named heat source or a unique kind-and-ring match to its power-input column.
        return helper_find_thermal_element_index(self.src_names, self.src_kind, self.src_ring, SOURCE_KINDS, kind, ring, name)

    # index of an observer by kind and ring (or by name for temperature sensors).
    def helper_observer_index(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
        kind: str,  # kind = kind (1) - source or observer kind name - type str
        ring: int | None = None,  # ring = k (1) - physical ring index or no ring filter - type int or None
        name: str | None = None,  # name = name (1) - optional exact element name - type str or None
    ) -> (
        int  # return = o (1) - matching temperature-observer index - type int scalar
    ):
        # map a named readout or a unique kind-and-ring match to its temperature-output column.
        return helper_find_thermal_element_index(self.obs_names, self.obs_kind, self.obs_ring, OBSERVER_KINDS, kind, ring, name)

    # (lag_src, lag_obs, lag_kind, opt_lags, obs_ptr, src_ring, ring_obs) - the index arrays of selfheat.solver_coupled_temperatures, in its argument order.
    # axes - N = physical rings, S = heat sources, O = temperature observers, M = thermal lags, M_opt = optical heating lags.
    def helper_kernel_array_views(
        self: ThermalSystem,  # self = self (mixed units) - thermal lag gains, time constants and their source and observer indices - type ThermalSystem record
    ) -> tuple[
        Int64Array,  # return[0] = s_m (1) - source index of each lag - type int64 ndarray, shape (M,)
        Int64Array,  # return[1] = o_m (1) - observer index of each lag - type int64 ndarray, shape (M,)
        Int64Array,  # return[2] = kind_m (1) - heat-path kind of each lag - type int64 ndarray, shape (M,)
        Int64Array,  # return[3] = m_opt (1) - optical lag indices - type int64 ndarray, shape (M_opt,)
        Int64Array,  # return[4] = p_observer (1) - observer boundaries in the lag array - type int64 ndarray, shape (O+1,)
        Int64Array,  # return[5] = k_source (1) - ring attachment of each source - type int64 ndarray, shape (S,)
        Int64Array,  # return[6] = o_ring (1) - mode-temperature observer of each ring - type int64 ndarray, shape (N,)
    ]:
        return (
            self.lag_src,
            self.lag_obs,
            self.lag_kind,
            self.opt_lags,
            self.obs_ptr,
            self.src_ring,
            self.ring_obs,
        )

    # established method names and Python hooks share the same descriptors.


# index of the one element with this name, or with this kind and ring.
# raises KeyError otherwise.
def helper_find_thermal_element_index(
    names: tuple[str, ...],  # names = names (1) - ordered element names - type tuple of strings
    kinds: Int64Array,  # kinds = kind_indices (1) - kind code of each element - type int64 ndarray, shape (element_count,)
    rings: Int64Array,  # rings = ring_indices (1) - ring attachment of each element - type int64 ndarray, shape (element_count,)
    kind_list: tuple[str, ...],  # kind_list = kind_names (1) - ordered source or observer kind names - type tuple of strings
    kind: str,  # kind = kind (1) - source or observer kind name - type str
    ring: int | None,  # ring = k (1) - physical ring index or no ring filter - type int or None
    name: str | None,  # name = name (1) - optional exact element name - type str or None
) -> (
    int  # return = index (1) - unique matching element index - type int scalar
):
    # a named lookup identifies one element without a ring-and-kind search.
    if name is not None:
        # return the stored position of the matching name.
        if name in names:
            return names.index(name)
        # an unknown explicit name cannot select a thermal element.
        raise KeyError(f"no element named {name!r}")
    k = kind_list.index(kind)
    # restrict the lookup to the requested kind and optional physical ring.
    hit = np.flatnonzero((kinds == k) & ((rings == ring) if ring is not None else True))
    # a kind-and-ring lookup must identify exactly one element.
    if hit.size != 1:
        raise KeyError(f"{kind} ring={ring}: {hit.size} matches")
    return int(hit[0])
