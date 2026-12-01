# Assemble thermal lags and source indices for the selected layout and device properties.
from __future__ import annotations

from typing import Any
from typing import Mapping
from typing import Sequence
import numpy as np
from mrm.plant.heat.constants import (
    Float64Array, Int64Array, LAG_OPT_CROSS_RING, LAG_OPT_OTHER, LAG_OPT_SELF, OBSERVER_KINDS, OBS_RING,
    PAIR_CROSS, SCALING_HYPOTHESES, SOURCE_KINDS, SRC_WG,
)
from mrm.plant.heat.extracted_paths import (
    assembly_extracted_heat_paths,
)
from mrm.plant.heat.layout import (
    InterimRom, LayoutSites, ThermalScales,
)
from mrm.plant.heat.measured_paths import (
    assembly_interim_heat_paths,
)
from mrm.plant.heat.rom import (
    ThermalRom,
)
from mrm.plant.heat.scaling import (
    helper_encode_thermal_scaling_hypotheses, helper_normalize_thermal_scale_arrays, physics_lag_dc_factors,
    physics_lag_time_factors, physics_replace_package_tail_preserving_dc_gain,
)
from mrm.plant.heat.sites import (
    assembly_resolve_layout_sites,
)
from mrm.plant.heat.system import (
    ThermalSystem,
)


# choose which lags to keep and the order that puts each observer's lags together.
# axes - B = simulated worlds, M = thermal lags, M_kept = retained lags.
def helper_order_kept_lags_by_observer(
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - scaled time constants - type float64 ndarray, shape (B, M)
    thermal_residues_k_per_w: Float64Array,  # thermal_residues_k_per_w = r (K/W) - scaled residues - type float64 ndarray, shape (B, M)
    lag_observer_indices: Int64Array,  # lag_observer_indices = o_m (1) - observer index of each lag - type int64 ndarray, shape (M,)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index of each lag - type int64 ndarray, shape (M,)
    prune_abs_k_per_w: float,  # prune_abs_k_per_w = r_min (K/W) - prune lags whose residue magnitude never exceeds this threshold - type float scalar
) -> (
    Int64Array  # return = order (1) - indices of the kept lags in their final order - type int64 ndarray, shape (M_kept,)
):
    # keep a lag when its gain exceeds the threshold in at least one world.
    keep = np.any(np.abs(thermal_residues_k_per_w) > float(prune_abs_k_per_w), axis=0)
    # with zero threshold only exactly zero contributions can be removed.
    if prune_abs_k_per_w == 0.0:
        keep = np.any(thermal_residues_k_per_w != 0.0, axis=0)
    # sort by observer, then source, then world 0's time constant. lexsort takes its last key first.
    order = np.lexsort((time_constants_s[0], lag_source_indices, lag_observer_indices))
    return order[keep[order]]


# find where each observer's lags start and end in the sorted lag arrays.
# observer o reads lags obs_ptr[o] up to obs_ptr[o+1]-1.
# for example, lag observers [0, 0, 1, 2, 2, 2] give obs_ptr = [0, 2, 3, 6].
# axes - O = temperature observers, M = thermal lags.
def helper_count_observer_lag_boundaries(
    lag_observer_indices: Int64Array,  # lag_observer_indices = o_m (1) - observer index of each lag, sorted - type int64 ndarray, shape (M,)
    observer_count: int,  # observer_count = O (1) - number of observers - type int scalar
) -> (
    Int64Array  # return = p_observer (1) - lag-array boundaries of each observer - type int64 ndarray, shape (O+1,)
):
    # count the lags of observer o into slot o+1, then accumulate the counts.
    obs_ptr = np.zeros(observer_count + 1, np.int64)
    np.add.at(obs_ptr, lag_observer_indices + 1, 1)
    return np.cumsum(obs_ptr)


# label each lag by how the self-heating solver must treat its source power.
# only lags driven by waveguide absorption get an optical label. the rest stay LAG_EXOGENOUS.
# axes - S = heat sources, O = temperature observers, M = thermal lags.
def helper_classify_optical_lags(
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index of each lag - type int64 ndarray, shape (M,)
    lag_observer_indices: Int64Array,  # lag_observer_indices = o_m (1) - observer index of each lag - type int64 ndarray, shape (M,)
    src_kind: Int64Array,  # src_kind = source_kind (1) - kind code of each source - type int64 ndarray, shape (S,)
    src_ring: Int64Array,  # src_ring = k_source (1) - ring attachment of each source - type int64 ndarray, shape (S,)
    obs_kind: Int64Array,  # obs_kind = observer_kind (1) - kind code of each observer - type int64 ndarray, shape (O,)
    obs_ring: Int64Array,  # obs_ring = k_observer (1) - ring attachment of each observer - type int64 ndarray, shape (O,)
) -> (
    Int64Array  # return = kind_m (1) - LAG_* code of each lag - type int64 ndarray, shape (M,)
):
    lag_kinds = np.zeros(lag_observer_indices.shape[0], np.int64)
    optical_source_mask = src_kind[lag_source_indices] == SRC_WG
    ring_observer_mask = obs_kind[lag_observer_indices] == OBS_RING
    same_ring_mask = src_ring[lag_source_indices] == obs_ring[lag_observer_indices]
    # absorbed light warming its own ring - the solver finds this power and temperature together.
    lag_kinds[optical_source_mask & ring_observer_mask & same_ring_mask] = LAG_OPT_SELF
    # absorbed light warming another ring - the solver uses the absorbed power from the previous substep.
    lag_kinds[optical_source_mask & ring_observer_mask & ~same_ring_mask] = LAG_OPT_CROSS_RING
    # absorbed light warming a heater, monitor, or sensor - updated with the newly solved power.
    lag_kinds[optical_source_mask & ~ring_observer_mask] = LAG_OPT_OTHER
    return lag_kinds


# in the full picture - this runs once before a simulation. it builds the thermal model that the engines then read on every step.
# the model is a list of lags. a lag is one temperature contribution x (K) from one heat source to one place where temperature is read.
# each lag has a gain r (K/W), the settled rise per watt, and a time constant tau (s), the warmup time.
# the inputs say which model to use (rom), where things are (layout), and how this chip differs from nominal (scales).
# the output is a ThermalSystem - r and tau as arrays (B, M) for B simulated chips and M lags, plus index arrays that say which source and observer each lag joins.
# assemble the source-to-observer thermal system for the requested ring layout.
# choose the heat response for the layout, then assign the requested share of warming to the package lag.
# apply chip uncertainty last to set how much warming occurs and how quickly it develops.
# prune negligible residues and sort lags by observer, source, and time constant.
# classify optical heat paths for the implicit self-heating solver.
# stages 2, 3, and 5 change the predicted temperatures. stages 1, 4, 6, and 7 only prepare or pack.
# build a thermal system that converts source powers in watts into the temperature rise at each measurement site.
def assembly_thermal_system(
    rom: ThermalRom | InterimRom,  # rom = model (mixed units) - extracted or interim thermal heat-path model - type ThermalRom or InterimRom record
    layout: LayoutSites | Mapping[str, Mapping[str, Any]] | None,  # layout = layout (um) - site coordinates or layout records - type LayoutSites, mapping, or None
    n_rings: int,  # n_rings = N (1) - number of rings - type int scalar
    scales: ThermalScales | Mapping[str, Any] | None = None,  # scales = scales (mixed units) - thermal uncertainty factors and optional package-tail parameters - type ThermalScales record, mapping, or None
    *,
    sources: Sequence[str] | None = None,  # sources = source_kinds (1) - source kind names to include, or all kinds - type sequence of strings or None
    observers: Sequence[str] | None = None,  # observers = observer_kinds (1) - observer kind names to include, or all kinds - type sequence of strings or None
    temp_sensors: Sequence[Mapping[str, Any]] | None = None,  # temp_sensors = sensors (mixed units) - sensor site or attachment records - type sequence of mappings or None
    ring_pitch_um: float | None = None,  # ring_pitch_um = d_pitch (um) - optional spacing for missing ring sites - type float or None
    prune_abs_k_per_w: float = 0.0,  # prune_abs_k_per_w = r_min (K/W) - prune lags whose residue magnitude never exceeds this threshold - type float scalar
) -> (
    ThermalSystem  # return = system (mixed units) - assembled and scaled source-to-observer heat paths - type ThermalSystem record
):
    # stage 1 - turn the arguments into records and per-world arrays.
    ring_count = int(n_rings)
    layout = assembly_resolve_layout_sites(layout, ring_count, ring_pitch_um, temp_sensors)
    # default scales reproduce the nominal thermal model.
    if scales is None:
        scales = ThermalScales()
    # translate a parameter mapping into the same scale record as explicit inputs.
    elif isinstance(scales, Mapping):
        scales = ThermalScales(**scales)
    # enable all known heat sources when the caller supplies no source selection.
    source_kind_names = tuple(SOURCE_KINDS if sources is None else sources)
    # enable all known temperature readouts when the caller supplies no observer selection.
    observer_kind_names = tuple(OBSERVER_KINDS if observers is None else observers)
    # confirm that all requested heat inputs have recognized source codes.
    for kind_name in source_kind_names:
        # a source without a code cannot be routed into the thermal state.
        if kind_name not in SOURCE_KINDS:
            raise ValueError(f"unknown source kind {kind_name!r}")
    # confirm that all requested temperature outputs have recognized observer codes.
    for kind_name in observer_kind_names:
        # an observer without a code cannot receive a thermal lag.
        if kind_name not in OBSERVER_KINDS:
            raise ValueError(f"unknown observer kind {kind_name!r}")
    scale_arrays = helper_normalize_thermal_scale_arrays(scales)
    tau_split_s = float(scales.tau_split_s)
    meta: dict = {"n_rings": ring_count}

    # stage 2 - place the sources and observers, then choose r and tau for every heat path.
    # lags is a list with one entry per lag. nothing is scaled yet.
    if isinstance(rom, InterimRom):
        world_count, elements, element_indices, lags = assembly_interim_heat_paths(
            rom, layout, ring_count, source_kind_names, observer_kind_names, scale_arrays, meta
        )
    # use measured residue tables when assembling an extracted thermal model.
    elif isinstance(rom, ThermalRom):
        driver_requested = sources is not None and "driver" in sources
        world_count, elements, element_indices, lags = assembly_extracted_heat_paths(
            rom, layout, ring_count, source_kind_names, observer_kind_names, driver_requested,
            scale_arrays, tau_split_s, meta,
        )
    else:
        # assembly needs either fitted thermal data or an interim parameter model.
        raise TypeError(f"rom must be a ThermalRom or an InterimRom, got {type(rom).__name__}")

    # stage 3 - move the requested share of each path's settled rise onto the package time scale.
    if "pkg_tail_share" in scale_arrays:
        # split each eligible path's original gain before applying the chip uncertainty factors.
        package_tail_share = np.broadcast_to(scale_arrays["pkg_tail_share"], (world_count,))
        # a fractional package tail must leave gain available for the remaining response.
        if np.any((package_tail_share < 0) | (package_tail_share >= 1)):
            raise ValueError("package_tail_share_frac must be in [0, 1)")
        package_time_constants_s = np.broadcast_to(scale_arrays["pkg_tail_tau"], (world_count,))
        physics_replace_package_tail_preserving_dc_gain(lags, package_time_constants_s, package_tail_share)

    # stage 4 - turn the list of lags into arrays with one column per lag.
    # tau and r have one row per world. the labels are the same in every world.
    lag_count = len(lags.observer_indices)
    # a thermal system needs at least one path connecting heat to temperature.
    if lag_count == 0:
        raise ValueError("the assembled thermal system has no lags (no sources or observers)")
    time_constants_s = np.stack(lags.time_constants_s, axis=1)
    thermal_residues_k_per_w = np.stack(lags.residues_k_per_w, axis=1)
    lag_observer_indices = np.array(lags.observer_indices, np.int64)
    lag_source_indices = np.array(lags.source_indices, np.int64)
    # keep the layer, source and observer labels aligned with each lag.
    lag_layers = np.array(lags.layer_codes, np.int64)
    lag_pair_types = np.array(lags.pair_codes, np.int64)
    lag_tail_flags = np.array(lags.tail_flags, np.int64)
    fixed_time_constants = np.array(lags.fixed_time_constants, bool)
    src_kind = np.array(elements.src_kind, np.int64)
    src_ring = np.array(elements.src_ring, np.int64)
    # record which temperature output receives each lag contribution.
    obs_kind = np.array(elements.obs_kind, np.int64)
    obs_ring = np.array(elements.obs_ring, np.int64)

    # stage 5 - apply this chip's uncertainty factors.
    # gain factors change the eventual temperature rise. time factors change how quickly it develops.
    hypothesis_codes = helper_encode_thermal_scaling_hypotheses(scales.scaling_hypothesis, world_count)
    dc_factors = physics_lag_dc_factors(
        scales.dc_scale, lag_source_indices, lag_observer_indices, src_kind, obs_kind, world_count
    )
    # s_cross applies to cross-ring lags only. it is one for every other lag.
    cross_factors = np.ones((world_count, lag_count))
    crosstalk_scale = np.broadcast_to(scale_arrays["crosstalk_scale"], (world_count,))
    cross_factors[:, lag_pair_types == PAIR_CROSS] = crosstalk_scale[:, None]
    fast_time_scale = np.broadcast_to(scale_arrays["time_scale_fast"], (world_count,))
    slow_time_scale = np.broadcast_to(scale_arrays["time_scale_slow"], (world_count,))
    time_factors, shared_path_count = physics_lag_time_factors(
        time_constants_s,
        thermal_residues_k_per_w,
        lag_observer_indices,
        lag_source_indices,
        lag_layers,
        fixed_time_constants,
        fast_time_scale,
        slow_time_scale,
        tau_split_s,
        len(elements.src_kind),
    )
    # record how many paths share one time multiplier across their fitted terms.
    meta["time_scale_whole_pairs"] = shared_path_count
    # under the resistance hypothesis, a gain multiplier of 1.5 also multiplies tau by 1.5 because tau = R*C.
    # the crosstalk gain factor affects only residues. an explicitly set package time stays fixed.
    uses_resistance_hypothesis = (hypothesis_codes == SCALING_HYPOTHESES.index("resistance"))[:, None]
    resistance_time_factor = np.where(uses_resistance_hypothesis, dc_factors, 1.0)
    # tau_new = tau*s_time*s_resistance, except where tau is fixed.
    time_constants_s = np.where(
        fixed_time_constants[None, :], time_constants_s, time_constants_s * time_factors * resistance_time_factor
    )
    # r_new = r*s_DC*s_cross. s_cross is one for lags outside the cross-ring class.
    thermal_residues_k_per_w = thermal_residues_k_per_w * dc_factors * cross_factors
    # every scaled pole must still give a finite decaying thermal response.
    if np.any(~(time_constants_s > 0)) or not np.all(np.isfinite(time_constants_s)):
        raise ValueError("assembled time constants must be finite and > 0 (check time scales and dc_scale)")

    # stage 6 - drop lags with no gain, then sort so each observer's lags sit together.
    order = helper_order_kept_lags_by_observer(
        time_constants_s, thermal_residues_k_per_w, lag_observer_indices, lag_source_indices, prune_abs_k_per_w
    )
    time_constants_s = time_constants_s[:, order]
    thermal_residues_k_per_w = thermal_residues_k_per_w[:, order]
    lag_observer_indices = lag_observer_indices[order]
    lag_source_indices = lag_source_indices[order]
    lag_layers = lag_layers[order]
    # permute the path labels together with their sorted temperature states.
    lag_pair_types = lag_pair_types[order]
    lag_tail_flags = lag_tail_flags[order]
    obs_ptr = helper_count_observer_lag_boundaries(lag_observer_indices, obs_kind.shape[0])

    # stage 7 - label the lags that the self-heating solver treats specially, then pack the record.
    lag_kinds = helper_classify_optical_lags(
        lag_source_indices, lag_observer_indices, src_kind, src_ring, obs_kind, obs_ring
    )
    # opt_lags lists the lags that are updated with the newly solved absorbed power.
    opt_lags = np.flatnonzero((lag_kinds == LAG_OPT_SELF) | (lag_kinds == LAG_OPT_OTHER)).astype(np.int64)
    meta.update(
        scaling_hypothesis=[SCALING_HYPOTHESES[code] for code in np.unique(hypothesis_codes)],
        tail_from_scales="pkg_tail_share" in scale_arrays,
        layout=layout,
    )
    return ThermalSystem(
        taus_s=np.ascontiguousarray(time_constants_s),
        res_k_per_w=np.ascontiguousarray(thermal_residues_k_per_w),
        lag_src=lag_source_indices,
        lag_obs=lag_observer_indices,
        lag_kind=lag_kinds,
        lag_pair=lag_pair_types,
        lag_layer=lag_layers,
        lag_tail=lag_tail_flags,
        obs_ptr=obs_ptr,
        src_kind=src_kind,
        src_ring=src_ring,
        src_names=tuple(elements.src_names),
        obs_kind=obs_kind,
        obs_ring=obs_ring,
        obs_names=tuple(elements.obs_names),
        ring_obs=element_indices["ring_obs"],
        heater_obs=element_indices["heater_obs"],
        pd_obs=element_indices["pd_obs"],
        temp_obs=element_indices["temp_obs"],
        heater_src=element_indices["heater_src"],
        wg_src=element_indices["wg_src"],
        junction_src=element_indices["junction_src"],
        driver_src=element_indices["driver_src"],
        aggressor_src=element_indices["aggressor_src"],
        opt_lags=opt_lags,
        n_rings=ring_count,
        meta=meta,
        transport_delay_s=np.broadcast_to(scale_arrays["transport_delay_s"], (world_count,)).copy(),
    )


# assemble an interim thermal system from the named physical parameter overrides.
# InterimRom defines the heat-path equations, default values, and provenance.
def assembly_interim_thermal_system(
    layout: LayoutSites | Mapping[str, Mapping[str, Any]] | None = None,  # layout = layout (um) - site coordinates or layout records - type LayoutSites, mapping, or None
    n_rings: int = 1,  # n_rings = N (1) - number of rings - type int scalar
    scales: ThermalScales | Mapping[str, Any] | None = None,  # scales = scales (mixed units) - thermal uncertainty factors and optional package-tail parameters - type ThermalScales record, mapping, or None
    *,
    sources: Sequence[str] | None = None,  # sources = source_kinds (1) - source kind names to include, or all kinds - type sequence of strings or None
    observers: Sequence[str] | None = None,  # observers = observer_kinds (1) - observer kind names to include, or all kinds - type sequence of strings or None
    temp_sensors: Sequence[Mapping[str, Any]] | None = None,  # temp_sensors = sensors (mixed units) - sensor site or attachment records - type sequence of mappings or None
    ring_pitch_um: float | None = None,  # ring_pitch_um = d_pitch (um) - optional spacing for missing ring sites - type float or None
    **preset: Any,  # preset = parameters (field units) - InterimRom field values - type keyword values with InterimRom field types
) -> (
    ThermalSystem  # return = system (mixed units) - assembled interim heat-path model - type ThermalSystem record
):
    # construct the interim heat-path model from this preset and return its assembled thermal states and site maps.
    return assembly_thermal_system(InterimRom(**preset), layout, n_rings, scales, sources=sources, observers=observers,
                    temp_sensors=temp_sensors, ring_pitch_um=ring_pitch_um)
