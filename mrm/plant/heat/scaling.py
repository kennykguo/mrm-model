# Scale thermal gains and time constants for a sampled device.
from __future__ import annotations

from numpy.typing import ArrayLike
from typing import Mapping
from typing import Sequence
import numpy as np
from mrm.plant.heat.constants import (
    BoolArray, Float64Array, Int64Array, LAYER_FAST, LAYER_SLOW, OBSERVER_KINDS, SCALING_HYPOTHESES,
    SOURCE_KINDS,
)
from mrm.plant.heat.layout import (
    ThermalScales,
)
from mrm.plant.heat.sites import (
    _Lags,
)


# section 7 - assembly
# assemble is the entry point and sits near the end of this section. read it first.
# the functions before it appear in the order assemble uses them.
# - small input helpers and the two builders _Lags and _Elements.
# - place sources and observers - assembly_thermal_sources_and_observers.
# - choose r and tau per heat path - assembly_append_interim_heat_path_lags or assembly_append_extracted_heat_path_lags.
# - package share - physics_replace_package_tail_preserving_dc_gain.
# - chip uncertainty - physics_pair_dc_scale and physics_shared_pair_time_scales.
# - the stage functions that assemble calls, then assemble.

# a scalar, (B,) or (B, 1) parameter as a 1-D array of length 1 or B.
# axes - B = simulated worlds.
def helper_normalize_world_parameter_vector(
    values: ArrayLike,  # values = values (input units) - parameter values to normalize - type array-like, scalar, (B,), or (B, 1)
    name: str,  # name = name (1) - element name or diagnostic parameter label - type str
) -> (
    Float64Array  # return = parameter (input units) - normalized world-parameter vector - type float64 ndarray, shape (1 or B,)
):
    parameter_array = np.asarray(values, dtype=np.float64)
    # a scalar specifies one shared world parameter.
    if parameter_array.ndim == 0:
        return parameter_array.reshape(1)
    # a single-column batch stores one value per simulated world.
    if parameter_array.ndim == 2 and parameter_array.shape[1] == 1:
        return parameter_array[:, 0]
    # each world needs one scalar parameter after normalization.
    if parameter_array.ndim != 1:
        raise ValueError(f"{name}: expected a scalar or (B,), got shape {parameter_array.shape}")
    return parameter_array


# the common batch length B of 1-row or B-row arrays.
# raises ValueError for two different lengths.
# axes - B = simulated worlds.
def helper_infer_world_count(
    values: dict[str, Float64Array],  # values = parameters (parameter units) - world-parameter arrays keyed by parameter name - type dict of float64 ndarrays with 1 or B rows, each value shared or shape (B,)
) -> (
    int  # return = B (1) - common world count inferred from parameter arrays - type int scalar
):
    world_count = 1
    # infer the number of worlds from parameters that carry separate rows.
    for name, parameter_array in values.items():
        row_count = parameter_array.shape[0]
        # a singleton row broadcasts and does not constrain the batch size.
        if row_count != 1:
            # all nonshared parameter arrays must agree on the number of worlds.
            if world_count not in (1, row_count):
                raise ValueError(f"inconsistent batch sizes: {name} has {row_count}, another has {world_count}")
            world_count = row_count
    return world_count


# scaling_hypothesis (a name, names or int codes) as B int codes into SCALING_HYPOTHESES.
# (todo) what is this function??
# axes - B = simulated worlds.
def helper_encode_thermal_scaling_hypotheses(
    hypotheses: str | Sequence[str] | ArrayLike,  # hypotheses = hypotheses (1) - scaling hypothesis names or integer codes - type str, sequence of strings, or integer array-like, scalar or shape (B,)
    world_count: int,  # world_count = B (1) - number of worlds - type int scalar
) -> (
    Int64Array  # return = hypothesis (1) - integer scaling-hypothesis codes - type int64 ndarray, shape (B,)
):
    # a single hypothesis name describes a one-entry selection.
    if isinstance(hypotheses, str):
        hypotheses = [hypotheses]
    hypothesis_values = np.asarray(hypotheses)
    # integer inputs already identify the scaling laws by index.
    if hypothesis_values.dtype.kind in "iu":
        codes = hypothesis_values.astype(np.int64).reshape(-1)
    else:
        # translate the requested names to the stored hypothesis codes.
        try:
            codes = np.array([SCALING_HYPOTHESES.index(str(x)) for x in hypothesis_values.reshape(-1)], np.int64)
        except ValueError as e:
            # report the unrecognized scaling law using its public parameter name.
            raise ValueError(f"scaling_hypothesis must be one of {SCALING_HYPOTHESES}, got {hypotheses!r}") from e
    # every code must select an entry in the hypothesis table.
    if np.any((codes < 0) | (codes >= len(SCALING_HYPOTHESES))):
        raise ValueError(f"scaling_hypothesis codes out of range: {codes}")
    # a hypothesis applies to either the whole batch or one world per entry.
    if codes.shape[0] not in (1, world_count):
        raise ValueError(f"scaling_hypothesis has {codes.shape[0]} entries, batch is {world_count}")
    return np.broadcast_to(codes, (world_count,)).copy()


# in the full picture - assemble calls this once when a simulated chip supplies its own package share.
# the package lag is the slowest part of a warmup. it represents the whole die and package warming over milliseconds.
# this function changes when the warmth arrives. it does not change how much arrives in the end.
# lag_builder is the list of lags built so far. each lag has a gain r (K/W) and a time constant tau (s).
# a path is every lag with the same source and the same observer. its settled gain Z (K/W) is the sum of its gains.
# only lags marked tail_replaceable take part. the lag marked as the tail is the package lag.
# how much of the settled temperature rise should develop on the package time scale?
# a constant power P (W) gives one lag an eventual rise P*r (K), where r is its gain (K/W).
# for each path, split the eligible gain Z between the package lag and the other eligible lags.
# axes - B = simulated worlds.
def physics_replace_package_tail_preserving_dc_gain(
    lag_builder: _Lags,  # lag_builder = lags (mixed units) - lag indices, time constants, and thermal residues - type thermal lag builder
    tail_tau: ArrayLike,  # tail_tau = tau_tail (s) - absolute package-tail time constants - type array-like, shape (B,)
    tail_share: ArrayLike,  # tail_share = f (1) - fraction of the eligible steady rise assigned to the package lag - shape (B,) - type array-like
) -> (
    None  # return = None - update the eligible lags in lag_builder - type None
):
    eligible_lags_by_path: dict[tuple[int, int], list[int]] = {}
    # group eligible lags by their source and observer before redistributing settled gain.
    for lag_index, observer_index in enumerate(lag_builder.observer_indices):
        # only adjustable lags can fund the replacement package tail.
        if lag_builder.tail_replaceable[lag_index]:
            heat_path = (observer_index, lag_builder.source_indices[lag_index])
            eligible_lags_by_path.setdefault(heat_path, []).append(lag_index)

    # preserve total settled gain separately for each heat path.
    for (observer_index, source_index), eligible_lags in eligible_lags_by_path.items():
        pair_type = lag_builder.pair_codes[eligible_lags[0]]
        other_lags = [index for index in eligible_lags if not lag_builder.tail_flags[index]]
        package_lags = [index for index in eligible_lags if lag_builder.tail_flags[index]]

        # save the original eligible gain Z before editing any lag.
        total_gain_k_per_w = np.sum([lag_builder.residues_k_per_w[index] for index in eligible_lags], axis=0)
        # sum the nonpackage gains that can fund the new tail. an empty group contributes zero.
        old_other_gain_k_per_w = (
            np.sum([lag_builder.residues_k_per_w[index] for index in other_lags], axis=0)
            if other_lags else np.zeros(lag_builder.world_count)
        )

        # assign f*Z to the package and leave (1-f)*Z for the other lags.
        # for Z = 1000 K/W and f = 0.2, that gives 200 K/W for the package and 800 K/W for the rest.
        package_gain_k_per_w = tail_share * total_gain_k_per_w
        # allocate the fraction one minus the package share to the other eligible thermal paths.
        target_other_gain_k_per_w = total_gain_k_per_w * (1.0 - tail_share)

        # target / old sum gives one multiplier for all other lags, preserving their relative gains.
        # if their old sum is 900 K/W, multiply each by 800/900.
        # a zero old sum cannot be rescaled to a nonzero target. the model uses zero for those gains.
        with np.errstate(divide="ignore", invalid="ignore"):
            # rescale the remaining terms so their settled sum plus the package gain is conserved.
            other_gain_scale = np.where(
                old_other_gain_k_per_w != 0.0, target_other_gain_k_per_w / old_other_gain_k_per_w, 0.0
            )
        # scale the other eligible gains to leave the requested fraction in the tail.
        for lag_index in other_lags:
            # apply the same factor to each eligible nonpackage residue within that path.
            lag_builder.residues_k_per_w[lag_index] = lag_builder.residues_k_per_w[lag_index] * other_gain_scale

        # store the requested package gain in one lag and keep its time constant fixed during later scaling.
        if package_lags:
            package_lag = package_lags[0]
            lag_builder.residues_k_per_w[package_lag] = package_gain_k_per_w
            lag_builder.time_constants_s[package_lag] = np.broadcast_to(tail_tau, (lag_builder.world_count,)).copy()
            lag_builder.fixed_time_constants[package_lag] = True
            # one package lag carries the new tail. remove the redundant contributions.
            for lag_index in package_lags[1:]:
                lag_builder.residues_k_per_w[lag_index] = np.zeros(lag_builder.world_count)
        else:
            # create a package term when there is no eligible tail to reuse.
            lag_builder.assembly_append_heat_path_lag(
                observer_index, source_index, tail_tau, package_gain_k_per_w, LAYER_SLOW, pair_type,
                tailable=True, tail=True, fixed_tau=True,
            )


# in the full picture - each simulated chip (world) can have stronger or weaker heating than the nominal model.
# s_DC (1) is the multiplier on the settled gain r (K/W) of a heat path. a value of 1.2 means 20 percent more temperature rise per watt.
# the user gives one number for every path, or rules keyed by source kind and observer kind such as "heater->ring_mode_weighted".
# this function returns the s_DC of one kind of path for every world. assemble multiplies each lag's gain by it.
# multiply all DC-scale rules matching this source/observer kind pair.
# axes - B = simulated worlds.
def physics_pair_dc_scale(
    dc_scale: ArrayLike | Mapping[str, ArrayLike],  # dc_scale = s_DC (1) - DC residue scales or source-to-observer matching rules - type array-like or mapping to array-like values, scalar or shape (B,) per rule
    source_kind_name: str,  # source_kind_name = source_kind (1) - source kind of the heat path - type str
    observer_kind_name: str,  # observer_kind_name = observer_kind (1) - observer kind of the heat path - type str
    world_count: int,  # world_count = B (1) - number of worlds - type int scalar
) -> (
    Float64Array  # return = s_DC (1) - product of all matching DC-scale rules - type float64 ndarray, shape (B,)
):
    # a scalar or vector scale applies to every source-observer pair.
    if not isinstance(dc_scale, Mapping):
        return np.broadcast_to(helper_normalize_world_parameter_vector(dc_scale, "dc_scale"), (world_count,))
    # start at 1 per world and multiply every applicable rule into that world's gain factor.
    # for example, a global factor of 1.2 and a matching path factor of 0.5 give 0.6.
    factor = np.ones(world_count)
    # match scaling rules against the heat source and temperature observer kinds.
    for key, value in dc_scale.items():
        # the wildcard supplies the fallback scale for every pair.
        if key == "*":
            # multiply the shared wildcard factor into the scale of every matching path.
            factor = factor * helper_normalize_world_parameter_vector(value, "dc_scale[*]")
            # the fallback needs no source or observer pattern matching.
            continue
        # a pair-specific rule must specify both ends of the heat path.
        if "->" not in key:
            raise ValueError(f"dc_scale key {key!r} must be '*' or '<source>-><observer>'")
        source_pattern, observer_pattern = (pattern.strip() for pattern in key.split("->", 1))
        # validate the source and observer patterns against their respective kind tables.
        for pattern, valid_kinds in ((source_pattern, SOURCE_KINDS), (observer_pattern, OBSERVER_KINDS)):
            # a named pattern must identify a supported thermal element.
            if pattern != "*" and pattern not in valid_kinds:
                raise ValueError(f"dc_scale key {key!r}: unknown kind {pattern!r}")
        # apply a rule only to a path matching both of its ends.
        if source_pattern in ("*", source_kind_name) and observer_pattern in ("*", observer_kind_name):
            # combine the pair-specific and wildcard scales multiplicatively.
            factor = factor * helper_normalize_world_parameter_vector(value, f"dc_scale[{key}]")
    return np.broadcast_to(factor, (world_count,))


# in the full picture - each simulated chip (world) draws two time factors, s_fast (1) and s_slow (1).
# they multiply the time constants tau (s) of the lags to model a chip that warms faster or slower than nominal.
# normally a lag takes the factor of its own layer - s_fast for the ring and oxide, s_slow for the die and package.
# that rule breaks for some fitted paths. a path is every lag with the same source and observer.
# a fitted path can hold lags with positive and negative gains r (K/W) whose sum gives a smooth warmup curve.
# if its fast and slow lags were stretched by different factors, they would stop cancelling and the curve would bend the wrong way.
# this function finds those paths and gives all their lags one shared factor k (1), between s_fast and s_slow.
# it returns a mask of the lags that need the shared factor and the factor itself. assemble applies it.
# how does thermal uncertainty change the speed of a fitted warmup curve?
# positive and negative lag contributions can cancel during warmup.
# scaling all adjustable time constants by k changes each exp(-t/tau) to exp(-(t/k)/tau).
# the adjustable part of the curve keeps its shape and runs on the stretched time axis.
# for example, k = 2 moves the adjustable response at 1 ms to 2 ms.
# choose one time multiplier per qualifying heat path and chip so positive and negative fitted terms keep their cancellation.
# axes - B = simulated worlds, M = thermal lags.
def physics_shared_pair_time_scales(
    tau: Float64Array,  # tau = tau (s) - thermal time constants - type float64 ndarray, shape (B, M)
    res: Float64Array,  # res = r (K/W) - thermal residues - type float64 ndarray, shape (B, M)
    obs: Int64Array,  # obs = o_m (1) - observer indices - type int64 ndarray, shape (M,)
    src: Int64Array,  # src = s_m (1) - source indices - type int64 ndarray, shape (M,)
    layer: Int64Array,  # layer = layer (1) - fast or slow layer code of each lag - type int64 ndarray, shape (M,)
    fixed: BoolArray,  # fixed = fixed_tau (1) - lags whose absolute time constants must not be rescaled - type bool ndarray, shape (M,)
    s_fast: ArrayLike,  # s_fast = s_fast (1) - fast-layer time-scale multipliers - type array-like, shape (B,)
    s_slow: ArrayLike,  # s_slow = s_slow (1) - slow-layer time-scale multipliers - type array-like, shape (B,)
    tau_split: float,  # tau_split = tau_split (s) - boundary between fast and slow time scales - type float scalar
) -> tuple[
    BoolArray,  # return[0] = whole_pair (1) - lags that require one shared pair time scale - type bool ndarray, shape (M,)
    Float64Array | None,  # return[1] = s_pair (1) - shared time scales, or None when no pair needs coupling - type float64 ndarray, shape (B, M), or None
]:
    lag_count = obs.shape[0]
    shared_time_scale_mask = np.zeros(lag_count, bool)
    adjustable = ~fixed
    # without adjustable time constants there is no curve to rescale.
    if lag_count == 0 or not adjustable.any():
        return (
            shared_time_scale_mask,
            None,
        )

    # give lags with the same source and observer a common path index.
    source_index_span = int(src.max()) + 1
    # encode each observer-source pair as one index with disjoint ranges for different observers.
    path_keys = obs.astype(np.int64) * source_index_span + src.astype(np.int64)
    _, path_index = np.unique(path_keys, return_inverse=True)
    path_index = path_index.reshape(-1)
    # contiguous zero-based path indices require one more slot than their maximum.
    path_count = int(path_index.max()) + 1
    adjustable_path_indices = path_index[adjustable]

    # first check whether the path has adjustable lags in both the fast and slow groups.
    has_fast_lag = np.zeros(path_count, bool)
    has_slow_lag = np.zeros(path_count, bool)
    has_fast_lag[adjustable_path_indices[layer[adjustable] == LAYER_FAST]] = True
    has_slow_lag[adjustable_path_indices[layer[adjustable] != LAYER_FAST]] = True
    # separately find the gain range across all adjustable lags on each path and chip.
    # both signs can occur in the same group. fixed lags do not enter either check.
    world_count = res.shape[0]
    min_residue = np.full((path_count, world_count), np.inf)
    max_residue = np.full((path_count, world_count), -np.inf)
    np.minimum.at(min_residue, adjustable_path_indices, res[:, adjustable].T)
    np.maximum.at(max_residue, adjustable_path_indices, res[:, adjustable].T)
    # one chip must have both signs on this path. np.any then checks across chips.
    has_mixed_signs = np.any((min_residue < 0.0) & (max_residue > 0.0), axis=1)
    # if both checks pass, share a multiplier across the path's adjustable lags on every chip.
    paths_needing_shared_scale = has_fast_lag & has_slow_lag & has_mixed_signs
    # select the adjustable lags on paths that require one shared scale.
    shared_time_scale_mask = adjustable & paths_needing_shared_scale[path_index]
    # if no path qualifies, keep the separate fast and slow factors.
    if not shared_time_scale_mask.any():
        return (
            shared_time_scale_mask,
            None,
        )

    selected_path_indices = path_index[shared_time_scale_mask]
    selected_gains_k_per_w = res[:, shared_time_scale_mask]
    selected_time_constants_s = tau[:, shared_time_scale_mask]

    # for a unit power step, each lag contributes r*(1-exp(-t/tau)) and settles to r.
    # sum both the cutoff response and the settled gains for each path and world.
    settled_gain_k_per_w = np.zeros((path_count, world_count))
    cutoff_gain_k_per_w = np.zeros((path_count, world_count))
    # a lag with time constant tau develops the fraction 1 - exp(-cutoff/tau) by the cutoff.
    lag_fraction_at_cutoff = -np.expm1(-float(tau_split) / selected_time_constants_s)
    np.add.at(settled_gain_k_per_w, selected_path_indices, selected_gains_k_per_w.T)
    # sum each lag's gain times its developed fraction into the corresponding path.
    np.add.at(cutoff_gain_k_per_w, selected_path_indices, (selected_gains_k_per_w * lag_fraction_at_cutoff).T)
    with np.errstate(divide="ignore", invalid="ignore"):
        # w measures how much of the adjustable response has developed by the cutoff.
        # clip it to [0, 1] and use w = 0 for a zero settled gain.
        fast_weight = np.clip(
            np.where(settled_gain_k_per_w != 0.0, cutoff_gain_k_per_w / settled_gain_k_per_w, 0.0), 0.0, 1.0
        )
        fast_factor = np.asarray(s_fast, float)[None, :]
        slow_factor = np.asarray(s_slow, float)[None, :]
        # calculate k for each path and chip from the fitted step fraction w and the requested factors.
        # log(k) = w*log(s_fast) + (1-w)*log(s_slow), so k = s_fast^w*s_slow^(1-w).
        # for w = 0.5 with factors 2 and 0.5, the geometric mean is 1.
        path_time_factor = np.where(
            fast_factor == slow_factor,
            fast_factor,
            np.exp(fast_weight * np.log(fast_factor) + (1.0 - fast_weight) * np.log(slow_factor)),
        )
    # repeat the same path factor for its lags on each chip. the mask says where to use it.
    return (
        shared_time_scale_mask,
        np.ascontiguousarray(path_time_factor[path_index].T),
    )


# turn each ThermalScales field into an array with 1 shared entry or B entries.
# the dict also lets helper_infer_world_count find B from the fields that have B entries.
# axes - B = simulated worlds.
def helper_normalize_thermal_scale_arrays(
    scales: ThermalScales,  # scales = scales (mixed units) - thermal uncertainty factors and optional package-tail parameters - type ThermalScales record
) -> (
    dict[str, Float64Array]  # return = scale_arrays (field units) - uncertainty factors keyed by short name - type dict of float64 ndarrays, shape (1 or B,)
):
    scale_arrays = {
        "time_scale_fast": helper_normalize_world_parameter_vector(scales.time_scale_fast, "time_scale_fast"),
        "time_scale_slow": helper_normalize_world_parameter_vector(scales.time_scale_slow, "time_scale_slow"),
        "crosstalk_scale": helper_normalize_world_parameter_vector(scales.crosstalk_scale, "crosstalk_scale"),
    }

    # include the package tail when a share of the dc gain was requested.
    if scales.package_tail_share_frac is not None:
        scale_arrays["pkg_tail_share"] = helper_normalize_world_parameter_vector(
            scales.package_tail_share_frac, "package_tail_share_frac"
        )
        # default tau when only the share is drawn - assumed 4 ms, [CO22-TCPMT] circuit-level start-up (row T2)
        package_tail_tau_s = 4.0e-3 if scales.package_tail_tau_s is None else scales.package_tail_tau_s
        scale_arrays["pkg_tail_tau"] = helper_normalize_world_parameter_vector(package_tail_tau_s, "package_tail_tau_s")

    # dc_scale is one factor, or a set of rules keyed by source and observer kind.
    if isinstance(scales.dc_scale, Mapping):
        # normalize each pair-specific scale over simulated worlds.
        for rule_key, rule_value in scales.dc_scale.items():
            scale_arrays[f"dc[{rule_key}]"] = helper_normalize_world_parameter_vector(rule_value, f"dc_scale[{rule_key}]")
    else:
        # a single dc scale applies uniformly across all heat paths.
        scale_arrays["dc"] = helper_normalize_world_parameter_vector(scales.dc_scale, "dc_scale")

    scale_arrays["transport_delay_s"] = helper_normalize_world_parameter_vector(scales.transport_delay_s, "transport_delay_s")
    # transport delay can postpone heat arrival only by a nonnegative interval.
    if np.any(~(scale_arrays["transport_delay_s"] >= 0.0)):
        raise ValueError("transport_delay_s must be >= 0")

    # the hypothesis entry is a placeholder. only its length matters, so that it counts toward B.
    hypothesis = scales.scaling_hypothesis
    # a single law is shared across chips. a sequence can select a different law for each chip.
    hypothesis_count = 1 if isinstance(hypothesis, str) else np.asarray(hypothesis).reshape(-1).shape[0]
    scale_arrays["scaling_hypothesis"] = np.zeros(hypothesis_count)
    return scale_arrays


# look up the settled-gain factor s_DC of every lag from its source kind and observer kind.
# axes - B = simulated worlds, S = heat sources, O = temperature observers, M = thermal lags.
def physics_lag_dc_factors(
    dc_scale: ArrayLike | Mapping[str, ArrayLike],  # dc_scale = s_DC (1) - DC residue scales or source-to-observer matching rules - type array-like or mapping to array-like values, scalar or shape (B,) per rule
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index of each lag - type int64 ndarray, shape (M,)
    lag_observer_indices: Int64Array,  # lag_observer_indices = o_m (1) - observer index of each lag - type int64 ndarray, shape (M,)
    src_kind: Int64Array,  # src_kind = source_kind (1) - kind code of each source - type int64 ndarray, shape (S,)
    obs_kind: Int64Array,  # obs_kind = observer_kind (1) - kind code of each observer - type int64 ndarray, shape (O,)
    world_count: int,  # world_count = B (1) - number of worlds - type int scalar
) -> (
    Float64Array  # return = s_DC (1) - settled-gain factor of each lag - type float64 ndarray, shape (B, M)
):
    lag_count = lag_source_indices.shape[0]
    dc_factors = np.ones((world_count, lag_count))
    # match each lag's scale to its source and observer kinds.
    for lag_index in range(lag_count):
        source_kind_name = SOURCE_KINDS[src_kind[lag_source_indices[lag_index]]]
        observer_kind_name = OBSERVER_KINDS[obs_kind[lag_observer_indices[lag_index]]]
        dc_factors[:, lag_index] = physics_pair_dc_scale(
            dc_scale, source_kind_name, observer_kind_name, world_count
        )
    return dc_factors


# choose the time factor of every lag - s_fast or s_slow by layer, or one shared factor per path.
# physics_shared_pair_time_scales decides which paths need the shared factor.
# axes - B = simulated worlds, M = thermal lags.
def physics_lag_time_factors(
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - time constants before scaling - type float64 ndarray, shape (B, M)
    thermal_residues_k_per_w: Float64Array,  # thermal_residues_k_per_w = r (K/W) - residues before scaling - type float64 ndarray, shape (B, M)
    lag_observer_indices: Int64Array,  # lag_observer_indices = o_m (1) - observer index of each lag - type int64 ndarray, shape (M,)
    lag_source_indices: Int64Array,  # lag_source_indices = s_m (1) - source index of each lag - type int64 ndarray, shape (M,)
    lag_layers: Int64Array,  # lag_layers = layer (1) - fast or slow layer code of each lag - type int64 ndarray, shape (M,)
    fixed_time_constants: BoolArray,  # fixed_time_constants = fixed_tau (1) - lags whose time constants must not be rescaled - type bool ndarray, shape (M,)
    fast_time_scale: Float64Array,  # fast_time_scale = s_fast (1) - fast-layer time factor - type float64 ndarray, shape (B,)
    slow_time_scale: Float64Array,  # slow_time_scale = s_slow (1) - slow-layer time factor - type float64 ndarray, shape (B,)
    tau_split_s: float,  # tau_split_s = tau_split (s) - boundary between fast and slow time scales - type float scalar
    source_count: int,  # source_count = S (1) - number of sources - type int scalar
) -> tuple[
    Float64Array,  # return[0] = s_time (1) - time factor of each lag - type float64 ndarray, shape (B, M)
    int,  # return[1] = path_count (1) - number of paths that use one shared factor - type int scalar
]:
    # start from the layer rule - fast lags take s_fast and slow lags take s_slow.
    time_factors = np.where(lag_layers[None, :] == LAYER_FAST, fast_time_scale[:, None], slow_time_scale[:, None])
    # replace the layer factors where fitted lags need to keep their timing relative to each other.
    whole_pair_mask, whole_pair_factors = physics_shared_pair_time_scales(
        time_constants_s,
        thermal_residues_k_per_w,
        lag_observer_indices,
        lag_source_indices,
        lag_layers,
        fixed_time_constants,
        fast_time_scale,
        slow_time_scale,
        tau_split_s,
    )
    # unselected lags keep their requested fast or slow factor here.
    if whole_pair_factors is not None:
        time_factors = np.where(whole_pair_mask[None, :], whole_pair_factors, time_factors)
    # count the distinct source-to-observer paths among the selected lags.
    shared_path_keys = lag_observer_indices[whole_pair_mask] * source_count + lag_source_indices[whole_pair_mask]
    shared_path_count = int(np.unique(shared_path_keys).size)
    return (
        time_factors,
        shared_path_count,
    )
