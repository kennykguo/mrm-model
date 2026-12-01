# Assign each heater, optical absorber and temperature observer its position and array index.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from typing import Mapping
from typing import Sequence
import numpy as np
from mrm.plant.heat.constants import (
    Float64Array, Int64Array, OBS_HEATER, OBS_PD, OBS_RING, OBS_TEMP, SRC_AGGRESSOR, SRC_DRIVER, SRC_HEATER,
    SRC_JUNCTION, SRC_WG,
)
from mrm.plant.heat.layout import (
    LayoutSites,
)


# collect source-to-observer lag terms before sorting and scaling.
# time_constants_s and residues_k_per_w store per-world values in s and K/W.
# source_indices, observer_indices, layer_codes, and pair_codes are dimensionless indices.
class _Lags:

    # initialize the builder without changing the physical model.
    def __init__(
        self: _Lags,  # self = self (mixed units) - lists of fitted gains, time constants and path indices - type _Lags record
        B: int,  # B = B (1) - number of worlds - type int scalar
    ) -> (
        None  # return = None - initialize the mutable storage - type None
    ):
        self.world_count = B
        # each list has one entry per lag. entry m of every list describes lag m.
        self.observer_indices = []  # observer that reads the lag
        self.source_indices = []  # source that drives the lag
        self.time_constants_s = []  # tau (s) - one value per world - shape (B,)
        self.residues_k_per_w = []  # r (K/W) - one value per world - shape (B,)
        self.layer_codes = []  # LAYER_FAST or LAYER_SLOW - selects the time-scale factor
        self.pair_codes = []  # PAIR_SELF, PAIR_CROSS, or PAIR_SITE
        self.tail_replaceable = []  # the lag belongs to a path whose package share can be reassigned
        self.tail_flags = []  # the lag is the package lag of its path
        self.fixed_time_constants = []  # tau is absolute and takes no time-scale factor

    # append a lag with its source, observer, time constant, and thermal residue.
    # axes - B = simulated worlds.
    def assembly_append_heat_path_lag(
        self: _Lags,  # self = self (mixed units) - lists of fitted gains, time constants and path indices - type _Lags record
        obs: int,  # obs = obs (1) - observer index - type int scalar
        src: int,  # src = src (1) - source index - type int scalar
        tau: ArrayLike,  # tau = tau (s) - lag time constant for each world - type array-like, scalar or shape (B,)
        res: ArrayLike,  # res = r (K/W) - thermal residue for each world - type array-like, scalar or shape (B,)
        layer: int,  # layer = layer (1) - fast or slow layer code - type int scalar
        pair: int,  # pair = pair (1) - self, cross-ring, or site pair code - type int scalar
        tailable: bool = False,  # tailable = tailable (1) - pair permits replacing its package tail - type bool scalar
        tail: bool = False,  # tail = tail (1) - this lag is a package tail - type bool scalar
        fixed_tau: bool = False,  # fixed_tau = fixed_tau (1) - keep the lag time constant absolute - type bool scalar
    ) -> (
        None  # return = None - append one thermal lag to the builder - type None
    ):
        self.observer_indices.append(obs)
        self.source_indices.append(src)
        self.time_constants_s.append(np.broadcast_to(np.asarray(tau, float), (self.world_count,)).copy())
        self.residues_k_per_w.append(np.broadcast_to(np.asarray(res, float), (self.world_count,)).copy())
        self.layer_codes.append(layer)
        self.pair_codes.append(pair)
        # record whether the optional package tail can redistribute this lag's gain.
        self.tail_replaceable.append(bool(tailable))
        self.tail_flags.append(bool(tail))
        self.fixed_time_constants.append(bool(fixed_tau))    # absolute tau - no time_scale, no 'resistance' factor

    # established method names and Python hooks share the same descriptors.


# source and observer instances of the bank with their positions (um) and ring attachment.
class _Elements:

    # initialize the builder without changing the physical model.
    def __init__(
        self: _Elements,  # self = self (mixed units) - names, positions and ring assignments of sources and observers - type _Elements record
    ) -> (
        None  # return = None - initialize the mutable storage - type None
    ):
        self.src_kind, self.src_ring, self.src_names, self.src_xy = [], [], [], []
        self.obs_kind, self.obs_ring, self.obs_names, self.obs_xy = [], [], [], []

    # append a heat source and return its source index.
    def assembly_append_heat_source(
        self: _Elements,  # self = self (mixed units) - names, positions and ring assignments of sources and observers - type _Elements record
        kind: int,  # kind = kind (1) - element kind code - type int scalar
        ring: int,  # ring = ring (1) - ring attachment, with -1 for a free site - type int scalar
        name: str,  # name = name (1) - element name or diagnostic parameter label - type str
        xy: ArrayLike,  # xy = r_site (um) - site coordinates - type array-like, shape (2,)
    ) -> (
        int  # return = s (1) - index of the appended source - type int scalar
    ):
        self.src_kind.append(kind)
        self.src_ring.append(ring)
        self.src_names.append(name)
        self.src_xy.append(np.asarray(xy, float))
        # the appended source occupies the final zero-based position.
        return len(self.src_kind) - 1

    # append a temperature observer and return its observer index.
    def assembly_append_temperature_observer(
        self: _Elements,  # self = self (mixed units) - names, positions and ring assignments of sources and observers - type _Elements record
        kind: int,  # kind = kind (1) - element kind code - type int scalar
        ring: int,  # ring = ring (1) - ring attachment, with -1 for a free site - type int scalar
        name: str,  # name = name (1) - element name or diagnostic parameter label - type str
        xy: ArrayLike,  # xy = r_site (um) - site coordinates - type array-like, shape (2,)
    ) -> (
        int  # return = o (1) - index of the appended observer - type int scalar
    ):
        self.obs_kind.append(kind)
        self.obs_ring.append(ring)
        self.obs_names.append(name)
        self.obs_xy.append(np.asarray(xy, float))
        # the appended observer occupies the final zero-based position.
        return len(self.obs_kind) - 1

    # established method names and Python hooks share the same descriptors.


# build the bank's heat sources, temperature observers, and index maps.
# ring sources and ring or heater observers use ring-centre coordinates.
# photodiodes and attached sensors use their specified or default offsets.
# include a driver only where a site or default driver offset exists.
# turn the physical layout into two indexed lists - where power enters and where temperature is read.
def assembly_thermal_sources_and_observers(
    layout: LayoutSites,  # layout = sites (um) - source and observer site coordinates - type LayoutSites record
    n: int,  # n = N (1) - number of rings - type int scalar
    src_kinds: Sequence[str],  # src_kinds = source_kinds (1) - source kind names to include - type sequence of strings
    obs_kinds: Sequence[str],  # obs_kinds = observer_kinds (1) - observer kind names to include - type sequence of strings
    pd_offset: Sequence[float],  # pd_offset = Delta_r_PD (um) - default monitor offset from its ring centre - type two coordinates
    ts_offset: Sequence[float],  # ts_offset = Delta_r_sensor (um) - default attached-sensor offset - type two coordinates
    driver_offset: Sequence[float] | None = None,  # driver_offset = Delta_r_driver (um) - optional driver offset from its ring centre - type two coordinates or None
) -> tuple[
    _Elements,  # return[0] = elements (mixed units) - source and observer kinds, names, coordinates, and ring attachments - type thermal element builder
    dict[str, Int64Array],  # return[1] = indices (1) - per-ring, temperature-sensor, and aggressor index maps - type dict of named int64 ndarrays, one index vector per kind with length equal to its site count
]:

    elements = _Elements()

    # kind name              | kind code    | per-ring index map
    centre_sources = (
        ("heater",               SRC_HEATER,   "heater_src"),
        ("waveguide_absorption", SRC_WG,       "wg_src"),
        ("junction",             SRC_JUNCTION, "junction_src"),
    )
    centre_observers = (
        ("ring_mode_weighted",   OBS_RING,     "ring_obs"),
        ("heater_resistor",      OBS_HEATER,   "heater_obs"),
    )

    # each entry maps a ring to a source or observer index. -1 means the element is absent.
    per_ring_index_names = (
        "heater_src", "wg_src", "junction_src", "driver_src", "ring_obs", "heater_obs", "pd_obs",
    )
    indices = {name: np.full(n, -1, np.int64) for name in per_ring_index_names}
    ring_centres_um = layout.ring_xy_um

    # place the ring-local sources relative to each physical ring centre.
    for ring_index in range(n):
        ring_centre_um = ring_centres_um[ring_index]
        # the table maps source kinds to their codes and index arrays.
        for kind_name, kind_code, index_name in centre_sources:
            # install only the heat source types requested for this model.
            if kind_name in src_kinds:
                indices[index_name][ring_index] = elements.assembly_append_heat_source(
                    kind_code, ring_index, f"{kind_name}{ring_index}", ring_centre_um
                )

        # rings without driver heating need no driver position.
        if "driver" not in src_kinds:
            continue
        # use the layout position when a driver table exists. a nonfinite row marks an absent driver.
        if layout.driver_xy_um is not None:
            driver_position_um = layout.driver_xy_um[ring_index]
        # reconstruct the driver position from its fitted ring-relative offset.
        elif driver_offset is not None:
            # translate the measured ring-relative driver offset to absolute coordinates.
            driver_position_um = ring_centre_um + np.asarray(driver_offset, float)
        else:
            # skip the driver when neither a position nor an offset is available.
            continue
        # omit missing positions from the finite thermal layout.
        if np.all(np.isfinite(driver_position_um)):
            indices["driver_src"][ring_index] = elements.assembly_append_heat_source(
                SRC_DRIVER, ring_index, f"driver{ring_index}", driver_position_um
            )

    # aggressors use their layout positions with ring attachment -1 for a free site.
    aggressor_indices = []
    # free aggressors require both enabled heating and supplied positions.
    if "aggressor" in src_kinds and layout.aggressor_xy_um is not None:
        # each named aggressor adds an independent source of heat.
        for name, position_um in zip(layout.aggressor_names, layout.aggressor_xy_um):
            aggressor_indices.append(elements.assembly_append_heat_source(SRC_AGGRESSOR, -1, name, position_um))

    # place ring-local temperature observers at their physical sites.
    for ring_index in range(n):
        ring_centre_um = ring_centres_um[ring_index]
        # the table maps observer kinds to their lookup arrays.
        for kind_name, kind_code, index_name in centre_observers:
            # install only the requested temperature measurement types.
            if kind_name in obs_kinds:
                indices[index_name][ring_index] = elements.assembly_append_temperature_observer(
                    kind_code, ring_index, f"{kind_name}{ring_index}", ring_centre_um
                )

        if "monitor_pd" in obs_kinds:
            # use the model's offset when the layout has no finite monitor position.
            monitor_position_um = None
            # prefer the monitor location measured in the layout.
            if layout.pd_xy_um is not None:
                monitor_position_um = layout.pd_xy_um[ring_index]
            # use the fallback geometry when the supplied monitor location is missing.
            if monitor_position_um is None or not np.all(np.isfinite(monitor_position_um)):
                # translate the fitted monitor offset to the installed ring centre.
                monitor_position_um = ring_centre_um + np.asarray(pd_offset, float)
            indices["pd_obs"][ring_index] = elements.assembly_append_temperature_observer(
                OBS_PD, ring_index, f"monitor_pd{ring_index}", monitor_position_um
            )

    sensor_indices = []
    # temperature sensors need enabled readout and known positions.
    if "temp_sensor" in obs_kinds and layout.temp_sensor_xy_um is not None:
        # record one observer per named sensor at its own location.
        for sensor_index, name in enumerate(layout.temp_sensor_names):
            attached_ring = int(layout.temp_sensor_ring[sensor_index])
            # attached sensors use the offset of the ROM self table. free sensors use layout coordinates.
            if attached_ring >= 0:
                # place the attached sensor relative to its host ring.
                sensor_position_um = ring_centres_um[attached_ring] + np.asarray(ts_offset, float)
            else:
                # use the layout's absolute sensor position when the offset rule does not apply.
                sensor_position_um = layout.temp_sensor_xy_um[sensor_index]
            sensor_indices.append(elements.assembly_append_temperature_observer(OBS_TEMP, attached_ring, name, sensor_position_um))

    indices["temp_obs"] = np.array(sensor_indices, np.int64)
    # retain the lookup from each external aggressor to its thermal input.
    indices["aggressor_src"] = np.array(aggressor_indices, np.int64)
    return (
        elements,
        indices,
    )


# in the full picture - the interim model does not calculate ring-to-ring heating from the exact distance.
# it uses a few fixed coupling fractions - one for nearest neighbours, one for second neighbours, and one for all others.
# this function decides which of those bands each pair of rings is in. the caller picks the fraction from the rank.
# rank 1 is the nearest distinct distance from a ring. rank 2 is the next distinct distance. rank 99 is anything farther. rank 0 is a ring with itself.
# example - rings at 0, 100, and 200 um. ring 0 sees ring 1 at rank 1 and ring 2 at rank 2.
# the function also returns every centre-to-centre distance in um, which the caller uses for warmup times.
# rank ring pairs by their first and second distinct neighbour distances.
# (todo) helper func, move it out
# axes - N = physical rings.
def physics_neighbor_ranks_and_distances(
    ring_xy: Float64Array,  # ring_xy = r_ring (um) - ring centre coordinates - type float64 ndarray, shape (N, 2)
) -> tuple[
    Int64Array,  # return[0] = rank (1) - symmetric neighbour ranks - type int64 ndarray, shape (N, N)
    Float64Array,  # return[1] = d (um) - ring centre distances - type float64 ndarray, shape (N, N)
]:

    ring_count = ring_xy.shape[0]
    # offset[i, j] is the vector from ring j to ring i. take its length across x and y.
    centre_offsets_um = ring_xy[:, None, :] - ring_xy[None, :, :]
    # use the Euclidean norm of the coordinate differences for centre-to-centre distance.
    centre_distances_um = np.linalg.norm(centre_offsets_um, axis=-1)

    # rank 99 marks a pair outside the first two distinct neighbour distances.
    ranks_from_ring = np.full((ring_count, ring_count), 99, np.int64)
    ring_indices = np.arange(ring_count)
    relative_distance_tolerance = 1e-6
    absolute_distance_tolerance_um = 1e-9
    # measure each other ring's distance relative to this ring.
    for ring_index in range(ring_count):
        other_rings = ring_indices[ring_indices != ring_index]
        distances_to_other_rings_um = centre_distances_um[ring_index, other_rings]

        # sort the distances and group nearly equal spacings under the first distance in each group.
        distinct_distances_um = []
        # walk outward so equal-distance neighbours can share a rank.
        for distance_um in np.sort(distances_to_other_rings_um):
            # the nearest ring starts the first distance group.
            if not distinct_distances_um:
                distinct_distances_um.append(distance_um)
                # the first group has no preceding distance to compare.
                continue
            last_distance_um = distinct_distances_um[-1]
            # combine a relative tolerance with a fixed tolerance for very small spacings.
            group_limit_um = last_distance_um * (1 + relative_distance_tolerance) + absolute_distance_tolerance_um
            # start a new group only beyond the current group's tolerance.
            if distance_um > group_limit_um:
                distinct_distances_um.append(distance_um)

        # assign ranks one and two to the first two distinct distance groups.
        for neighbor_rank, group_distance_um in enumerate(distinct_distances_um[:2], start=1):
            # use the same spacing tolerance when assigning rings to a group.
            tolerance_um = group_distance_um * relative_distance_tolerance + absolute_distance_tolerance_um
            # distances within the tolerance of this group receive the same neighbor rank.
            in_distance_group = np.abs(distances_to_other_rings_um - group_distance_um) <= tolerance_um
            ranks_from_ring[ring_index, other_rings[in_distance_group]] = neighbor_rank

    # use the closer rank assigned by either ring. rank 0 is reserved for a ring paired with itself.
    symmetric_ranks = np.minimum(ranks_from_ring, ranks_from_ring.T)
    np.fill_diagonal(symmetric_ranks, 0)
    return (
        symmetric_ranks,
        centre_distances_um,
    )


# the stage functions from here to assemble each do one step of assembly.
# assemble calls them in order.

# turn the layout argument into a LayoutSites record with one centre per ring.
def assembly_resolve_layout_sites(
    layout: LayoutSites | Mapping[str, Mapping[str, Any]] | None,  # layout = layout (um) - site coordinates or layout records - type LayoutSites, mapping, or None
    ring_count: int,  # ring_count = N (1) - number of rings - type int scalar
    ring_pitch_um: float | None,  # ring_pitch_um = d_pitch (um) - optional spacing for missing ring sites - type float or None
    temp_sensors: Sequence[Mapping[str, Any]] | None,  # temp_sensors = sensors (mixed units) - sensor site or attachment records - type sequence of mappings or None
) -> (
    LayoutSites  # return = sites (um) - ring, monitor, driver, sensor, and aggressor positions - type LayoutSites record
):
    if layout is None:
        # one ring needs no positions. place it at the origin.
        if ring_count != 1:
            raise ValueError("layout is required for more than one ring")
        layout = LayoutSites(np.zeros((1, 2)))
    # construct a layout record from the supplied site description.
    elif not isinstance(layout, LayoutSites):
        layout = LayoutSites.assembly_layout_from_sites(layout, ring_count, ring_pitch_um, temp_sensors)
    # the site layout must account for every ring in the model.
    if layout.helper_ring_count != ring_count:
        raise ValueError(f"layout has {layout.helper_ring_count} rings, n_rings is {ring_count}")
    return layout
