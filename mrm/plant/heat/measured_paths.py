# Build the three-pole heat paths used in experiments from measured heater and crosstalk gains.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from typing import Sequence
from dataclasses import dataclass
import numpy as np
import warnings
from mrm.plant.heat.constants import (
    Float64Array, Int64Array, LAYER_FAST, LAYER_SLOW, OBS_HEATER, OBS_RING, PAIR_CROSS, PAIR_SELF, PAIR_SITE,
    SRC_HEATER, SRC_JUNCTION, SRC_WG,
)
from mrm.plant.heat.layout import (
    InterimRom, LayoutSites, physics_crosstalk_time_constant_s, physics_site_coupling_fraction,
)
from mrm.plant.heat.scaling import (
    helper_infer_world_count,
)
from mrm.plant.heat.sites import (
    _Elements, _Lags, assembly_thermal_sources_and_observers, physics_neighbor_ranks_and_distances,
)


# broadcast one interim parameter over worlds and rings.
# axes - B = simulated worlds, N = physical rings.
def _helper_broadcast_interim_ring_parameter(
    n: int,  # n = N (1) - physical ring count - type int scalar
    v: ArrayLike,  # v = parameter (field units) - interim parameter to broadcast - type array-like, scalar, (B,), (B, 1), or (B, N)
    name: str,  # name = name (1) - element name or diagnostic parameter label - type str
) -> (
    Float64Array  # return = parameter (input units) - parameter broadcast over worlds and rings - type float64 ndarray, shape (1 or B, 1 or N)
):
    values = np.asarray(v, dtype=np.float64)
    # a scalar supplies the same parameter to all worlds and rings.
    if values.ndim == 0:
        return values.reshape(1, 1)
    # a vector supplies one value per world shared across its rings.
    if values.ndim == 1:
        return values[:, None]
    # One column shares the world value across its rings. N columns give each ring its own value.
    if values.ndim == 2 and values.shape[1] in (1, n):
        return values
    raise ValueError(f"InterimRom.{name}: expected scalar, (B,), (B, 1) or (B, N), got shape {values.shape}")


# InterimRom fields as (B|1, N|1) arrays, with defaults resolved and bounds checked.
# the returned dict uses short keys. the table in the body maps each key to its InterimRom field.
# express every interim thermal parameter on compatible world and ring axes before using it to construct a heat path.
# axes - B = simulated worlds, N = physical rings.
def validation_check_and_broadcast_interim_parameters(
    spec: InterimRom,  # spec = model (mixed units) - interim thermal resistance and time-constant parameters - type InterimRom record
    n: int,  # n = N (1) - number of rings - type int scalar
) -> (
    dict[str, Float64Array]  # return = parameters (field units) - validated interim parameters with defaults resolved - type dict of float64 ndarrays, shape (1 or B, 1 or N)
):

    # short key          | InterimRom field         | value used when the field is None
    parameter_fields = (
        ("z0",                "z_heater_ring_k_per_w",  None),
        ("z_ratio",           "z_ratio_opt_heater",     None),
        ("tau_fast",          "tau_fast_s",             None),
        ("share_fast",        "share_fast_frac",        None),
        ("tau_slow",          "tau_slow_s",             None),
        ("tail_tau",          "tail_tau_s",             None),
        ("tail_share",        "tail_share_frac",        None),
        ("selfheat_tau",      "selfheat_tau_s",         None),
        ("heater_self_ratio", "heater_self_ratio",      None),
        ("heater_node_tau",   "heater_node_tau_s",      None),
        ("xt_nearest",        "xt_nearest_frac",        None),
        ("xt_floor",          "xt_floor_frac",          None),
        ("xt_next",           "xt_next_frac",           0.0),
        ("xt_tau_ref",        "xt_tau_ref_s",           None),
        ("xt_tau_min",        "xt_tau_min_s",           None),
        ("xt_tau_far",        "xt_tau_far_s",           0.0),
        ("ring_radius",       "ring_radius_um",         None),
        ("xt_dist_ref",       "xt_dist_ref_um",         None),
        ("xt_far",            "xt_far_um",              None),
        ("site_ref",          "site_ref_um",            None),
        ("site_max",          "site_max_frac",          None),
    )
    parameters = {}
    # convert each physical parameter into a world-by-ring array.
    for key, field_name, value_when_none in parameter_fields:
        field_value = getattr(spec, field_name)
        # use the model default when an optional parameter is absent.
        if field_value is None:
            field_value = value_when_none
        parameters[key] = _helper_broadcast_interim_ring_parameter(n, field_value, field_name)

    # the site floor defaults to the ring-to-ring floor.
    if spec.site_floor_frac is None:
        parameters["site_floor"] = parameters["xt_floor"]
    else:
        # the site floor controls the minimum coupling for a remote measurement site.
        parameters["site_floor"] = _helper_broadcast_interim_ring_parameter(n, spec.site_floor_frac, "site_floor_frac")

    # by default z*(1-f_sh) = 1. the optical gain left on the heater lags then equals the heater gain.
    optical_to_heater_gain_ratio = parameters["z_ratio"]
    # an explicit waveguide self-heating share overrides the inferred share.
    if spec.selfheat_share_frac is not None:
        parameters["f_sh"] = _helper_broadcast_interim_ring_parameter(n, spec.selfheat_share_frac, "selfheat_share_frac")
    else:
        # only the excess over the heater gain contributes to the inferred core share.
        parameters["f_sh"] = (optical_to_heater_gain_ratio - 1.0) / optical_to_heater_gain_ratio

    # positive heater resistance gives a positive temperature rise per applied watt.
    if np.any(parameters["z0"] <= 0):
        raise ValueError("z_heater_ring_k_per_w must be > 0")
    # reciprocity sets a lower bound on the optical-to-heater gain ratio.
    if np.any(optical_to_heater_gain_ratio < 1.0):
        raise ValueError("z_ratio_opt_heater must be >= 1 (Z_opt/Z_heater >= 1 by reciprocity)")
    # the heater self-response must cover the rise observed at the ring.
    if np.any(parameters["heater_self_ratio"] < 1.0):
        raise ValueError("heater_self_ratio must be >= 1 (R_th,H >= Z_heater->ring)")
    # the local self-heating share is a fraction of the total response.
    if np.any((parameters["f_sh"] < 0) | (parameters["f_sh"] > 1)):
        raise ValueError("selfheat_share_frac must be in [0, 1]")
    # a negative radius gives an invalid edge-to-edge gap.
    if np.any(parameters["ring_radius"] < 0):
        raise ValueError("ring_radius_um must be >= 0")
    # the site coupling floor represents a nonnegative share of heat.
    if np.any(parameters["site_floor"] < 0):
        raise ValueError("site_floor_frac must be >= 0")
    # A zero reference distance would divide by zero in the measured diffusion law.
    if np.any(~np.isfinite(parameters["xt_dist_ref"]) | (parameters["xt_dist_ref"] <= 0)):
        raise ValueError("xt_dist_ref_um must be finite and positive")
    # The assumed inverse-distance gain must have an ordered floor and cap in each device.
    if np.any((parameters["site_max"] < parameters["site_floor"]) | (parameters["site_max"] > 1)):
        raise ValueError("site_max_frac must be between site_floor_frac and 1")
    fast_share = parameters["share_fast"]
    tail_share = parameters["tail_share"]
    # the fast and tail shares must leave a nonnegative middle share.
    if np.any(fast_share < 0) or np.any(tail_share < 0) or np.any(fast_share + tail_share > 1):
        raise ValueError("share_fast_frac and tail_share_frac must be >= 0 with a sum <= 1")
    positive_time_keys = (
        "tau_fast", "tau_slow", "tail_tau", "selfheat_tau", "heater_node_tau", "xt_tau_ref", "xt_tau_min",
    )
    # check every time scale used by the interim heat paths.
    for key in positive_time_keys:
        # exponential lags decay only for positive time constants.
        if np.any(parameters[key] <= 0):
            raise ValueError(f"interim time constant {key} must be > 0")
    # the crosstalk response needs a supported choice of dynamics.
    if spec.crosstalk_dynamics not in ("imec", "self"):
        raise ValueError("crosstalk_dynamics must be 'imec' or 'self'")
    return parameters


# shared physical parameters for the three interim heat-path cases.
@dataclass
class _InterimHeatPaths:
    spec: InterimRom  # distance laws and timing assumptions for the interim thermal model
    elements: _Elements  # positions, kinds and host rings of heat sources and readouts
    parameter_arrays: dict[str, Float64Array]  # per-world and per-ring fitted parameters
    lag_builder: _Lags  # destination for the gain and time constant of each constructed lag
    heater_ring_dc_gain_k_per_w: Float64Array  # settled rise at each ring per heater watt, indexed by world and ring
    mean_heater_ring_dc_gain_k_per_w: Float64Array  # mean settled heater gain across rings in each world (K/W)
    optical_to_heater_gain_ratio: Float64Array  # ratio of optical-to-ring gain to heater-to-ring gain (1)
    heater_self_gain_ratio: Float64Array  # ratio of heater self-heating gain to heater-to-ring gain (1)
    optical_core_share: Float64Array  # fraction of the optical response carried by the fast core lag (1)
    ring_radii_um: Float64Array  # radii used to convert centre distances to edge gaps (um)
    neighbor_ranks: Int64Array  # distance group of each ring pair, zero for the same ring (1)
    ring_distances_um: Float64Array  # centre-to-centre distance for each ring pair (um)
    heater_response_lags: tuple[tuple[Float64Array, Float64Array, int, bool], ...]  # per component - time (s), share (1), layer code and package-tail flag

    # estimate how long heat takes to reach the other element using the gap between their edges.
    # axes - B = simulated worlds.
    def physics_path_time_constant_s(
        self: _InterimHeatPaths,  # self = paths (mixed units) - interim path parameters - type _InterimHeatPaths
        centre_distance_um: ArrayLike,  # centre_distance_um = d_centres (um) - separation between element centres - type array-like, scalar or broadcastable over worlds
        source_radius_um: ArrayLike,  # source_radius_um = R_source (um) - source radius or zero for a point site - type array-like, scalar or broadcastable over worlds
        observer_radius_um: ArrayLike,  # observer_radius_um = R_observer (um) - observer radius or zero for a point site - type array-like, scalar or broadcastable over worlds
    ) -> (
        Float64Array  # return = tau_cross (s) - one crosstalk time constant per world - shape (B,) - type float64 ndarray
    ):
        # the IMEC crosstalk law uses the gap between elements. clamp overlapping elements to zero gap.
        gap_um = np.maximum(centre_distance_um - source_radius_um - observer_radius_um, 0.0)
        # diffusion time grows with gap squared. the selected distance law sets the short- and long-range limits.
        return physics_crosstalk_time_constant_s(
            gap_um,
            self.parameter_arrays["xt_tau_ref"][:, 0],
            self.parameter_arrays["xt_dist_ref"][:, 0],
            self.parameter_arrays["xt_tau_min"][:, 0],
            None if self.spec.xt_tau_far_s is None else self.parameter_arrays["xt_tau_far"][:, 0],
            self.parameter_arrays["xt_far"][:, 0],
            self.spec.xt_tau_law,
        )

    # distribute a path gain Z_path across the reference ring's three heater lags.
    # axes - B = simulated worlds.
    def assembly_append_heater_response_shape(
        self: _InterimHeatPaths,  # self = paths (mixed units) - interim path parameters - type _InterimHeatPaths
        observer_index: int,  # observer_index = o (1) - observer index - type int scalar
        source_index: int,  # source_index = s (1) - source index - type int scalar
        thermal_gain_k_per_w: ArrayLike,  # thermal_gain_k_per_w = Z_0 (K/W) - dc gain per world - shape (B,) - type array-like
        ring_index: int,  # ring_index = i (1) - ring whose time constants and shares set the response - type int scalar
        pair_type: int,  # pair_type = pair (1) - heat path type code - type int scalar
    ) -> (
        None  # return = None - append the lags to lag_builder - type None
    ):
        for time_constants_s, gain_share, layer, is_package_tail in self.heater_response_lags:
            # r_m = Z_path*f_m so sum(r_m) gives the requested path gain.
            self.lag_builder.assembly_append_heat_path_lag(
                observer_index,
                source_index,
                time_constants_s[:, ring_index],
                thermal_gain_k_per_w * gain_share[:, ring_index],
                layer,
                pair_type,
                tailable=True,
                tail=is_package_tail,
            )

    # build the local temperature rise from direct core heating and the slower heater response.
    def assembly_append_same_ring_lags(
        self: _InterimHeatPaths,  # self = paths (mixed units) - interim path parameters - type _InterimHeatPaths
        observer_index: int,  # observer_index = o (1) - observer index - type int scalar
        source_index: int,  # source_index = s (1) - source index - type int scalar
        source_kind: int,  # source_kind = source_kind (1) - heat source code - type int scalar
        observer_kind: int,  # observer_kind = observer_kind (1) - temperature observer code - type int scalar
        ring_index: int,  # ring_index = i (1) - the ring that carries both elements - type int scalar
    ) -> (
        None  # return = None - append the lags to lag_builder - type None
    ):
        # Z_HR (K/W) is the settled heater-to-ring rise per watt on this ring.
        heater_gain_k_per_w = self.heater_ring_dc_gain_k_per_w[:, ring_index]

        if source_kind in (SRC_WG, SRC_JUNCTION) and observer_kind == OBS_RING:
            # waveguide-core heating gets an extra fast lag. the rest follows the heater response.
            core_share = self.optical_core_share[:, ring_index]
            gain_ratio = self.optical_to_heater_gain_ratio[:, ring_index]
            # optical or junction power has total gain z*Z_HR. assign its fraction f_core to the core lag.
            core_gain_k_per_w = gain_ratio * core_share * heater_gain_k_per_w
            self.lag_builder.assembly_append_heat_path_lag(
                observer_index,
                source_index,
                self.parameter_arrays["selfheat_tau"][:, ring_index],
                core_gain_k_per_w,
                LAYER_FAST,
                PAIR_SELF,
            )
            # distribute the remaining gain z*Z_HR*(1-f_core) over the three heater time scales.
            remaining_gain_k_per_w = gain_ratio * (1.0 - core_share) * heater_gain_k_per_w
            self.assembly_append_heater_response_shape(
                observer_index, source_index, remaining_gain_k_per_w, ring_index, PAIR_SELF
            )
            # the selected path already has its complete same-ring response.
            return

        # use Z_HR for heater-to-ring and for the reciprocal ring-to-heater path.
        self.assembly_append_heater_response_shape(
            observer_index, source_index, heater_gain_k_per_w, ring_index, PAIR_SELF
        )
        if source_kind == SRC_HEATER and observer_kind == OBS_HEATER:
            # add (h-1)*Z_HR to the heater's own path so the total is h*Z_HR.
            extra_gain_k_per_w = (self.heater_self_gain_ratio[:, ring_index] - 1.0) * heater_gain_k_per_w
            self.lag_builder.assembly_append_heat_path_lag(
                observer_index,
                source_index,
                self.parameter_arrays["heater_node_tau"][:, ring_index],
                extra_gain_k_per_w,
                LAYER_FAST,
                PAIR_SELF,
            )

    # turn neighbour rank and separation into the gain and rise time of a ring-to-ring heat path.
    def assembly_append_cross_ring_lags(
        self: _InterimHeatPaths,  # self = paths (mixed units) - interim path parameters - type _InterimHeatPaths
        observer_index: int,  # observer_index = o (1) - observer index - type int scalar
        source_index: int,  # source_index = s (1) - source index - type int scalar
        source_kind: int,  # source_kind = source_kind (1) - heat source code - type int scalar
        observer_kind: int,  # observer_kind = observer_kind (1) - temperature observer code - type int scalar
        source_ring: int,  # source_ring = j (1) - ring that carries the source - type int scalar
        observer_ring: int,  # observer_ring = i (1) - ring that carries the observer - type int scalar
    ) -> (
        None  # return = None - append the lags to lag_builder - type None
    ):
        # choose the coupling fraction from the first, second, or farther neighbour band.
        neighbor_rank = self.neighbor_ranks[observer_ring, source_ring]
        # use the fitted nearest-neighbour gain for the first distance group.
        if neighbor_rank == 1:
            coupling_fraction = self.parameter_arrays["xt_nearest"][:, 0]
        # use the second-neighbour gain when the model supplies one.
        elif neighbor_rank == 2 and self.spec.xt_next_frac is not None:
            coupling_fraction = self.parameter_arrays["xt_next"][:, 0]
        else:
            # more distant rings receive the model's background crosstalk fraction.
            coupling_fraction = self.parameter_arrays["xt_floor"][:, 0]

        source_heater_gain = self.heater_ring_dc_gain_k_per_w[:, source_ring]
        observer_heater_gain = self.heater_ring_dc_gain_k_per_w[:, observer_ring]
        # heater-to-ring and its reciprocal use the heater's ring for the reference gain.
        if source_kind == SRC_HEATER and observer_kind == OBS_RING:
            reference_gain_k_per_w = source_heater_gain
        # reverse the optical-to-heater path using its reciprocal heat coupling.
        elif source_kind in (SRC_WG, SRC_JUNCTION) and observer_kind == OBS_HEATER:
            reference_gain_k_per_w = observer_heater_gain
        else:
            # use sqrt(Z_source*Z_observer) so reversing the rings gives the same reference.
            reference_gain_k_per_w = np.sqrt(observer_heater_gain * source_heater_gain)

        # Z_cross = c_neighbor*Z_ref. a coupling fraction of 0.03 gives 3 percent of the reference gain.
        cross_gain_k_per_w = coupling_fraction * reference_gain_k_per_w
        # split Z_cross over the source ring's heater lags or assign it to one gap-based lag.
        if self.spec.crosstalk_dynamics == "self":
            self.assembly_append_heater_response_shape(
                observer_index, source_index, cross_gain_k_per_w, source_ring, PAIR_CROSS
            )
            # the heater-shaped lags already carry the full cross-ring gain. a gap-based lag would count it twice.
            return
        cross_time_constant_s = self.physics_path_time_constant_s(
            self.ring_distances_um[observer_ring, source_ring],
            self.ring_radii_um[:, source_ring],
            self.ring_radii_um[:, observer_ring],
        )
        self.lag_builder.assembly_append_heat_path_lag(
            observer_index, source_index, cross_time_constant_s, cross_gain_k_per_w,
            LAYER_SLOW, PAIR_CROSS,
        )

    # estimate the heat reaching a monitor, driver, sensor or aggressor from its distance to the other endpoint.
    def assembly_append_site_lags(
        self: _InterimHeatPaths,  # self = paths (mixed units) - interim path parameters - type _InterimHeatPaths
        observer_index: int,  # observer_index = o (1) - observer index - type int scalar
        source_index: int,  # source_index = s (1) - source index - type int scalar
        source_ring: int,  # source_ring = j (1) - ring that carries the source, or -1 for a free site - type int scalar
        observer_ring: int,  # observer_ring = i (1) - ring that carries the observer, or -1 for a free site - type int scalar
        source_is_ring_element: bool,  # source_is_ring_element = extended_source (1) - use the source ring radius when computing its edge - type bool scalar
        observer_is_ring_element: bool,  # observer_is_ring_element = extended_observer (1) - use the observer ring radius when computing its edge - type bool scalar
        pair_type: int,  # pair_type = pair (1) - heat path type code - type int scalar
    ) -> (
        None  # return = None - append one lag to lag_builder - type None
    ):
        # choose the source ring as the gain reference when present, then the observer ring, then the bank mean.
        if source_ring >= 0:
            reference_gain_k_per_w = self.heater_ring_dc_gain_k_per_w[:, source_ring]
        # use the observer's ring as a reference when the source has no ring.
        elif observer_ring >= 0:
            reference_gain_k_per_w = self.heater_ring_dc_gain_k_per_w[:, observer_ring]
        else:
            # use the bank-average heater gain when neither endpoint belongs to a ring.
            reference_gain_k_per_w = self.mean_heater_ring_dc_gain_k_per_w

        # use centre distance for site gain and edge separation for the lag time constant.
        source_xy_um = self.elements.src_xy[source_index]
        observer_xy_um = self.elements.obs_xy[observer_index]
        site_distance_um = float(np.linalg.norm(source_xy_um - observer_xy_um))
        # a ring element has the ring's radius. a point site has zero radius.
        source_radius_um = 0.0
        # measure the gap from the source ring edge for extended ring elements.
        if source_ring >= 0 and source_is_ring_element:
            source_radius_um = self.ring_radii_um[:, source_ring]
        observer_radius_um = 0.0
        # account for the observer radius at the other end of the gap.
        if observer_ring >= 0 and observer_is_ring_element:
            observer_radius_um = self.ring_radii_um[:, observer_ring]
        site_time_constant_s = self.physics_path_time_constant_s(
            site_distance_um, source_radius_um, observer_radius_um
        )
        # c_site falls as 1/d_centres between its bounds. the site lag gain is c_site*Z_ref.
        site_coupling_fraction = physics_site_coupling_fraction(
            site_distance_um,
            self.parameter_arrays["xt_nearest"][:, 0],
            self.parameter_arrays["site_floor"][:, 0],
            self.parameter_arrays["site_ref"][:, 0],
            self.parameter_arrays["site_max"][:, 0],
        )
        self.lag_builder.assembly_append_heat_path_lag(
            observer_index,
            source_index,
            site_time_constant_s,
            site_coupling_fraction * reference_gain_k_per_w,
            LAYER_SLOW,
            pair_type,
        )


# in the full picture - assemble calls this once, before any simulation step, when no finite-element model is fitted.
# it decides the whole interim thermal model - for every source and observer pair, how far the temperature rises and how fast.
# a source is a place where power (W) enters. an observer is a place where temperature (K) is read.
# the result goes into lag_builder, a list of lags. each lag_builder.add(observer, source, tau, r, layer, pair) appends one lag.
# the layer and pair arguments are labels for the later uncertainty scaling. they do not change r or tau here.
# parameter_arrays holds the InterimRom values under short keys. each array has shape (B, N).
# "z0" = Z0 (K/W) - settled heater-to-ring gain. "z_ratio" = z (1) - optical-to-ring gain over Z0.
# "heater_self_ratio" = h (1) - heater-to-heater gain over Z0. "f_sh" = f_sh (1) - share of the optical gain on the waveguide-core lag.
# "share_fast" = f_F (1) and "tail_share" = f_T (1) - shares of a path's settled gain on the fast lag and on the package lag.
# "tau_fast", "tau_slow", "tail_tau", "selfheat_tau", "heater_node_tau" (s) - time constants tau_F, tau_S, tau_T, tau_sh, tau_hn.
# "xt_nearest", "xt_next", "xt_floor", "site_floor" (1) - coupling fractions. "ring_radius" (um) - ring radius.
# how much does one source warm an observer on each time scale?
# each path is a sum of lags. a power step P (W) gives each lag a rise P*r*(1-exp(-t/tau)) in K.
# r (K/W) sets the eventual rise per watt. tau (s) sets how fast that rise develops.
# choose the gains and times for a same-ring path, a cross-ring path, or a path involving a separate site.
# each parameter array has one row per world and one column per ring.
# Z0 is the heater-to-ring settled gain. the three heater lags are tau_F, tau_S, and tau_T with shares f_F, 1-f_F-f_T, and f_T.
# pair of elements                          | settled gain    | lags
# same ring, heater -> ring                 | Z0              | the three heater lags
# same ring, light or junction -> heater    | Z0              | the three heater lags
# same ring, heater -> heater               | h*Z0            | the three heater lags, plus (h-1)*Z0 at tau_hn
# same ring, light or junction -> ring      | z*Z0            | f_sh*z*Z0 at tau_sh, the rest on the three heater lags
# two rings                                 | c_rank*Z_ref    | one lag from the gap law, or the three heater lags when crosstalk_dynamics='self'
# any pair with a monitor, driver, sensor, or aggressor | c_site(d)*Z_ref | one lag from the gap law
# give each source-observer pair a settled rise per watt and the time scales on which that rise develops.
# axes - B = simulated worlds, N = physical rings.
def assembly_append_interim_heat_path_lags(
    spec: InterimRom,  # spec = model (mixed units) - interim thermal resistance and time-constant parameters - type InterimRom record
    elements: _Elements,  # elements = elements (mixed units) - source and observer instances with ring attachments and coordinates - type thermal element builder
    layout: LayoutSites,  # layout = sites (um) - source and observer site coordinates - type LayoutSites record
    ring_count: int,  # ring_count = N (1) - number of rings - type int scalar
    world_count: int,  # world_count = B (1) - number of worlds - type int scalar
    parameter_arrays: dict[str, Float64Array],  # parameter_arrays = parameters (field units) - broadcast interim parameters in their named physical units - type dict of float64 ndarrays, shape (B, N)
    lag_builder: _Lags,  # lag_builder = lags (mixed units) - lag indices, time constants, and thermal residues - type thermal lag builder
) -> (
    None  # return = None - append the interim heat paths to the lag builder - type None
):
    # the heater-to-ring dc gain sets the scale for all interim paths.
    heater_ring_dc_gain_k_per_w = parameter_arrays["z0"]
    mean_heater_ring_dc_gain_k_per_w = heater_ring_dc_gain_k_per_w.mean(axis=1)
    # z is the ratio of optical-to-ring gain to heater-to-ring gain.
    optical_to_heater_gain_ratio = parameter_arrays["z_ratio"]
    # h is the ratio of heater-to-heater gain to heater-to-ring gain.
    heater_self_gain_ratio = parameter_arrays["heater_self_ratio"]
    # f_core is the share of optical-to-ring gain assigned to the waveguide core lag.
    optical_core_share = parameter_arrays["f_sh"]
    ring_radii_um = parameter_arrays["ring_radius"]
    neighbor_ranks, ring_distances_um = physics_neighbor_ranks_and_distances(layout.ring_xy_um)

    # (time constants in s, share of dc gain, layer, package-tail flag) in append order.
    # both ring and oxide lags belong to the fast layer. the die and package lag belongs to the slow layer.
    fast_share = parameter_arrays["share_fast"]
    tail_share = parameter_arrays["tail_share"]
    # f_slow = 1 - f_fast - f_tail so these three fractions add to one.
    # with f_fast = 0.4 and f_tail = 0.05, the middle lag receives 0.55 of the path gain.
    heater_response_lags = (
        (parameter_arrays["tau_fast"], fast_share, LAYER_FAST, False),
        (parameter_arrays["tau_slow"], 1.0 - fast_share - tail_share, LAYER_FAST, False),
        (parameter_arrays["tail_tau"], tail_share, LAYER_SLOW, True),
    )

    ring_source_kinds = (SRC_HEATER, SRC_WG, SRC_JUNCTION)
    ring_observer_kinds = (OBS_RING, OBS_HEATER)

    paths = _InterimHeatPaths(
        spec=spec,
        elements=elements,
        parameter_arrays=parameter_arrays,
        lag_builder=lag_builder,
        heater_ring_dc_gain_k_per_w=heater_ring_dc_gain_k_per_w,
        mean_heater_ring_dc_gain_k_per_w=mean_heater_ring_dc_gain_k_per_w,
        optical_to_heater_gain_ratio=optical_to_heater_gain_ratio,
        heater_self_gain_ratio=heater_self_gain_ratio,
        optical_core_share=optical_core_share,
        ring_radii_um=ring_radii_um,
        neighbor_ranks=neighbor_ranks,
        ring_distances_um=ring_distances_um,
        heater_response_lags=heater_response_lags,
    )

    # visit every source and observer pair once and send it to its case.
    for source_index, source_kind in enumerate(elements.src_kind):
        source_ring = elements.src_ring[source_index]
        source_is_ring_element = source_kind in ring_source_kinds

        # pair this heat source with each enabled temperature observer.
        for observer_index, observer_kind in enumerate(elements.obs_kind):
            observer_ring = elements.obs_ring[observer_index]
            observer_is_ring_element = observer_kind in ring_observer_kinds

            # ring attachment -1 marks a free site.
            if source_ring < 0 or observer_ring < 0:
                pair_type = PAIR_SITE
            # elements attached to the same ring can share a local heat path.
            elif source_ring == observer_ring:
                pair_type = PAIR_SELF
            else:
                # distinct host rings require a cross-ring path.
                pair_type = PAIR_CROSS

            both_are_ring_elements = source_is_ring_element and observer_is_ring_element
            # build local ring lags from the fitted same-ring gain and time scales.
            if pair_type == PAIR_SELF and both_are_ring_elements:
                paths.assembly_append_same_ring_lags(observer_index, source_index, source_kind, observer_kind, source_ring)
            # build cross-ring lags from separation and neighbour rank.
            elif pair_type == PAIR_CROSS and both_are_ring_elements:
                paths.assembly_append_cross_ring_lags(
                    observer_index, source_index, source_kind, observer_kind, source_ring, observer_ring
                )
            else:
                # a site outside the ring-element model receives a distance-dependent site response.
                paths.assembly_append_site_lags(
                    observer_index,
                    source_index,
                    source_ring,
                    observer_ring,
                    source_is_ring_element,
                    observer_is_ring_element,
                    pair_type,
                )


# place the sources and observers, then choose r and tau for every heat path from the interim model.
# axes - B = simulated worlds.
def assembly_interim_heat_paths(
    spec: InterimRom,  # spec = model (mixed units) - interim thermal resistance and time-constant parameters - type InterimRom record
    layout: LayoutSites,  # layout = sites (um) - source and observer site coordinates - type LayoutSites record
    ring_count: int,  # ring_count = N (1) - number of rings - type int scalar
    source_kind_names: Sequence[str],  # source_kind_names = source_kinds (1) - source kind names to include - type sequence of strings
    observer_kind_names: Sequence[str],  # observer_kind_names = observer_kinds (1) - observer kind names to include - type sequence of strings
    scale_arrays: dict[str, Float64Array],  # scale_arrays = scales (field units) - uncertainty factors, used here only to find B - type dict of float64 ndarrays, shape (1 or B,)
    meta: dict[str, Any],  # meta = metadata (mixed units) - provenance record updated in place - type dict with string keys and metadata values
) -> tuple[
    int,  # return[0] = B (1) - number of worlds - type int scalar
    _Elements,  # return[1] = elements (mixed units) - source and observer kinds, names, coordinates, and ring attachments - type thermal element builder
    dict[str, Int64Array],  # return[2] = indices (1) - per-ring, temperature-sensor, and aggressor index maps - type dict of named int64 ndarrays, one index vector per kind with length equal to its site count
    _Lags,  # return[3] = lags (mixed units) - one entry per heat-path lag before scaling - type thermal lag builder
]:
    interim_params = validation_check_and_broadcast_interim_parameters(spec, ring_count)
    # a parameter with one column is the same for every ring. only its row count matters for B.
    params_for_world_count = {
        key: (values[:, 0] if values.shape[1] == 1 else values) for key, values in interim_params.items()
    }
    world_count = helper_infer_world_count({**scale_arrays, **params_for_world_count})
    interim_params = {
        key: np.broadcast_to(values, (world_count, ring_count)) for key, values in interim_params.items()
    }

    elements, element_indices = assembly_thermal_sources_and_observers(
        layout,
        ring_count,
        source_kind_names,
        observer_kind_names,
        spec.pd_offset_um,
        spec.temp_sensor_offset_um,
        spec.driver_offset_um,
    )
    lags = _Lags(world_count)
    assembly_append_interim_heat_path_lags(spec, elements, layout, ring_count, world_count, interim_params, lags)
    # record which assumptions were used to construct the interim thermal response.
    meta.update(
        model="interim", name=spec.name, crosstalk_dynamics=spec.crosstalk_dynamics, xt_tau_law=spec.xt_tau_law
    )

    # z*(1-f_sh) is the optical gain on the shared heater time scales, relative to the heater gain.
    shared_optical_gain_ratio = interim_params["z_ratio"] * (1.0 - interim_params["f_sh"])
    if np.any(shared_optical_gain_ratio < 1.0 - 1e-12):
        # stacklevel 3 reports the caller of assemble.
        warnings.warn("interim thermal model: z_ratio*(1 - selfheat_share) < 1, so the heater/ring residue matrix "
                      "of the heater poles is not positive semidefinite (not a passive RC network); "
                      "selfheat_share_frac = (z - 1)/z restores it", RuntimeWarning, stacklevel=3)
    return (
        world_count,
        elements,
        element_indices,
        lags,
    )
