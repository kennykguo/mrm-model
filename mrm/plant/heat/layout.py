# Describe the ring and monitor positions, heater response and uncertain thermal properties.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from typing import Mapping
from typing import Sequence
from dataclasses import dataclass
import numpy as np
from mrm.plant.heat.constants import (
    DEFAULT_TAU_SPLIT_S, Float64Array, Int64Array, RealValue, XT_TABLE_D_UM, XT_TABLE_TAU_S,
)


# section 4 - layout and model records
# LayoutSites says where each source and observer is.
# ThermalScales says how one simulated chip differs from the nominal model.
# InterimRom gives the heat-path gains and times used when no ThermalRom is fitted.

# site coordinates as an (n, 2) array in um (a single (2,) point becomes one row).
# axes - N = sites.
def validation_site_coordinates_um(
    coordinates_um: ArrayLike,  # coordinates_um = r (um) - site coordinates - type array-like, shape (2,) or (N, 2)
    expected_site_count: int | None = None,  # expected_site_count = N (1) - optional required coordinate count - type int or None
    name: str = "xy",  # name = name (1) - element name or diagnostic parameter label - type str
) -> (
    Float64Array  # return = r_sites (um) - validated site coordinates - type float64 ndarray, shape (N, 2)
):
    coordinates = np.asarray(coordinates_um, dtype=np.float64)
    # a single coordinate pair represents one site.
    if coordinates.ndim == 1 and coordinates.shape[0] == 2:
        coordinates = coordinates[None, :]
    # each site needs two planar coordinates.
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"{name} must be (n, 2) in um, got shape {coordinates.shape}")
    # downstream layout arrays require one coordinate pair per declared site.
    if expected_site_count is not None and coordinates.shape[0] != expected_site_count:
        raise ValueError(f"{name} must have {expected_site_count} rows, got {coordinates.shape[0]}")
    return coordinates


# read a ring index from the site field or trailing digits.
def _helper_resolve_site_ring_index(
    name: str,  # name = name (1) - element name or diagnostic parameter label - type str
    spec: Mapping[str, Any],  # spec = site (mixed units) - site record with an optional ring field - type mapping
) -> (
    int | None  # return = k (1) - ring index from the field or trailing digits - type int or None
):
    # an explicit ring assignment takes precedence over the name suffix.
    if "ring" in spec and spec["ring"] is not None:
        return int(spec["ring"])
    digits = ""
    # read trailing digits from the end of the site name as its ring index.
    for character in reversed(str(name)):
        # retain digits until the numeric suffix ends.
        if character.isdigit():
            # prepend the digit because the suffix is read from right to left.
            digits = character + digits
        else:
            # the first nondigit terminates the ring index.
            break
    # return the extracted ring index or leave the site unattached if its name has no numeric suffix.
    return int(digits) if digits else None


# hold the bank's thermal site coordinates in um.
# ring_xy_um has shape (N, 2) and gives ring centres.
# pd_xy_um has shape (N, 2).
# None or a NaN row uses the model's default PD offset.
# driver_xy_um has shape (N, 2).
# None means no driver sources.
# a NaN row omits that ring's driver.
# temp_sensor_xy_um has shape (T, 2).
# temp_sensor_ring attaches each sensor to a ring, or -1 for a free site.
# aggressor_xy_um has shape (A, 2).
# names identify sensor and aggressor sites.
@dataclass(frozen=True, eq=False)
class LayoutSites:
    ring_xy_um: Float64Array
    pd_xy_um: Float64Array | None = None
    driver_xy_um: Float64Array | None = None
    temp_sensor_xy_um: Float64Array | None = None
    temp_sensor_ring: Int64Array | None = None
    temp_sensor_names: tuple[str, ...] = ()
    aggressor_xy_um: Float64Array | None = None
    aggressor_names: tuple[str, ...] = ()

    # validate the record shape and physical indexing.
    def __post_init__(
        self: LayoutSites,  # self = self (mixed units) - physical positions and ring assignments of heat sources and readouts - type LayoutSites record
    ) -> (
        None  # return = None - validate and normalize the record - type None
    ):
        # the record is frozen, so object.__setattr__ stores each validated field.
        ring_count = validation_site_coordinates_um(self.ring_xy_um, name="ring_xy_um").shape[0]
        object.__setattr__(self, "ring_xy_um", validation_site_coordinates_um(self.ring_xy_um, name="ring_xy_um"))

        # monitors and drivers have one row per ring when present.
        for field_name in ("pd_xy_um", "driver_xy_um"):
            coordinates_um = getattr(self, field_name)
            # validate coordinates only for site families supplied by this layout.
            if coordinates_um is not None:
                object.__setattr__(
                    self, field_name, validation_site_coordinates_um(coordinates_um, ring_count, field_name)
                )

        # each sensor gets a ring attachment (-1 for a free site) and a name.
        if self.temp_sensor_xy_um is not None:
            sensor_xy_um = validation_site_coordinates_um(self.temp_sensor_xy_um, name="temp_sensor_xy_um")
            object.__setattr__(self, "temp_sensor_xy_um", sensor_xy_um)
            sensor_count = sensor_xy_um.shape[0]
            # sensors without a ring assignment use the free-site convention.
            if self.temp_sensor_ring is None:
                sensor_rings = np.full(sensor_count, -1, np.int64)
            else:
                # normalize explicit sensor assignments to one ring index per sensor.
                sensor_rings = np.asarray(self.temp_sensor_ring, np.int64).reshape(-1)
            # each sensor must map to a physical ring or the free-site sentinel.
            if sensor_rings.shape[0] != sensor_count or np.any(sensor_rings >= ring_count) or np.any(sensor_rings < -1):
                raise ValueError("temp_sensor_ring must have one entry per sensor, each -1 or a ring index")
            object.__setattr__(self, "temp_sensor_ring", sensor_rings)
            # supply stable names for temperature sensors that lack explicit names.
            names = tuple(self.temp_sensor_names) or tuple(f"ts{i}" for i in range(sensor_count))
            object.__setattr__(self, "temp_sensor_names", names)

        # each aggressor gets a name.
        if self.aggressor_xy_um is not None:
            aggressor_xy_um = validation_site_coordinates_um(self.aggressor_xy_um, name="aggressor_xy_um")
            object.__setattr__(self, "aggressor_xy_um", aggressor_xy_um)
            names = tuple(self.aggressor_names) or tuple(f"aggressor{i}" for i in range(aggressor_xy_um.shape[0]))
            object.__setattr__(self, "aggressor_names", names)

    # number of rings N.
    @property
    def helper_ring_count(
        self: LayoutSites,  # self = self (mixed units) - physical positions and ring assignments of heat sources and readouts - type LayoutSites record
    ) -> (
        int  # return = N (1) - number of rings - type int scalar
    ):
        return self.ring_xy_um.shape[0]

    # a straight bank - ring i at i * pitch_um along x (axis 0) or y (axis 1).
    # axes - N = physical rings, T = temperature sensors, A = external heat sources.
    @staticmethod
    def assembly_straight_ring_layout(
        n_rings: int,  # n_rings = N (1) - number of rings - type int scalar
        pitch_um: float,  # pitch_um = d_pitch (um) - ring centre spacing - type float scalar
        *,
        axis: int = 0,  # axis = axis (1) - coordinate axis of the straight ring bank - type int scalar
        aggressor_xy_um: ArrayLike | None = None,  # aggressor_xy_um = r_aggressor (um) - aggressor coordinates - type array-like, shape (A, 2), or None
        temp_sensor_xy_um: ArrayLike | None = None,  # temp_sensor_xy_um = r_sensor (um) - temperature-sensor coordinates - type array-like, shape (T, 2), or None
        temp_sensor_ring: ArrayLike | None = None,  # temp_sensor_ring = k_sensor (1) - attached ring indices, with -1 for free sites - type integer array-like, shape (T,), or None
        temp_sensor_names: Sequence[str] = (),  # temp_sensor_names = sensor_names (1) - temperature-sensor names - type sequence of strings
        aggressor_names: Sequence[str] = (),  # aggressor_names = aggressor_names (1) - aggressor names - type sequence of strings
        pd_xy_um: ArrayLike | None = None,  # pd_xy_um = r_PD (um) - monitor-photodiode coordinates - type array-like, shape (N, 2), or None
        driver_xy_um: ArrayLike | None = None,  # driver_xy_um = r_driver (um) - driver coordinates - type array-like, shape (N, 2), or None
    ) -> (
        LayoutSites  # return = sites (um) - straight ring bank and supplied site coordinates - type LayoutSites record
    ):
        ring_xy_um = np.zeros((int(n_rings), 2))
        # successive centres lie one pitch apart along the chosen axis.
        ring_xy_um[:, axis] = np.arange(int(n_rings)) * float(pitch_um)
        return LayoutSites(
            ring_xy_um=ring_xy_um,
            pd_xy_um=pd_xy_um,
            driver_xy_um=driver_xy_um,
            temp_sensor_xy_um=temp_sensor_xy_um,
            temp_sensor_ring=temp_sensor_ring,
            temp_sensor_names=tuple(temp_sensor_names),
            aggressor_xy_um=aggressor_xy_um,
            aggressor_names=tuple(aggressor_names),
        )

    # construct ring and auxiliary-site coordinates from named layout records.
    # each site supplies coordinates in um, a kind, and an optional ring attachment.
    # infer ring indices from explicit fields or trailing digits where the site kind permits it.
    # place missing rings on a line using ring_pitch_um.
    # a driver without a ring index is shared by the rings.
    # a heater site without an explicit ring field is an aggressor.
    # referenced temperature-sensor sites are included only once.
    # sensor attachments select a ring, the bank centroid, or the assumed die location.
    # locate each source and temperature sensor in the same coordinate system as the ring centres.
    @staticmethod
    def assembly_layout_from_sites(
        sites: Mapping[str, Mapping[str, Any]] | None,  # sites = sites (mixed units) - named site records with x_um, y_um, kind, and optional ring - type mapping or None
        n_rings: int,  # n_rings = N (1) - number of rings - type int scalar
        ring_pitch_um: float | None = None,  # ring_pitch_um = d_pitch (um) - optional spacing for missing ring sites - type float or None
        temp_sensors: Sequence[Mapping[str, Any]] | None = None,  # temp_sensors = sensors (mixed units) - sensor site or attachment records - type sequence of mappings or None
    ) -> (
        LayoutSites  # return = sites (um) - parsed ring, driver, sensor, photodiode, and aggressor positions - type LayoutSites record
    ):
        sites = dict(sites or {})
        # a sensor record can point at a named site. such a site is added once, in step 3.
        referenced_site_names = {str(spec["site"]) for spec in (temp_sensors or ()) if spec.get("site")}
        # a NaN row means that no site was given for that ring.
        ring_xy_um = np.full((n_rings, 2), np.nan)
        monitor_xy_um = np.full((n_rings, 2), np.nan)
        driver_xy_um = np.full((n_rings, 2), np.nan)
        shared_driver_xy_um = None
        aggressor_xy_um, aggressor_names = [], []
        sensor_xy_um, sensor_rings, sensor_names = [], [], []


        # step 1 - route each named site to its list by kind.
        for name, spec in sites.items():
            kind = spec.get("kind", "other")
            position_um = (float(spec["x_um"]), float(spec["y_um"]))
            ring_index = _helper_resolve_site_ring_index(name, spec)
            # ring sites set the reference centres for all ring-relative distances.
            if kind == "ring":
                # a centre needs an index in the model's physical ring range.
                if ring_index is None or not 0 <= ring_index < n_rings:
                    raise ValueError(f"ring site {name!r} needs a ring index 0..{n_rings - 1}")
                ring_xy_um[ring_index] = position_um
            # each monitor belongs to the ring from which it receives light.
            elif kind == "monitor_pd":
                # the ring index selects the monitor coordinate row.
                if ring_index is None or not 0 <= ring_index < n_rings:
                    raise ValueError(f"monitor_pd site {name!r} needs a ring index")
                monitor_xy_um[ring_index] = position_um
            elif kind == "driver":
                # a driver without a ring index is shared by the rings.
                if ring_index is None:
                    shared_driver_xy_um = position_um
                # store the driver position with its assigned ring.
                elif 0 <= ring_index < n_rings:
                    driver_xy_um[ring_index] = position_um
            # a free heater or aggressor introduces an independent heat source.
            elif kind == "aggressor" or (kind == "heater" and (ring_index is None or "ring" not in spec)):
                aggressor_xy_um.append(position_um)
                aggressor_names.append(str(name))
            # keep unreferenced temperature sites as standalone observers.
            elif kind == "temp_sensor" and str(name) not in referenced_site_names:
                sensor_xy_um.append(position_um)
                sensor_rings.append(-1)
                sensor_names.append(str(name))

        # step 2 - fill the positions that no site gave.
        # missing rings go on a line along x at their index times the pitch.
        ring_is_missing = np.isnan(ring_xy_um[:, 0])
        # reconstruct missing ring centres only when the layout supplies enough geometry.
        if np.any(ring_is_missing):
            # multiple centres need a pitch to determine their relative displacement.
            if ring_pitch_um is None and n_rings > 1:
                raise ValueError(f"layout has no site for rings {np.flatnonzero(ring_is_missing).tolist()} and no "
                                 "layout.ring_pitch_um")
            # one unplaced ring can sit at the origin. multiple rings use the supplied pitch.
            pitch_um = 0.0 if ring_pitch_um is None else float(ring_pitch_um)
            # place each missing centre at its physical ring index times the nominal pitch.
            ring_xy_um[ring_is_missing, 0] = np.flatnonzero(ring_is_missing) * pitch_um
            ring_xy_um[ring_is_missing, 1] = 0.0
        # a shared driver location can supply otherwise missing per-ring driver coordinates.
        if shared_driver_xy_um is not None:
            driver_xy_um[np.isnan(driver_xy_um[:, 0])] = shared_driver_xy_um

        # step 3 - place each requested temperature sensor.
        bank_centroid_um = ring_xy_um.mean(axis=0)
        # resolve each declared temperature sensor to a physical measurement position.
        for sensor_index, spec in enumerate(temp_sensors or ()):
            name = str(spec.get("name", f"ts{sensor_index}"))
            # a named site supplies the sensor's coordinates directly.
            if spec.get("site"):
                site = sites[spec["site"]]
                sensor_xy_um.append((float(site["x_um"]), float(site["y_um"])))
                sensor_rings.append(-1)
            else:
                # without a named site, resolve the sensor's attachment relative to the die or a ring.
                attachment = str(spec.get("attach", "die"))
                # a ring attachment ties the sensor to a specific local ring.
                if attachment.startswith("ring_"):
                    ring_index = int(attachment.split("_", 1)[1])
                    sensor_xy_um.append(tuple(ring_xy_um[ring_index]))
                    sensor_rings.append(ring_index)
                # a bank attachment measures a site shared across the layout.
                elif attachment == "bank":
                    sensor_xy_um.append(tuple(bank_centroid_um))
                    sensor_rings.append(-1)
                else:   # die - assumed 1 mm from the bank centroid
                    sensor_xy_um.append((bank_centroid_um[0], bank_centroid_um[1] + 1000.0))
                    sensor_rings.append(-1)
            sensor_names.append(name)

        # step 4 - build the record. an empty table becomes None.
        # NaN rows - PD at the model's default offset, no driver for that ring
        has_monitor_site = not np.all(np.isnan(monitor_xy_um[:, 0]))
        has_driver_site = not np.all(np.isnan(driver_xy_um[:, 0]))
        # collect the resolved positions and use absent values for site families with no installed elements.
        return LayoutSites(
            ring_xy_um=ring_xy_um,
            pd_xy_um=monitor_xy_um if has_monitor_site else None,
            driver_xy_um=driver_xy_um if has_driver_site else None,
            temp_sensor_xy_um=np.array(sensor_xy_um, float).reshape(-1, 2) if sensor_xy_um else None,
            temp_sensor_ring=np.array(sensor_rings, np.int64) if sensor_xy_um else None,
            temp_sensor_names=tuple(sensor_names),
            aggressor_xy_um=np.array(aggressor_xy_um, float).reshape(-1, 2) if aggressor_xy_um else None,
            aggressor_names=tuple(aggressor_names),
        )

    # established method names and Python hooks share the same descriptors.


# describe thermal uncertainty per world with scalar or (B,) factors.
# dc_scale multiplies residues.
# it is a scalar factor or a mapping with '*', '<source>-><observer>', '<source>->*', and '*-><observer>' keys.
# all matching factors multiply.
# ROM calibration uses rom_dc_scale=efficiency/(Z_FEM*dlambda_dT).
# time_scale_fast and time_scale_slow multiply time constants once per die, not once per ring.
# fast means tau<tau_split_s for ROM poles, or an interim self pole.
# slow means die/package/crosstalk.
# mixed-sign ROM pairs spanning both layers use one blended factor to preserve cancellation.
# see _whole_pair_time_scales.
# positive interim residues keep separate layer factors.
# scaling_hypothesis accepts a name, (B,) names, or codes in SCALING_HYPOTHESES order.
# 'resistance' scales tau with dc_scale because tau=RC.
# 'capacitance' and 'independent' leave the residue and time factors independent.
# let sigma be the matching DC scale and x the cross-ring coupling scale.
# cross-ring residues obey r_new=sigma*x*r.
# time constants obey tau_new=layer_factor*tau*(sigma if resistance else 1).
# crosstalk_scale never changes tau.
# it describes uncertain coupling magnitude rather than one RC resistance.
# lightmatter_2026_eight_ring_transmitter spans 1–5.2% nearest-neighbour coupling with a 10% corner.
# cross-path time has its own distance law and slow time factor.
# see the thermal notes, section 2.4.
# package_tail_share_frac assigns part of an eligible path's steady temperature rise to the slow package lag.
# package_tail_tau_s sets how fast that contribution develops.
# the uncertainty intervals are 1–10 ms and 2–10%.
# None retains the model's own tail or no ROM tail.
# a supplied tail time is absolute.
# do not multiply it by the slow factor or resistance factor.
# InterimRom.tail_tau_s is a family value and does receive time_scale_slow.
# transport_delay_s stores heat-transport delay, with an uncertainty interval of 0–2 us.
# the heater FIFO applies it in whole ticks.
# thermal kernels do not apply the delay again.
@dataclass(frozen=True, eq=False)
class ThermalScales:
    dc_scale: Any = 1.0
    time_scale_fast: Any = 1.0
    time_scale_slow: Any = 1.0
    scaling_hypothesis: Any = "resistance"
    crosstalk_scale: Any = 1.0
    package_tail_tau_s: Any = None
    package_tail_share_frac: Any = None
    tau_split_s: float = DEFAULT_TAU_SPLIT_S
    transport_delay_s: Any = 0.0


# describe interim heat paths until the heater family has a FEM ROM.
# field names follow ring.thermal.* in mrm.params.schema and use SI units.
# fields accept scalars or (B,) arrays.
# z_heater_ring_k_per_w also accepts (B, N).
# let Z0=z_heater_ring_k_per_w and S_H be the normalized heater-to-ring shape.
# S_H(s) = f_F/(1+s*tau_F) + (1-f_F-f_T)/(1+s*tau_S) + f_T/(1+s*tau_T)
# Z_RH(s) = Z0*S_H(s)
# Z_RR(s) = z*Z0*[f_sh/(1+s*tau_sh) + (1-f_sh)*S_H(s)]
# Z_HH(s) = Z0*[S_H(s) + (h-1)/(1+s*tau_hn)]
# Z_RH = Z_HR
# f_F is share_fast_frac.
# f_T is tail_share_frac.
# tau_F, tau_S, and tau_T are tau_fast_s, tau_slow_s, and tail_tau_s.
# z is z_ratio_opt_heater.
# f_sh and tau_sh are selfheat_share_frac and selfheat_tau_s.
# h and tau_hn are heater_self_ratio and heater_node_tau_s.
# reciprocity makes heater-to-ring equal to waveguide-absorption-to-heater.
# junction heat uses the waveguide residues.
# f_sh defaults to (z-1)/z.
# this is the largest share that keeps each pole's heater/ring 2x2 residue matrix positive semidefinite, as required for a passive RC network.
# ring-to-ring coupling is dlambda_victim/dlambda_heated.
# xt_nearest_frac sets nearest neighbours.
# xt_next_frac optionally sets second neighbours.
# xt_floor_frac sets the rest.
# each cross path uses crosstalk_tau_s, or S_H when crosstalk_dynamics='self'.
# PDs, drivers, sensors, and aggressors use site_fraction and the same crosstalk time law.
# site_fraction uses centre distance.
# crosstalk_tau_s uses source-to-victim distance - centre distance minus both ring-element radii.
# point sites have zero radius.
# site_floor_frac sets the site-law floor.
# thermal notes means docs/research/04_THERMAL_AND_CONTROL.md.
# uncertainty means preset intervals.
# z_heater_ring_k_per_w = 6.1e3 K/W - derived under H_solver using the mode-solver dlambda/dT.
# realize passes heater efficiency divided by dlambda/dT.
# z_ratio_opt_heater = 1.5 - assumed midpoint of 1–2.
# reciprocity requires >=1 for an external heater.
# tau_fast_s = 3.2e-6 and tau_slow_s = 13.0e-6 - inferred from [CO22-TCPMT] Table I's 3.18/13.01 us fit.
# see thermal notes, row T2.
# share_fast_frac = 0.4085 = 0.43*(1-0.05) includes the tail share.
# tail_tau_s = 4e-3 and tail_share_frac = 0.05 - assumed inside 1–10 ms and 2–10% intervals. [CO22-TCPMT] reports a circuit-level 4 ms response.
# selfheat_tau_s = 0.5e-6 - de Cea 2019, about 0.5 us.
# compact-model notes, section 6.3.
# the literature band is 0.27–1.6 us, section 9.1.
# heater_self_ratio = 1.5 and heater_node_tau_s = 1e-6 - assumed.
# only R_th,H>=R_th is known.
# xt_nearest_frac = 0.03 and xt_floor_frac = 0.015 - inferred from thermal notes, rows X1–X5, section 2.5.
# xt_tau_ref_s = 4.1e-3 at xt_dist_ref_um = 60, with xt_tau_min_s = 1e-4 - near-field d^2 law.
# see [CO22-TCPMT] equation 4 and thermal notes, row X2, section 2.4.
# xt_tau_far_s = None - interpolate the printed X2 table.
# xt_far_um = 100 ends the near field.
# site_ref_um = 60 - assumed site law anchored at the paper's first-neighbour distance.
# site_floor_frac = None - use xt_floor_frac.
# imec measured 1.3–2.6% at 100–300 um, nearly constant beyond 200 um.
# this is a die/package term.
# the FEM's TEC-held package gives only 0.09% at 1 mm.
# ring_radius_um = 7.5 - about 15 um diameter in Kumar, OFC 2026 [LM26-S] slide 7, and Bunandar, Hot Chips 2025 [HC] slides 15–16.
# the FEM uses it too.
# accept scalar, (B,), or (B, N).
# realize passes each ring's r_ref from relation R3.
# pd_offset_um = (0, 25) and temp_sensor_offset_um = (40, 0) - assumed, matching FEM ThermalConfig.
# driver_offset_um = None - no default driver source.
# LIGHTMATTER_2026 uses a separate EIC beside the PIC.
# the FEM monolithic-driver offset is (0, -30).
@dataclass(frozen=True, eq=False)
class InterimRom:
    z_heater_ring_k_per_w: Any = 6.1e3
    z_ratio_opt_heater: Any = 1.5
    tau_fast_s: Any = 3.2e-6
    share_fast_frac: Any = 0.4085
    tau_slow_s: Any = 13.0e-6
    tail_tau_s: Any = 4.0e-3
    tail_share_frac: Any = 0.05
    selfheat_tau_s: Any = 0.5e-6
    selfheat_share_frac: Any = None
    heater_self_ratio: Any = 1.5
    heater_node_tau_s: Any = 1.0e-6
    xt_nearest_frac: Any = 0.03
    xt_floor_frac: Any = 0.015
    xt_next_frac: Any = None
    xt_tau_ref_s: Any = 4.1e-3
    xt_dist_ref_um: ArrayLike = 60.0
    xt_tau_min_s: Any = 1.0e-4
    xt_tau_far_s: Any = None
    xt_far_um: ArrayLike = 100.0
    xt_tau_law: str = "capped"
    crosstalk_dynamics: str = "imec"
    site_ref_um: ArrayLike = 60.0
    site_max_frac: ArrayLike = 1.0
    site_floor_frac: Any = None
    ring_radius_um: Any = 7.5
    pd_offset_um: tuple[float, float] = (0.0, 25.0)
    temp_sensor_offset_um: tuple[float, float] = (40.0, 0.0)
    driver_offset_um: tuple | None = None
    name: str = "interim_three_pole"

    # construct the unverified textbook thermal corner.
    # use 10 us and 300 us self-path terms with no package tail.
    # set nearest and next-nearest coupling to 10 percent and 3 percent.
    # the default interim model uses the separate literature-based parameters.
    @staticmethod
    def assembly_textbook_thermal_corner(
        **kw: Any,  # kw = overrides (field units) - InterimRom field overrides - type keyword values with InterimRom field types
    ) -> (
        InterimRom  # return = model (mixed units) - interim parameters for the textbook corner - type InterimRom record
    ):
        base = dict(tau_fast_s=10e-6, share_fast_frac=0.75, tau_slow_s=300e-6, tail_share_frac=0.0,
                    xt_nearest_frac=0.10, xt_next_frac=0.03, xt_floor_frac=0.0, crosstalk_dynamics="self",
                    name="interim_textbook_corner")
        base.update(kw)
        return InterimRom(**base)

    # established method names and Python hooks share the same descriptors.


# section 5 - distance laws
# two separate rules estimate a heat path between separated sites.
# the first gives its warmup time. the second gives its settled gain as a fraction of the heater-to-ring gain.

# in the full picture - assembly needs a warmup time tau (s) for a heat path between two separated places.
# an example is a heater on one ring that warms a neighbouring ring.
# heat takes longer to arrive over a longer distance. this function estimates that time from the gap d (um).
# it sets only how fast the far temperature rises. other rules set how far it rises.
# near the source, diffusion time grows with distance squared - tau_near = tau_ref*(d/d_ref)^2.
# by default that is 4.1 ms at 60 um, so 30 um gives about 1.0 ms.
# farther away, measured warmup times grow much more slowly, so tau_far comes from a measured table or a supplied value.
# tau_min keeps the estimate above zero when the gap is very small.
# calculate a crosstalk time constant from source-to-victim distance.
# the interim model subtracts the source and observer radii from centre spacing.
# the near-field law is max(tau_min,tau_ref*(d/d_ref)^2).
# the capped law takes the smaller near-field and far-field times, then applies tau_min.
# the literal law switches at far_um and can be nonmonotone.
# tau_far_s=None uses the measured distance table.
def physics_crosstalk_time_constant_s(
    d_um: ArrayLike,  # d_um = d (um) - source-to-victim distance or site centre distance - type array-like, broadcast input shape
    tau_ref_s: ArrayLike = 4.1e-3,  # tau_ref_s = tau_ref (s) - reference or minimum crosstalk time constant - type array-like, broadcast input shape
    dist_ref_um: ArrayLike = 60.0,  # dist_ref_um = d_ref (um) - reference distance for the diffusion law in each device - type array-like, broadcast input shape
    tau_min_s: ArrayLike = 1.0e-4,  # tau_min_s = tau_min (s) - reference or minimum crosstalk time constant - type array-like, broadcast input shape
    tau_far_s: ArrayLike | None = None,  # tau_far_s = tau_far (s) - optional far-field time constant, or the extracted distance table - type array-like or None, broadcast with gap and near-field times
    far_um: ArrayLike = 100.0,  # far_um = d_far (um) - near-field cutoff for the literal distance law in each device - type array-like, broadcast input shape
    law: str = "capped",  # law = law (1) - capped or literal distance law - type str
) -> (
    RealValue  # return = tau_cross (s) - crosstalk time constant at each distance - type real scalar or float64 ndarray, shape broadcast input shape
):
    # d is the source-to-observer separation in micrometres.
    d = np.asarray(d_um, dtype=np.float64)
    # the near-field diffusion law makes twice the reference gap take four times as long, before the limits apply.
    near = np.maximum(np.asarray(tau_min_s, float), np.asarray(tau_ref_s, float) * (d / np.asarray(dist_ref_um, dtype=np.float64)) ** 2)
    # use the measured distance table when a far-field time is unspecified.
    if tau_far_s is None:
        # interpolate the measured rise time between the two nearest tabulated separations.
        far = np.interp(d, XT_TABLE_D_UM, XT_TABLE_TAU_S)
    else:
        # a supplied far-field time replaces the distance-table estimate.
        far = np.broadcast_to(np.asarray(tau_far_s, float), np.broadcast(d, np.asarray(tau_far_s, float)).shape)
    # the literal law switches at d_far. the capped law limits the near-field time to the far-field value.
    if law == "literal":
        return np.where(d <= np.asarray(far_um, dtype=np.float64), near, far)
    # the capped and literal models are the supported distance laws.
    if law != "capped":
        raise ValueError(f"crosstalk tau law must be 'capped' or 'literal', got {law!r}")
    # cap the near-field diffusion time at the far-field value and enforce the minimum rise time.
    return np.maximum(np.minimum(near, far), np.asarray(tau_min_s, float))


# in the full picture - assembly needs the settled gain of a heat path that involves a monitor photodiode, driver, sensor, or aggressor.
# settled gain means the final temperature rise per watt (K/W) after the warmup has finished.
# this function gives that gain as a fraction c (1) of Z0, the gain from a heater to its own ring (K/W).
# the caller multiplies - gain of the path = c*Z0.
# c falls as 1/d with centre distance d (um). a floor and a cap bound it.
# example with the defaults - at 180 um, 0.03*60/180 = 0.01, and the floor raises it to 0.015.
# with Z0 = 6100 K/W and 1 mW of heat, that path settles at 0.015*6100*0.001 = 0.09 K.
# estimate a site-path DC gain relative to the heater-to-ring gain.
# c(d)=clip(nearest_frac*ref_um/d,floor_frac,max_frac).
# use centre distance for this assumed law.
# the nonzero floor represents the long-range die or package term.
def physics_site_coupling_fraction(
    d_um: ArrayLike,  # d_um = d (um) - source-to-victim distance or site centre distance - type array-like, broadcast input shape
    nearest_frac: ArrayLike = 0.03,  # nearest_frac = c_nearest (1) - coupling fraction at the reference distance - type array-like, broadcast input shape
    floor_frac: ArrayLike = 0.015,  # floor_frac = c_floor (1) - minimum site coupling fraction - type array-like, broadcast input shape
    ref_um: ArrayLike = 60.0,  # ref_um = d_ref (um) - reference distance for site coupling in each device - type array-like, broadcast input shape
    max_frac: ArrayLike = 1.0,  # max_frac = c_max (1) - maximum site coupling fraction in each device - type array-like, broadcast input shape
) -> (
    RealValue  # return = c_site (1) - site coupling relative to heater-to-ring DC gain - type real scalar or float64 ndarray, shape broadcast input shape
):
    # use a small positive distance at contact so the inverse-distance gain stays defined.
    # d is the separation in micrometres with a positive floor for the inverse-distance law.
    d = np.maximum(np.asarray(d_um, dtype=np.float64), 1e-6)
    # double the centre distance to halve the raw coupling. the floor and cap limit that trend.
    # c is the estimated cross-site gain fraction before applying the fitted limits.
    c = np.asarray(nearest_frac, float) * np.asarray(ref_um, dtype=np.float64) / d
    # clip the inverse-distance estimate to the allowed coupling fractions.
    return np.clip(c, np.asarray(floor_frac, float), np.asarray(max_frac, dtype=np.float64))
