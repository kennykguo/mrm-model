# Build heat paths from a saved finite-element response for an offline check.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from typing import Sequence
import numpy as np
import warnings
from mrm.plant.heat.constants import (
    Float64Array, Int64Array, LAYER_FAST, LAYER_SLOW, OBSERVER_KINDS, OBS_PD, OBS_TEMP, PAIR_CROSS, PAIR_SELF,
    PAIR_SITE, SOURCE_KINDS, SRC_DRIVER,
)
from mrm.plant.heat.layout import (
    LayoutSites,
)
from mrm.plant.heat.rom import (
    ThermalRom,
)
from mrm.plant.heat.scaling import (
    helper_infer_world_count,
)
from mrm.plant.heat.sites import (
    _Elements, _Lags, assembly_thermal_sources_and_observers,
)


# decide whether the fitted local heat path applies at the installed site and record any displaced site.
def _validation_matches_extracted_site_offset(
    rom: ThermalRom,  # rom = model (mixed units) - extracted thermal gains, positions and time constants - type ThermalRom
    layout: LayoutSites,  # layout = layout (um) - physical ring and site positions - type LayoutSites
    tol_um: float,  # tol_um = epsilon (um) - largest allowed displacement from the fitted site - type float scalar
    moved_site_names: set[str],  # moved_site_names = displaced (1) - site names collected for the assembly report - type set[str]
    site_name: str | None,  # site_name = site (1) - optional extracted site name - type str | None
    site_xy_um: ArrayLike,  # site_xy_um = r_site (um) - site coordinates - shape (2,) - type array-like
    ring_index: int,  # ring_index = i (1) - ring that carries the site - type int scalar
) -> (
    bool  # return = matches (1) - whether the same-ring table can use this site - type bool scalar
):
    if site_name is None or site_name not in rom.site_offsets_um:
        # keep the same-ring table when no extracted offset is available.
        return True
    ring_centre_um = layout.ring_xy_um[ring_index]
    extracted_offset_um = np.asarray(rom.site_offsets_um[site_name], float)
    # compare the site's position relative to its ring with the position used in the extraction.
    actual_offset_um = site_xy_um - ring_centre_um
    offset_error_um = np.linalg.norm(actual_offset_um - extracted_offset_um)
    # the extracted same-ring response applies only near the fitted site offset.
    if offset_error_um > tol_um:
        moved_site_names.add(site_name)
        # record the displaced site so assembly can choose another path and report it.
        return False
    return True


# estimate each thermal lag gain at the installed separation by interpolating between measured ring spacings.
# axes - K = fitted time constants, D = distance samples.
def _physics_interpolate_cross_ring_thermal_gains(
    rom: ThermalRom,  # rom = model (mixed units) - extracted thermal gains, positions and time constants - type ThermalRom
    distance_grid_um: Float64Array,  # distance_grid_um = d (um) - sampled distances - shape (D,) - type float64 ndarray
    time_constants_s: Float64Array,  # time_constants_s = tau (s) - shared lag times - shape (K,) - type float64 ndarray
    distances_outside_grid_um: list[float],  # distances_outside_grid_um = d_out (um) - requested separations outside the fitted distance grid - type list[float]
    rom_source_index: int,  # rom_source_index = s (1) - ROM source index - type int scalar
    rom_observer_index: int,  # rom_observer_index = o (1) - ROM observer index - type int scalar
    distance_um: float,  # distance_um = d (um) - distance between the actual element centres - type float scalar
) -> (
    Float64Array  # return = r (K/W) - interpolated thermal residues - shape (K,) - type float64 ndarray
):
    # an empty distance table supplies no measured cross-ring gain.
    if distance_grid_um.size == 0:
        return np.zeros_like(time_constants_s)
    # record extrapolation requests because interpolation clamps to the table endpoints.
    if distance_um < distance_grid_um[0] or distance_um > distance_grid_um[-1]:
        distances_outside_grid_um.append(distance_um)

    # each row is a distance and each column is a gain at one fixed time constant.
    # for d between grid points d0 and d1, alpha = (d-d0)/(d1-d0) and r = (1-alpha)*r0 + alpha*r1.
    # at 50 um, gains of 400 and 200 K/W at 40 and 60 um give 300 K/W for that lag.
    # np.interp holds the nearest endpoint value beyond the measured grid.
    path_residues_k_per_w = rom.cross_res[rom_source_index, rom_observer_index]
    # interpolate each lag's gain at the requested distance using its own distance column.
    return np.array([
        np.interp(distance_um, distance_grid_um, path_residues_k_per_w[:, lag_index])
        for lag_index in range(time_constants_s.size)
    ])


# in the full picture - assemble calls this once, before any simulation step, when a fitted ThermalRom is available.
# it does the same job as assembly_append_interim_heat_path_lags, but it reads the gains from tables instead of from rules.
# a ThermalRom is a compact fit to a finite-element heat solve. it has K shared time constants rom.taus_s (s).
# for a source and observer on the same ring, rom.self_res[source kind, observer kind] gives K gains (K/W), one per time constant.
# for any other pair, rom.cross_res[source kind, observer kind] gives the same K gains at each distance of rom.cross_r_um (um).
# a gain can be negative. the temperature is the sum of all K terms, so only the sum must make physical sense.
# the result goes into lag_builder, a list of lags. each nonzero gain becomes one lag with its time constant.
# append extracted lags from the same-ring table or interpolate from the distance table.
# the same-ring table applies when both sites match their extracted offsets.
# turn measured temperature responses into simulation lags for the actual separation of each source and observer.
def assembly_append_extracted_heat_path_lags(
    rom: ThermalRom,  # rom = model (mixed units) - extracted poles, thermal residues, and site metadata - type ThermalRom record
    elements: _Elements,  # elements = elements (mixed units) - source and observer instances with ring attachments and coordinates - type thermal element builder
    layout: LayoutSites,  # layout = sites (um) - source and observer site coordinates - type LayoutSites record
    world_count: int,  # world_count = B (1) - number of worlds - type int scalar
    tau_split: float,  # tau_split = tau_split (s) - boundary between fast and slow time scales - type float scalar
    lag_builder: _Lags,  # lag_builder = lags (mixed units) - lag indices, time constants, and thermal residues - type thermal lag builder
    meta: dict[str, Any],  # meta = metadata (mixed units) - provenance and validation fields - type dict with string keys and metadata values
    tol_um: float = 1.0,  # tol_um = d_tol (um) - allowed site-offset deviation from the ROM self table - type float scalar
) -> (
    None  # return = None - append fitted heat paths to the lag builder - type None
):   # assumed - 1 um, well below the site sizes and offsets (tens of um)
    time_constants_s = np.asarray(rom.taus_s, float)
    layer_codes = np.where(time_constants_s < tau_split, LAYER_FAST, LAYER_SLOW)
    distance_grid_um = np.asarray(rom.cross_r_um, float)
    source_offset_names = {SRC_DRIVER: "driver"}
    observer_offset_names = {OBS_PD: "monitor_pd", OBS_TEMP: "temp_sensor"}

    # translate the bank's kind codes to the ROM's source and observer axes.
    rom_source_indices = {
        SOURCE_KINDS.index(kind_name): index for index, kind_name in enumerate(rom.sources)
    }
    rom_observer_indices = {
        OBSERVER_KINDS.index(kind_name): index for index, kind_name in enumerate(rom.observers)
    }
    skipped_kind_names = set()
    moved_site_names = set()
    distances_outside_grid_um = []



    # select the extracted heat source row for each assembled source.
    for source_index, source_kind in enumerate(elements.src_kind):
        # a source missing from the extraction cannot supply a fitted path.
        if source_kind not in rom_source_indices:
            skipped_kind_names.add(SOURCE_KINDS[source_kind])
            # retain the missing kind for the assembly report and skip its paths.
            continue
        rom_source_index = rom_source_indices[source_kind]
        source_ring = elements.src_ring[source_index]
        source_xy_um = elements.src_xy[source_index]

        # match each temperature observer with its extracted gain column.
        for observer_index, observer_kind in enumerate(elements.obs_kind):
            # a missing observer kind has no fitted response to this source.
            if observer_kind not in rom_observer_indices:
                skipped_kind_names.add(OBSERVER_KINDS[observer_kind])
                # retain the missing kind and continue with other observers.
                continue
            rom_observer_index = rom_observer_indices[observer_kind]
            observer_ring = elements.obs_ring[observer_index]
            observer_xy_um = elements.obs_xy[observer_index]

            both_on_rings = source_ring >= 0 and observer_ring >= 0
            same_ring = both_on_rings and source_ring == observer_ring
            # choose the local table only when both sites match its fitted geometry.
            use_same_ring_table = (
                same_ring
                and _validation_matches_extracted_site_offset(
                    rom, layout, tol_um, moved_site_names, source_offset_names.get(source_kind), source_xy_um, source_ring
                )
                and _validation_matches_extracted_site_offset(
                    rom, layout, tol_um, moved_site_names, observer_offset_names.get(observer_kind), observer_xy_um, observer_ring
                )
            )
            # use the fitted local residues directly for a matching same-ring path.
            if use_same_ring_table:
                residues_k_per_w = np.asarray(rom.self_res[rom_source_index, rom_observer_index], float)
                pair_type = PAIR_SELF
            else:
                # look up the actual source-to-observer separation when the same-ring table does not apply.
                # a monitor at 50 um with a saved offset of 20 um has a 30 um mismatch.
                # for a heater at the ring centre, the lookup distance in that case is 50 um.
                site_distance_um = float(np.linalg.norm(source_xy_um - observer_xy_um))
                residues_k_per_w = _physics_interpolate_cross_ring_thermal_gains(
                    rom, distance_grid_um, time_constants_s, distances_outside_grid_um,
                    rom_source_index, rom_observer_index, site_distance_um
                )
                # use a cross-ring lag for two distinct host rings and a site lag for the remaining geometries.
                pair_type = PAIR_CROSS if both_on_rings and not same_ring else PAIR_SITE

            # each nonzero residue adds one lag. only same-ring table paths can replace their package tail.
            for lag_index, residue_k_per_w in enumerate(residues_k_per_w):
                # a zero residue adds no temperature rise at any time.
                if residue_k_per_w != 0.0:
                    lag_builder.assembly_append_heat_path_lag(
                        observer_index,
                        source_index,
                        time_constants_s[lag_index],
                        residue_k_per_w,
                        int(layer_codes[lag_index]),
                        pair_type,
                        tailable=(pair_type == PAIR_SELF),
                    )

    # report thermal element kinds absent from the extracted model.
    if skipped_kind_names:
        meta["rom_skipped_kinds"] = sorted(skipped_kind_names)
    # report offsets that prevent use of the fitted local response.
    if moved_site_names:
        moved_sites = sorted(moved_site_names)
        meta["rom_sites_off_default"] = moved_sites
        extracted_offsets_um = {name: rom.site_offsets_um[name] for name in moved_sites}
        warnings.warn(
            f"layout {moved_sites} sites are more than {tol_um} um from the ROM self-table offsets "
            f"{extracted_offsets_um} um: their same-ring pairs use the distance table cross_res "
            "at the actual site distance",
            RuntimeWarning,
            stacklevel=4,
        )
    # report distances for which the nearest tabulated response was used.
    if distances_outside_grid_um:
        example_distances_um = sorted({round(distance, 2) for distance in distances_outside_grid_um})[:6]
        warnings.warn(
            f"thermal ROM cross_r_um grid {distance_grid_um[0]}..{distance_grid_um[-1]} um does not cover distances "
            f"{example_distances_um} um; clamped to the grid ends (radially symmetric table, valid for d > 2R)",
            RuntimeWarning,
            stacklevel=4,
        )


# place the sources and observers, then read r and tau for every heat path from a saved ThermalRom.
# axes - B = simulated worlds.
def assembly_extracted_heat_paths(
    rom: ThermalRom,  # rom = model (mixed units) - extracted poles, thermal residues, and site metadata - type ThermalRom record
    layout: LayoutSites,  # layout = sites (um) - source and observer site coordinates - type LayoutSites record
    ring_count: int,  # ring_count = N (1) - number of rings - type int scalar
    source_kind_names: Sequence[str],  # source_kind_names = source_kinds (1) - source kind names to include - type sequence of strings
    observer_kind_names: Sequence[str],  # observer_kind_names = observer_kinds (1) - observer kind names to include - type sequence of strings
    driver_requested: bool,  # driver_requested = driver_requested (1) - the caller named the driver source kind explicitly - type bool scalar
    scale_arrays: dict[str, Float64Array],  # scale_arrays = scales (field units) - uncertainty factors, used here only to find B - type dict of float64 ndarrays, shape (1 or B,)
    tau_split_s: float,  # tau_split_s = tau_split (s) - boundary between fast and slow time scales - type float scalar
    meta: dict[str, Any],  # meta = metadata (mixed units) - provenance record updated in place - type dict with string keys and metadata values
) -> tuple[
    int,  # return[0] = B (1) - number of worlds - type int scalar
    _Elements,  # return[1] = elements (mixed units) - source and observer kinds, names, coordinates, and ring attachments - type thermal element builder
    dict[str, Int64Array],  # return[2] = indices (1) - per-ring, temperature-sensor, and aggressor index maps - type dict of named int64 ndarrays, one index vector per kind with length equal to its site count
    _Lags,  # return[3] = lags (mixed units) - one entry per heat-path lag before scaling - type thermal lag builder
]:
    world_count = helper_infer_world_count(scale_arrays)
    # resolve the physical locations of off-centre temperature readouts.
    for site_kind in ("monitor_pd", "temp_sensor"):
        if site_kind in observer_kind_names and site_kind in rom.observers and site_kind not in rom.site_offsets_um:
            # stacklevel 3 reports the caller of assemble.
            warnings.warn(f"thermal ROM has no site offset for {site_kind}; its sites are placed at the ring centre",
                          RuntimeWarning, stacklevel=3)

    # include drivers at explicit layout sites.
    # an explicitly requested driver may use the ROM default offset.
    # LIGHTMATTER_2026 places its drivers on a separate EIC beside the PIC.
    driver_offset_um = None
    # use extracted driver heating when both the source and its request are present.
    if "driver" in rom.sources and driver_requested:
        driver_offset_um = rom.site_offsets_um.get("driver")

    elements, element_indices = assembly_thermal_sources_and_observers(
        layout,
        ring_count,
        source_kind_names,
        observer_kind_names,
        rom.site_offsets_um.get("monitor_pd", (0.0, 0.0)),
        rom.site_offsets_um.get("temp_sensor", (0.0, 0.0)),
        driver_offset_um,
    )
    lags = _Lags(world_count)
    assembly_append_extracted_heat_path_lags(rom, elements, layout, world_count, tau_split_s, lags, meta)
    meta.update(
        model="rom",
        rom_path=rom.meta.get("path"),
        rom_sha256=rom.meta.get("sha256"),
        family=rom.meta.get("family"),
        film_nm=rom.meta.get("film_nm"),
    )
    # return the fitted lag list with its element maps and assembly metadata.
    return (
        world_count,
        elements,
        element_indices,
        lags,
    )
