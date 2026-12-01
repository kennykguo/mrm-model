# Expand the nominal line frequencies, device positions and optical plans for a bank.
from __future__ import annotations

import numpy as np

from mrm.params import relations
from mrm.params.config import Config
from mrm.params.realization.properties import (
    LayoutParams,
    RealizeError,
)
from mrm.params.units import helper_to_si

# untargeted uncertainty entries that realize() consumes by name (others are passed through in PlantParams.world)
WORLD_VARIABLES = {
    "timing.latency_scale": "multiplies every I/O latency before it is rounded to ticks (the loop-latency "
                            "uncertainty)",
}


# nominal grid frequencies (L,) in Hz and line directions.
# from the `channel_plan.lines` table when given, else `center + (k - (L - 1)/2) * spacing` for k = 0..L-1 (a grid "centered at" the centre frequency, increasing frequency with k).
def assembly_line_frequencies_hz(
    cfg: Config,  # cfg = device (mixed units) - resolved preset in its declared units - type Config
) -> tuple[
    np.ndarray,  # return[0] = frequencies (Hz) - one nominal optical frequency per line, shape equal to line count - type np.ndarray
    tuple,  # return[1] = directions (1) - transmit or receive label for each line in the same order - type tuple
]:
    lines = cfg.helper_device_value("channel_plan.lines")
    # An explicit channel table can describe unequal spacing and both propagation directions.
    if lines:
        frequencies_hz = np.array([helper_to_si("freq_thz", r["freq_thz"]) for r in lines], dtype=float)
        # Preserve the order and direction of each listed line when assigning ring wavelengths.
        return (
            frequencies_hz,
            tuple(r.get("direction", "tx") for r in lines),
        )
    L = int(cfg.helper_device_value("channel_plan.n_lines"))
    center_hz = helper_to_si("channel_plan.center_thz", cfg.helper_device_value("channel_plan.center_thz"))
    spacing_hz = helper_to_si("channel_plan.spacing_ghz", cfg.helper_device_value("channel_plan.spacing_ghz"))
    k = np.arange(L, dtype=float)
    # Subtract the midpoint index so even and odd line counts are both centered on the preset frequency.
    return (
        center_hz + (k - (L - 1) / 2.0) * spacing_hz,
        ("tx",) * L,
    )


# source_laser and pol of each line from the `channel_plan.lines` table ('' and 'te' when not given).
def _assembly_line_metadata(
    cfg: Config,  # cfg = device (mixed units) - resolved preset in its declared units - type Config
    L: int,  # L = lines (1) - number of laser lines in the channel plan - type int scalar
) -> (
    dict  # return = metadata (1) - source laser and polarization labels in line order - type dict
):
    lines = cfg.helper_device_value("channel_plan.lines") or []
    # An explicit line can identify its source laser and its transverse polarization.
    if lines:
        return {"source_laser": tuple(str(r.get("source_laser") or "") for r in lines),
                "pol": tuple(str(r.get("pol") or "te") for r in lines)}
    # A generated grid uses transverse-electric polarization with an unspecified laser name.
    return {"source_laser": ("",) * L, "pol": ("te",) * L}


# named sites (ring<i> first, then layout.sites), ring distances, bus order and ring-to-line assignment.
def _assembly_device_layout(
    cfg: Config,  # cfg = device (mixed units) - resolved preset in its declared units - type Config
    N: int,  # N = rings (1) - number of rings placed on the optical bus - type int scalar
    L: int,  # L = lines (1) - number of laser lines in the channel plan - type int scalar
) -> (
    LayoutParams  # return = layout (SI units) - site positions, distances, bus order and assigned line of each ring - type LayoutParams
):
    sites = dict(cfg.helper_device_value("layout.sites") or {})
    pitch = cfg.helper_device_value("layout.ring_pitch_um")
    names, positions_um, kinds = [], [], []
    ring_indices = []
    # Ring sites occupy the first slots in ring-index order for the thermal and optical arrays.
    for i in range(N):
        site_name = f"ring{i}"
        # An explicit physical site supplies both coordinates of this ring.
        if site_name in sites:
            r = sites[site_name]
            p = (r["x_um"], r["y_um"])
        # For an evenly spaced bank, ring index sets the displacement along the row.
        elif pitch is not None:
            # The index times the pitch gives the coordinate in micrometres.
            p = (i * float(pitch), 0.0)
        else:
            # A lone ring needs no separation, while a bank needs locations to calculate crosstalk.
            if N > 1:
                raise RealizeError("layout: give layout.ring_pitch_um or ring<i> sites for every ring")
            p = (0.0, 0.0)
        ring_indices.append(len(names))
        names.append(site_name)
        positions_um.append(p)
        kinds.append("ring")
    # Append independent sensors and heat sources after the ring sites.
    for site_name, r in sites.items():
        # A ring site already occupies its physical position in the table.
        if site_name in names:
            continue
        names.append(site_name)
        positions_um.append((r["x_um"], r["y_um"]))
        kinds.append(r.get("kind", "other"))
    # Convert both Cartesian coordinates to metres before calculating physical distances.
    xy_m = np.asarray(helper_to_si("x_um", np.asarray(positions_um, dtype=float)), dtype=float).reshape(-1, 2)   # um -> m
    ring_positions_m = xy_m[ring_indices]
    # The Euclidean separation of each ring pair sets its thermal coupling distance.
    ring_distances_m = np.sqrt(((ring_positions_m[:, None, :] - ring_positions_m[None, :, :]) ** 2).sum(-1))
    bus_order = np.asarray(cfg.helper_device_value("array.bus_order") or list(range(N)), dtype=np.int64)
    ring_to_line = np.asarray(cfg.helper_device_value("channel_plan.ring_to_line") or list(range(N)), dtype=np.int64)
    # A through-bus path must visit every physical ring exactly once.
    if sorted(bus_order.tolist()) != list(range(N)):
        raise RealizeError(f"array.bus_order must be a permutation of 0..{N - 1}")
    # Each ring reads exactly one valid laser line from the channel plan.
    if ring_to_line.shape != (N,) or np.any(ring_to_line < 0) or np.any(ring_to_line >= L):
        raise RealizeError(f"channel_plan.ring_to_line must hold {N} line indices in 0..{L - 1}")
    bus_spacing_um = cfg.helper_device_value("optical_path.ring_spacing_on_bus_um")
    # An omitted optical path spacing has no separate propagation length between rings.
    return LayoutParams(site_names=tuple(names), site_xy_m=xy_m, site_kind=tuple(kinds),
                        ring_site_index=np.asarray(ring_indices, dtype=np.int64), ring_xy_m=ring_positions_m,
                        ring_distance_m=ring_distances_m,
                        bus_order=bus_order, ring_to_line=ring_to_line,
                        ring_spacing_on_bus_m=float(helper_to_si("optical_path.ring_spacing_on_bus_um",
                            bus_spacing_um)) if bus_spacing_um else 0.0)


# the channel-plan leaves the line wavelengths come from (a derived value carries the weakest provenance of its inputs).
# channel_plan.ring_to_line is left out on purpose - it is the design convention every per-ring value is stated against (each ring is designed relative to its own line, ring.optics.resonance_offset_nm), and it only permutes the plan's wavelengths over the rings
LINE_PLAN_INPUTS = ("channel_plan.lines", "channel_plan.center_thz", "channel_plan.spacing_ghz", "channel_plan.n_lines")


# record how the line and cold-resonance wavelengths are made (`mrm params explain`, provenance).
def _assembly_wavelength_derivations(
    cfg: Config,  # cfg = device (mixed units) - resolved preset in its declared units - type Config
    ctx: relations.RelationContext,  # ctx = relations (mixed SI units) - context recording how each result follows from the supplied inputs - type relations.RelationContext
) -> (
    None  # return = None - record the sources and equations of both wavelengths for later inspection - type None
):
    # The citation chain follows the explicit frequencies when supplied, otherwise the inputs of the uniform grid.
    inputs = ("channel_plan.lines",) if cfg.helper_device_value("channel_plan.lines") else LINE_PLAN_INPUTS[1:]
    ctx.derivations["derived.optics.lambda_line_m"] = relations.Derivation(
        "derived.optics.lambda_line_m", "channel_plan", inputs,
        "lambda_line = c/f of the ring's line (channel_plan.ring_to_line); f = center + (k - (L - 1)/2) spacing, or "
        "the channel_plan.lines table",
        formula_tex=r"\lambda_L = \frac{c}{f_L},\quad f_L = f_{\mathrm{center}} + "
                    r"\left(k - \frac{N_{\mathrm{lines}} - 1}{2}\right)\Delta f_{\mathrm{ch}}"
                    r"\ \text{(or the channel\_plan.lines table)}", eq="1.7")
    ctx.derivations["derived.optics.lambda_res_cold_m"] = relations.Derivation(
        "derived.optics.lambda_res_cold_m", "channel_plan", ("derived.optics.lambda_line_m", relations.P_OFFSET),
        "lambda_res = lambda_line - resonance_offset (the cold resonance)",
        formula_tex=r"\lambda_{r0} = \lambda_L - \delta_0", eq="0.8")
