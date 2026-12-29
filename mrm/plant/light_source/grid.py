# Build line grids and map optical carriers to directions and source modules.
from __future__ import annotations

from mrm.units import C0
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from dataclasses import dataclass
import numpy as np
from mrm.plant.light_source.constants import (
    DIRECTIONS, DIR_RX, DIR_TX, LIGHTMATTER_2026_CENTER_M, LIGHTMATTER_2026_LINES_PER_DIRECTION, LIGHTMATTER_2026_OFFSET_HZ, LIGHTMATTER_2026_SPACING_HZ,
    L20_LAMBDAS_M, POLS,
)


# line table
# hold one row per laser line in the table's declared order.
# freq_hz holds nominal optical frequency in Hz.
# direction uses DIR_TX or DIR_RX.
# source_laser indexes laser_names.
# pol uses POL_TE or POL_TM.
# each array has L entries.
# realized centered grids use increasing frequency order.
@dataclass(frozen=True)
class LineTable:
    freq_hz: np.ndarray
    direction: np.ndarray
    source_laser: np.ndarray
    pol: np.ndarray
    laser_names: tuple = ("laser0",)

    # check that each emitted line has one valid frequency, module, polarization and direction.
    def __post_init__(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        None  # return = None - normalize the field arrays and reject incompatible line metadata - type None
    ):
        f = np.asarray(self.freq_hz, dtype=np.float64).reshape(-1)
        L = f.size
        # each metadata column must index the same lines in the same order.
        for name in ("direction", "source_laser", "pol"):
            a = np.asarray(getattr(self, name), dtype=np.int64).reshape(-1)
            # a missing entry would silently assign the wrong metadata to a line.
            if a.size != L:
                raise ValueError(f"LineTable.{name} has {a.size} entries for {L} lines")
            object.__setattr__(self, name, a)
        object.__setattr__(self, "freq_hz", f)
        # a physical wavelength requires a nonempty list of positive finite frequencies.
        if L < 1 or not np.all(np.isfinite(f) & (f > 0)):
            raise ValueError("LineTable needs at least one positive finite frequency")
        # direction and polarization each have exactly two encoded states.
        if np.any((self.direction < 0) | (self.direction > 1)) or np.any((self.pol < 0) | (self.pol > 1)):
            raise ValueError("direction and pol codes must be 0 or 1")
        # every line must reference a laser present in this table.
        if np.any(self.source_laser < 0) or np.any(self.source_laser >= len(self.laser_names)):
            raise ValueError("source_laser indexes outside laser_names")
        object.__setattr__(self, "laser_names", tuple(str(x) for x in self.laser_names))


    # Number of lines L.
    @property
    def helper_line_count(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        int  # return = L (1) - number of optical carrier lines - type int scalar
    ):
        # one carrier frequency identifies one optical line.
        return int(self.freq_hz.size)


    # Number of laser modules M (sources of the lines).
    @property
    def helper_source_module_count(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        int  # return = R (1) - number of source modules - type int scalar
    ):
        # module names count the independent sources of common drift.
        return len(self.laser_names)


    # nominal wavelength of every line, m.
    # axes - L = laser lines.
    @property
    def physics_vacuum_wavelengths(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        NDArray[np.float64]  # return = lambda (m) - vacuum wavelength of each carrier - type float64 ndarray, shape (L,)
    ):
        # divide the vacuum speed of light by frequency to obtain vacuum wavelength.
        return C0 / self.freq_hz


    # return one direction's lines, preserving their order and renumbering the used laser modules.
    def helper_select_direction(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
        direction: str,  # direction = dir (1) - requested propagation direction - type str scalar
    ) -> (
        LineTable  # return = grid (mixed units) - ordered optical carriers, directions, polarization and source identity - type LineTable
    ):
        direction_mask = self.direction == DIRECTIONS[direction]
        used_modules = sorted(set(self.source_laser[direction_mask].tolist()))
        module_indices = {old: i for i, old in enumerate(used_modules)}
        return LineTable(self.freq_hz[direction_mask], self.direction[direction_mask],
            np.array([module_indices[s] for s in self.source_laser[direction_mask]]),
                         self.pol[direction_mask], tuple(self.laser_names[i] for i in used_modules))


    # Rows as the schema's channel_plan.lines records {freq_thz, direction, source_laser, pol}.
    def packing_channel_plan_records(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        list[dict]  # return = records (mixed units) - channel-plan records with frequencies in terahertz - type list[dict]
    ):
        inv_d = {v: k for k, v in DIRECTIONS.items()}
        inv_p = {v: k for k, v in POLS.items()}
        # convert internal hertz to terahertz and integer labels to their schema names.
        return [dict(freq_thz=float(f) / 1e12, direction=inv_d[int(d)], source_laser=self.laser_names[int(s)],
                     pol=inv_p[int(p)]) for f, d, s, p in zip(self.freq_hz, self.direction, self.source_laser,
                                                               self.pol)]


    # build a line table from channel_plan.lines records.
    # accept frequency in freq_hz or freq_thz.
    # unwrap config leaves with a value field.
    # defaults are transmit direction, TE polarization, and source laser0.
    # preserve line order and first-seen module order.
    @classmethod
    def assembly_lines_from_records(
        cls: type[LineTable],  # cls = LineTable (mixed units) - channel grid and line-to-module assignment - type type[LineTable]
        rows: list[dict],  # rows = rows (mixed units) - ordered channel records with frequency, direction, module and polarization - type list[dict]
    ) -> (
        LineTable  # return = grid (mixed units) - ordered optical carriers, directions, polarization and source identity - type LineTable
    ):
        names: list[str] = []
        frequencies_hz, directions, source_indices, polarizations = [], [], [], []
        # preserve input order because laser-line indices refer to this ordering throughout the model.
        for record in rows:
            # schema leaves may wrap the physical setting inside a value field.
            record = {k: (v.get("value") if isinstance(v, dict) and "value" in v else v) for k,
                v in dict(record).items()}
            # normalize both supported frequency units to hertz.
            frequencies_hz.append(float(record["freq_hz"]) if "freq_hz" in record else float(record["freq_thz"]) * 1e12)
            directions.append(DIRECTIONS[str(record.get("direction", "tx"))])
            source_name = str(record.get("source_laser") or "laser0")
            # assign each distinct source one index so its lines share common drift.
            if source_name not in names:
                names.append(source_name)
            source_indices.append(names.index(source_name))
            # a record without a polarization label uses the default TE mode.
            polarizations.append(POLS[str(record.get("pol", "te"))])
        return cls(np.array(frequencies_hz), np.array(directions), np.array(source_indices),
            np.array(polarizations), tuple(names) or ("laser0",))


    # from PlantParams.laser (line_freq_grid_hz, direction, source_laser, pol).
    # a line whose source_laser is '' (the channel_plan.lines table does not say) is given laser 'local' (tx) or 'remote' (rx) unless `source_laser` ({direction: name}) says otherwise - pol defaults to TE.
    @classmethod
    def assembly_lines_from_preset(
        cls: type[LineTable],  # cls = LineTable (mixed units) - channel grid and line-to-module assignment - type type[LineTable]
        pp: PlantParams,  # pp = params (mixed units) - realized laser parameters and channel plan - type PlantParams
        source_laser: dict | None = None,  # source_laser = names (1) - optional source name by direction - type dict | None
    ) -> (
        LineTable  # return = grid (mixed units) - ordered optical carriers, directions, polarization and source identity - type LineTable
    ):
        las = pp.laser
        src = {"tx": "local", "rx": "remote"}
        src.update(source_laser or {})
        freqs = np.asarray(las.line_freq_grid_hz).reshape(-1)
        given = tuple(getattr(las, "source_laser", ()) or ())
        pols = tuple(getattr(las, "pol", ()) or ())
        # an unnamed source gets a direction-specific default so transmit and receive lines remain distinguishable.
        rows = [dict(freq_hz=float(f), direction=str(d),
                     source_laser=(given[i] if i < len(given) and given[i] else src[str(d)]),
                     pol=(pols[i] if i < len(pols) and pols[i] else "te"))
                for i, (f, d) in enumerate(zip(freqs, las.direction))]
        return cls.assembly_lines_from_records(rows)


# the LIGHTMATTER_2026 16-line bidirectional plan (module comments) - two sets of n lines on a `spacing_hz` grid, the second offset by `offset_hz` (printed 400 and 200 GHz, so the 2n lines form one 200 GHz comb), the whole comb centred at `center_m`.
# Lines are ordered by increasing frequency - direction tx takes the set whose lowest line
# is the lowest of the comb when tx_slot = 0 (not published - assumed), rx the other.
# TX lines come from the local
# laser module (index 0), RX lines from the far end's module (index 1).
# published evidence and model limits Printed unless stated - the sources are in docs/research/01_LIGHTMATTER_PUBLIC.md section 2 and docs/research/04_THERMAL_AND_CONTROL.md section 3.2.
# LIGHTMATTER_2026 channel plan - "2 x 8 lambda, 400 GHz grid centred at 1310 nm, offset 200 GHz" (LM26-P section 2).
# Reading used here (inferred) - the 16 lines form one 200 GHz comb centred at 1310 nm, f_i = c/1310 nm + (i - 7.5) 200 GHz, i = 0..15, and the two directions take alternate lines (each direction a 400 GHz grid, the other offset by 200 GHz).
# this puts the comb at 1301.47-1318.64 nm.
# the printed comb spans 1301.5-1318.9 nm with +/-0.1 nm read-off uncertainty.
# see slide 17 and docs/research/01_LIGHTMATTER_PUBLIC.md.
# the blue end agrees with this grid.
# the red end is 0.26 nm, or about 45 GHz, longer than this grid.
# that unresolved difference exceeds the read-off uncertainty.
# a 200 GHz grid anchored at 1301.47 nm cannot reach 1318.9 nm.
# the PAT-4 example grid (8 lines, 1301.47-1309.43 nm, 200 GHz apart) equals this comb's 8 bluest lines.
# That supports the 200 GHz comb and its anchor, but says nothing about how the two directions split it.
# Which direction takes the lower slot is not published (`tx_slot` - assumed even).
# L20 - 1311 and 1331 nm, one per direction, every port programmable to transmit on either (BIDI, printed).
# Absolute accuracy - +-20 GHz required (LM26-P section 4), +-15 GHz Guide VLSP claim (YOLE), 3 GHz roadmap (HOTI26).
# Drift after burn-in - +-0.02 nm (about 3.5 GHz) and +-2.5 % of power over 24 h (Guide VLSP - textbook REF.laserDriftNm24h / laserPowerDrift24hPct [YOLE]).
# these are bounds, not rates - how they split into a linear part and a random walk is not published (see `physics_drift_coefficients_from_daily_bound`, assumed).
# RIN - not published for the Guide laser (no default - `laser.rin_db_per_hz`).
def assembly_interleaved_lightmatter_2026_grid(
    *,
    center_m: float = LIGHTMATTER_2026_CENTER_M,  # center_m = lambda_c (m) - vacuum wavelength at the center of the grid - type float scalar
    spacing_hz: float = LIGHTMATTER_2026_SPACING_HZ,  # spacing_hz = Delta_f (Hz) - adjacent channel spacing - type float scalar
    offset_hz: float = LIGHTMATTER_2026_OFFSET_HZ,  # offset_hz = Delta_f (Hz) - frequency offset of the direction grid - type float scalar
    n_per_direction: int = LIGHTMATTER_2026_LINES_PER_DIRECTION,  # n_per_direction = n_per_direction (1) - number of lines traveling in each direction - type int scalar
    tx_slot: int = 0,  # tx_slot = k_tx (1) - transmit slot in each interleaved channel pair - type int scalar
    tx_laser: str = "local",  # tx_laser = name (1) - source module identifier - type str scalar
    rx_laser: str = "remote",  # rx_laser = name (1) - source module identifier - type str scalar
) -> (
    LineTable  # return = grid (mixed units) - ordered optical carriers, directions, polarization and source identity - type LineTable
):

    lines_per_direction = int(n_per_direction)
    # a valid interleaved grid needs lines in both directions and one of two transmit slots.
    if lines_per_direction < 1 or tx_slot not in (0, 1):
        raise ValueError("need n_per_direction >= 1 and tx_slot in {0, 1}")
    # the grid is centered in frequency so first convert the requested center wavelength.
    center_frequency_hz = C0 / center_m
    # set A at fc + (j - (n-1)/2) spacing - offset/2, set B = set A + offset - the 2n lines are centred at fc
    first_grid_hz = (
        center_frequency_hz + (np.arange(lines_per_direction) - (lines_per_direction - 1) / 2.0) * spacing_hz
        - offset_hz / 2.0
    )
    frequencies_hz = np.concatenate([first_grid_hz, first_grid_hz + offset_hz])
    grid_slot = np.concatenate([np.zeros(lines_per_direction, np.int64), np.ones(lines_per_direction, np.int64)])
    order = np.argsort(frequencies_hz)
    frequencies_hz, grid_slot = frequencies_hz[order], grid_slot[order]
    direction = np.where(grid_slot == tx_slot, DIR_TX, DIR_RX)
    # index zero and index one distinguish the transmit and receive laser modules.
    source = np.where(direction == DIR_TX, 0, 1)
    return LineTable(frequencies_hz, direction, source, np.zeros(2 * lines_per_direction, np.int64), (tx_laser,
        rx_laser))


# the L20 BiDi pair - transmit on 1311 nm and receive on 1331 nm by default (printed - every port may swap them, pass tx_m=1331e-9, rx_m=1311e-9).
# Ordered by increasing frequency.
def assembly_duplex_l20_grid(
    *,
    tx_m: float = L20_LAMBDAS_M[0],  # tx_m = lambda (m) - vacuum wavelength of this direction’s carrier - type float scalar
    rx_m: float = L20_LAMBDAS_M[1],  # rx_m = lambda (m) - vacuum wavelength of this direction’s carrier - type float scalar
    tx_laser: str = "local",  # tx_laser = name (1) - source module identifier - type str scalar
    rx_laser: str = "remote",  # rx_laser = name (1) - source module identifier - type str scalar
) -> (
    LineTable  # return = grid (mixed units) - ordered optical carriers, directions, polarization and source identity - type LineTable
):
    # vacuum wavelengths determine the two carrier frequencies through the speed of light.
    frequencies_hz = np.array([C0 / tx_m, C0 / rx_m])
    directions = np.array([DIR_TX, DIR_RX])
    order = np.argsort(frequencies_hz)
    return LineTable(frequencies_hz[order], directions[order], directions[order], np.zeros(2, np.int64), (tx_laser,
        rx_laser))


# build one direction's evenly spaced optical-frequency grid in Hz.
# f_k = center_hz + (k - (n_lines-1)/2)*spacing_hz.
# this matches the centered-grid rule in realize.
def assembly_uniform_frequency_grid(
    center_hz: float,  # center_hz = f_c (Hz) - center of the frequency grid - type float scalar
    spacing_hz: float,  # spacing_hz = Delta_f (Hz) - adjacent channel spacing - type float scalar
    n_lines: int,  # n_lines = n_lines (1) - number of optical lines - type int scalar
    *,
    direction: str = "tx",  # direction = dir (1) - requested propagation direction - type str scalar
    laser: str = "laser0",  # laser = name (1) - source module identifier - type str scalar
) -> (
    LineTable  # return = grid (mixed units) - ordered optical carriers, directions, polarization and source identity - type LineTable
):
    # center the line indices about their mean before multiplying by the channel spacing.
    frequencies_hz = center_hz + (np.arange(int(n_lines)) - (int(n_lines) - 1) / 2.0) * spacing_hz
    return LineTable(frequencies_hz, np.full(frequencies_hz.size, DIRECTIONS[direction]),
        np.zeros(frequencies_hz.size, np.int64),
                     np.zeros(frequencies_hz.size, np.int64), (laser,))
