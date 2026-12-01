# generate each laser line's frequency and power for a plant tick.
# LineTable defines the grid, direction, source module, and polarization of each line.
# g26_line_table and l20_line_table build the two published channel plans.
# LaserHw holds realized settings.
# LaserBank.tick returns frequencies in Hz and powers in W.
# laser_tick_row implements the per-world model.
# frequency includes its grid value, static device error, slow linear/random drift, scenario offset, and optional laser.tune correction.
# power includes drift, scenario scaling, white relative intensity noise (RIN), and line enable.
# a controller must follow its assigned line even when that frequency changes.
# Brownian drift is evaluated from counter-RNG midpoint nodes on a fixed scenario-time grid.
# the path does not depend on stepping order, batch size, or thread count.
# rho_f and rho_p set the random-walk variance shared by lines from one module.
# RIN is independent between lines — an assumption.
# time compression speeds up slow drift, not RIN.
# RIN is averaged over the actual plant tick, with variance RIN/(2*dt_s).
# averaging it over a longer fixed window therefore preserves noise variance.
# drift uses the scenario seed and LASER_DRIFT stream.
# RIN uses the noise seed and LASER_RIN stream.
# static errors and per-line drift rates use the device seed and VARIATION stream.
# each draw retains its own tag or slot.
# LaserBank.reset does not redraw static device errors.
# 24-hour drift bounds are not measured rates.
# drift_from_24h_bound describes the assumed split into linear and random-walk components.
# g26_line_table records the published plan and unresolved grid limits.
# units are absolute optical frequency in Hz, power in W, and time in s.
# B denotes worlds and L lines.
from __future__ import annotations

import math
import zlib
from mrm.params.realize import PlantParams
from dataclasses import dataclass

import numba as nb
from numpy.typing import ArrayLike, DTypeLike, NDArray
import numpy as np
from numba import njit

from mrm.core import rng
from mrm.units import C0

__all__ = [
    "DIR_TX", "DIR_RX", "POL_TE", "POL_TM", "DIRECTIONS", "POLS",
    "G26_CENTER_M", "G26_SPACING_HZ", "G26_OFFSET_HZ", "G26_LINES_PER_DIRECTION", "L20_LAMBDAS_M",
    "LASER_ACCURACY_SPEC_HZ", "LASER_ACCURACY_DEMONSTRATED_HZ", "LASER_ACCURACY_ROADMAP_HZ",
    "LASER_DRIFT_24H_M", "LASER_POWER_DRIFT_24H_FRAC", "SECONDS_PER_24H", "DRIFT_GRID_S_DEFAULT", "LEVY_DEPTH",
    "LineTable", "g26_line_table", "l20_line_table", "grid_line_table",
    "levy_bm", "laser_tick_row", "laser_tick", "laser_tick_par",
    "draw_static_error_hz", "drift_from_24h_bound", "LaserHw", "LaserBank",
]

# line direction and polarization codes of the line table
DIR_TX = 0      # the line carries this chip's transmit data
DIR_RX = 1      # the line arrives from the far end (receive)
DIRECTIONS = {"tx": DIR_TX, "rx": DIR_RX}
POL_TE = 0
POL_TM = 1
POLS = {"te": POL_TE, "tm": POL_TM}

G26_CENTER_M = 1310e-9            # printed, LM26-P section 2 - "centered at 1310 nm"
G26_SPACING_HZ = 400e9            # printed, LM26-P section 2 - 400 GHz grid per direction
G26_OFFSET_HZ = 200e9             # printed, LM26-P section 2 - the two sets are offset by 200 GHz
G26_LINES_PER_DIRECTION = 8       # printed, LM26-P section 2 - 2 x 8 lambda
L20_LAMBDAS_M = (1311e-9, 1331e-9)  # printed, BIDI tech brief - L20 at 1311/1331 nm
LASER_ACCURACY_SPEC_HZ = 20e9     # printed, LM26-P section 4 - +-20 GHz required (and achieved)
LASER_ACCURACY_DEMONSTRATED_HZ = 15e9  # printed, YOLE - Guide VLSP "+/- 15 GHz"
LASER_ACCURACY_ROADMAP_HZ = 3e9   # printed, HOTI26 - VLSP 3 GHz frequency accuracy
LASER_DRIFT_24H_M = 0.02e-9       # printed (via textbook REF.laserDriftNm24h, YOLE) - +-0.02 nm over 24 h
LASER_POWER_DRIFT_24H_FRAC = 0.025  # printed (via textbook REF.laserPowerDrift24hPct, YOLE) - +-2.5 % over 24 h
SECONDS_PER_24H = 86400.0         # s in 24 h (the drift bounds are 24 h bounds)
DRIFT_GRID_S_DEFAULT = 1e-3       # design choice - drift interpolation grid (1 ms of scenario time)
LEVY_DEPTH = 44                   # design choice - 2^44 grid steps (557 years at 1 ms) - node ids < 2^45

# counter-RNG slots of the drift draws - the slot is also the row of the Brownian cache w_lo / w_hi (2, L + M)
_SLOT_FREQ = 0
_SLOT_POWER = 1
_SLOT_RIN = 0      # slot of the RIN draws (their own stream)
# "tick" tags of the Stream.VARIATION device draws - fixed hashes, so each kind of draw has its own numbers
_TAG_STATIC = zlib.crc32(b"laser.static_error") & 0x7FFFFFFF   # static frequency error
_TAG_RATE_F = zlib.crc32(b"laser.drift_rate_freq") & 0x7FFFFFFF  # linear frequency drift rate
_TAG_RATE_P = zlib.crc32(b"laser.drift_rate_power") & 0x7FFFFFFF  # linear power drift rate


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
    def validation_check_carrier_table(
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

    __post_init__ = validation_check_carrier_table

    # Number of lines L.
    @property
    def helper_line_count(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        int  # return = L (1) - number of optical carrier lines - type int scalar
    ):
        # one carrier frequency identifies one optical line.
        return int(self.freq_hz.size)

    n_lines = helper_line_count

    # Number of laser modules M (sources of the lines).
    @property
    def helper_source_module_count(
        self: LineTable,  # self = LineTable (mixed units) - channel grid and line-to-module assignment - type LineTable
    ) -> (
        int  # return = R (1) - number of source modules - type int scalar
    ):
        # module names count the independent sources of common drift.
        return len(self.laser_names)

    n_lasers = helper_source_module_count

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

    wavelength_m = physics_vacuum_wavelengths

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

    select = helper_select_direction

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

    records = packing_channel_plan_records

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

    from_records = assembly_lines_from_records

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
        return cls.from_records(rows)

    from_plant_params = assembly_lines_from_preset


# the G26 16-line bidirectional plan (module comments) - two sets of n lines on a `spacing_hz` grid, the second offset by `offset_hz` (printed 400 and 200 GHz, so the 2n lines form one 200 GHz comb), the whole comb centred at `center_m`.
# Lines are ordered by increasing frequency - direction tx takes the set whose lowest line
# is the lowest of the comb when tx_slot = 0 (not published - assumed), rx the other.
# TX lines come from the local
# laser module (index 0), RX lines from the far end's module (index 1).
# published evidence and model limits Printed unless stated - the sources are in docs/research/01_lightmatter_public.md section 2 and docs/research/04_thermal_and_control.md section 3.2.
# G26 channel plan - "2 x 8 lambda, 400 GHz grid centred at 1310 nm, offset 200 GHz" (LM26-P section 2).
# Reading used here (inferred) - the 16 lines form one 200 GHz comb centred at 1310 nm, f_i = c/1310 nm + (i - 7.5) 200 GHz, i = 0..15, and the two directions take alternate lines (each direction a 400 GHz grid, the other offset by 200 GHz).
# this puts the comb at 1301.47-1318.64 nm.
# the printed comb spans 1301.5-1318.9 nm with +/-0.1 nm read-off uncertainty.
# see slide 17 and docs/research/01_lightmatter_public.md.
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
# these are bounds, not rates - how they split into a linear part and a random walk is not published (see `drift_from_24h_bound`, assumed).
# RIN - not published for the Guide laser (no default - `laser.rin_db_per_hz`).
def assembly_interleaved_g26_grid(
    *,
    center_m: float = G26_CENTER_M,  # center_m = lambda_c (m) - vacuum wavelength at the center of the grid - type float scalar
    spacing_hz: float = G26_SPACING_HZ,  # spacing_hz = Delta_f (Hz) - adjacent channel spacing - type float scalar
    offset_hz: float = G26_OFFSET_HZ,  # offset_hz = Delta_f (Hz) - frequency offset of the direction grid - type float scalar
    n_per_direction: int = G26_LINES_PER_DIRECTION,  # n_per_direction = n_per_direction (1) - number of lines traveling in each direction - type int scalar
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

g26_line_table = assembly_interleaved_g26_grid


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

l20_line_table = assembly_duplex_l20_grid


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

grid_line_table = assembly_uniform_frequency_grid


# kernels
# Standard Brownian motion W(j) (unit variance per unit time) at integer j in [0, 2^depth].
# Levy midpoint construction - W(2^depth) = sqrt(2^depth) z_0, and the midpoint m of a dyadic interval [a, b] (heap id h, root 1) is (W(a) + W(b))/2 + sqrt((b - a)/4) z_h.
# z are counter-RNG normals keyed by (ring, tick = node id, slot).
# so W(j) is a pure function of j - the same path whatever order or step it is evaluated in.
# Cost - up to depth + 1 normals (the endpoint, then one per level of the binary search for j).
@njit(cache=True)
def physics_brownian_path_at_node(
    key: np.uint64,  # key = key (1) - stream-specific counter random key - type uint64 scalar
    ring: int,  # ring = path (1) - counter index of a line or common laser module - type int scalar
    slot: int,  # slot = s (1) - random draw slot identifying frequency or power - type int scalar
    j: int,  # j = j (1) - Brownian grid node index - type int scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
) -> (
    float  # return = W_j (sqrt(grid intervals)) - Brownian path value at the selected node - type float scalar
):
    # a depth-d binary tree spans two to the power d grid intervals.
    top = np.int64(1) << depth
    # the Brownian path starts at zero.
    if j <= 0:
        return 0.0
    # times beyond the constructed interval use its final node.
    if j > top:
        j = top
    # a is the left grid index of the current bridge interval.
    a = np.int64(0)
    # b is the right grid index of the current bridge interval.
    b = top
    wa = 0.0
    # a walk across this many unit intervals has variance equal to the interval count.
    wb = math.sqrt(float(top)) * rng.normal(key, ring, 0, slot)
    # h is the binary tree node used to reproduce the midpoint noise draw.
    h = np.int64(1)
    # descend only the half-interval containing the requested node.
    while b - a > 1:
        # conditioning on both endpoints gives midpoint mean equal to their average and variance one quarter of the interval.
        # m is the midpoint grid index of the current interval.
        m = (a + b) >> 1
        # the Brownian bridge midpoint has mean (wa + wb)/2 and conditional variance (b - a)/4.
        wm = 0.5 * (wa + wb) + math.sqrt((b - a) / 4.0) * rng.normal(key, ring, h, slot)
        # a midpoint draw is the requested value when the node indices agree.
        if j == m:
            return wm
        # retain the left interval for an earlier grid node.
        if j < m:
            b = m
            wb = wm
            # the binary child index uniquely keys this midpoint’s descendants.
            h = 2 * h
        else:
            # a later node requires the right interval with the midpoint as its new left endpoint.
            a = m
            wa = wm
            # the odd child key distinguishes the right subtree from the left.
            h = 2 * h + 1
    # neighboring endpoints leave only the matching endpoint to return.
    return wa if j == a else wb

levy_bm = physics_brownian_path_at_node


# out[s, i] = W at grid node j for slot s (_SLOT_FREQ, _SLOT_POWER) and index i.
# i = 0..L-1 are the lines, i = L..L+M-1 the modules (the common part of their lines).
# axes - L = laser lines, R = source lasers.
@njit(cache=True)
def cache_brownian_grid_endpoint(
    key: np.uint64,  # key = key (1) - stream-specific counter random key - type uint64 scalar
    j: int,  # j = j (1) - Brownian grid node index - type int scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    n_lines: int,  # n_lines = n_lines (1) - number of optical lines - type int scalar
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    out: NDArray[np.float64],  # out = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (2,L+R)
) -> (
    None  # return = None - write independently keyed frequency and power path endpoints - type None
):
    # frequency and relative power have independently keyed random walks.
    for s in range(2):
        # each module needs a common walk in addition to each line’s independent walk.
        for i in range(n_lines + n_mod):
            out[s, i] = physics_brownian_path_at_node(key, i, s, j, depth)

_fill_brownian_nodes = cache_brownian_grid_endpoint


# Frequency (Hz) and power (W) of the L lines of one world over plant interval [k, k+1) .
# f0, p0 (L,) - static frequency (grid + static error, Hz) and nominal power at the module output (W).
# f_rate (Hz/s), p_rate (1/s) - linear drift - f_rw (Hz/sqrt(s)), p_rw (1/sqrt(s)) - random-walk coefficients - rho_f, rho_p - shared variance fraction per module - module (L,) int64 source laser, n_mod modules.
# tcomp - time compression, grid_s - Brownian grid period G (scenario s), depth - Levy depth.
# rin_per_hz - one-sided RIN (1/Hz - 0 = off).
# enable (L,) bool (laser.line_enable), f_offset (L,) Hz and p_scale (L,) scenario steps (failover), tune_hz (L,) laser.tune offset.
# Cache - cache_j (1,) int64 (grid index held in w_lo, -1 = empty), w_lo / w_hi (2, L + n_mod) the Brownian values at grid j and j + 1 (pure functions of j, so the cache never changes results).
# Line l comes from laser module m = source_laser[l].
# at scenario time t_s = (k + 1/2) dt c, with c = scenario.time_compression -
# f_l = f0_l + r_f,l t_s + D_f,l sqrt(G) [sqrt(rho_f) W_m^f(t_s/G) + sqrt(1 - rho_f) W_l^f(t_s/G)]
# + f_offset_l + tune_l
# P_l = p0_l max(0, 1 + r_p,l t_s + D_p,l sqrt(G) [sqrt(rho_p) W_m^p + sqrt(1 - rho_p) W_l^p])
# p_scale_l * max(0, 1 + sqrt(RIN/(2 dt)) z_{l,k}) * enable_l
# f0 = grid + static error (realize puts laser.line_offset_ghz there - `draw_static_error_hz` draws one).
# r_f (Hz/s), r_p (1/s) - linear drift rates - D_f (Hz/sqrt(s)), D_p (1/sqrt(s)) - random-walk coefficients.
# W are standard Brownian motions on a grid of period G (scenario seconds), built by the Levy midpoint construction from counter-RNG draws keyed by the dyadic node, and linearly interpolated between grid points.
# the value at any tick is a pure function of (seed, line, tick) - it does not depend on how the run was stepped (multi-tick stepping, quasi-static jumps), on the batch or on the thread count.
# rho is the variance fraction shared by the lines of one module (a correlated common-mode offset from one laser module - an option).
# RIN - z_{l,k} is the tick average of white relative intensity noise with one-sided PSD RIN (1/Hz) -
# Var = RIN/(2 dt), the exact average of white noise over one tick, so window averages are dt-invariant.
# RIN is independent between lines (assumed - mode-partition correlations are not modelled).
# Time compression (scenario.time_compression = c - slow exogenous signals run c times faster, so a long scenario fits a short run) applies to the drift only (a slow exogenous signal), never to RIN.
# axes - L = laser lines, R = source lasers.
@njit(cache=True, _nrt=False, inline="always")
def physics_emit_laser_lines_for_world(
    k: int,  # k = k (ticks) - plant interval index - type int scalar
    dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
    tcomp: float,  # tcomp = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    grid_s: float,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    f0: NDArray[np.float64],  # f0 = f_0 (Hz) - carrier frequency including static offset - type float64 ndarray, shape (L,)
    p0: NDArray[np.float64],  # p0 = P_0 (W) - nominal optical source power - type float64 ndarray, shape (L,)
    f_rate: NDArray[np.float64],  # f_rate = df/dt (Hz/s) - deterministic frequency drift rate - type float64 ndarray, shape (L,)
    p_rate: NDArray[np.float64],  # p_rate = dP_rel/dt (1/s) - deterministic fractional power drift rate - type float64 ndarray, shape (L,)
    f_rw: NDArray[np.float64],  # f_rw = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type float64 ndarray, shape (L,)
    p_rw: NDArray[np.float64],  # p_rw = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type float64 ndarray, shape (L,)
    rho_f: float,  # rho_f = rho (1) - fraction of random walk variance common to the module - type float scalar
    rho_p: float,  # rho_p = rho (1) - fraction of random walk variance common to the module - type float scalar
    module: NDArray[np.int64],  # module = m (1) - source module index per line - type int64 ndarray, shape (L,)
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    rin_per_hz: float,  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type float scalar
    enable: NDArray[np.bool_],  # enable = e (1) - gate for each emitted line - type bool ndarray, shape (L,)
    f_offset: NDArray[np.float64],  # f_offset = Delta_f (Hz) - scenario frequency step - type float64 ndarray, shape (L,)
    p_scale: NDArray[np.float64],  # p_scale = s_P (1) - scenario power multiplier - type float64 ndarray, shape (L,)
    tune_hz: NDArray[np.float64],  # tune_hz = Delta_f_tune (Hz) - frequency shift from the laser control register - type float64 ndarray, shape (L,)
    key_drift: np.uint64,  # key_drift = key (1) - stream-specific counter random key - type uint64 scalar
    key_rin: np.uint64,  # key_rin = key (1) - stream-specific counter random key - type uint64 scalar
    cache_j: NDArray[np.int64],  # cache_j = j_cache (1) - grid interval whose endpoints are already stored - type int64 ndarray, shape (1,)
    w_lo: NDArray[np.float64],  # w_lo = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (2,L+R)
    w_hi: NDArray[np.float64],  # w_hi = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (2,L+R)
    out_f: NDArray[np.float64],  # out_f = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (L,)
    out_p: NDArray[np.float64],  # out_p = P (W) - emitted optical power written per line - type float64 ndarray, shape (L,)
) -> (
    None  # return = None - update emitted frequencies, powers and Brownian node caches - type None
):
    n_lines = f0.shape[0]
    # t is compressed scenario time in seconds at the centre of the tick.
    t = (k + 0.5) * dt_s * tcomp                 # scenario time at the middle of the tick, s
    t_grid = t / grid_s                          # the same time in Brownian grid periods
    # j is the last grid index at or before the sample time.
    j = np.int64(math.floor(t_grid))
    frac = t_grid - j                            # linear-interpolation weight between nodes j and j + 1
    # cached Brownian endpoints can be reused until the requested interval changes.
    if cache_j[0] != j:
        if cache_j[0] >= 0 and cache_j[0] + 1 == j:   # the next grid interval - node j is the old node j + 1
            for s in range(2):
                # move all line and module paths forward together to preserve their shared endpoint.
                for i in range(n_lines + n_mod):
                    w_lo[s, i] = w_hi[s, i]
        else:
            # a jump between nonadjacent intervals requires reconstructing the lower endpoint from its key.
            cache_brownian_grid_endpoint(key_drift, j, depth, n_lines, n_mod, w_lo)
        # every newly entered interval needs its upper Brownian endpoint.
        cache_brownian_grid_endpoint(key_drift, j + 1, depth, n_lines, n_mod, w_hi)
        cache_j[0] = j
    # Brownian displacement scales with the square root of elapsed time.
    sqrt_grid = math.sqrt(grid_s)
    wf_common = math.sqrt(rho_f)                 # weights of the module (common) and line parts of the walk
    # the independent frequency component carries the remaining variance fraction, one minus rho_f.
    wf_line = math.sqrt(1.0 - rho_f)
    # the common power-noise amplitude is the square root of its variance share rho_p.
    wp_common = math.sqrt(rho_p)
    # the independent power noise takes the square root of the complementary share.
    wp_line = math.sqrt(1.0 - rho_p)
    sd_rin = math.sqrt(0.5 * rin_per_hz / dt_s) if rin_per_hz > 0.0 else 0.0   # rms of the tick-average RIN
    z_next = 0.0
    # combine a common module path and a separately keyed line path for each carrier.
    for l in range(n_lines):
        m = n_lines + module[l]                  # Brownian index of the line's module
        # interpolate the individual frequency walk between its two grid nodes.
        w_line_f = w_lo[_SLOT_FREQ, l] + frac * (w_hi[_SLOT_FREQ, l] - w_lo[_SLOT_FREQ, l])
        # interpolate the module frequency walk at the same fraction of the grid interval.
        w_mod_f = w_lo[_SLOT_FREQ, m] + frac * (w_hi[_SLOT_FREQ, m] - w_lo[_SLOT_FREQ, m])
        # interpolate the individual power walk between the two grid nodes.
        w_line_p = w_lo[_SLOT_POWER, l] + frac * (w_hi[_SLOT_POWER, l] - w_lo[_SLOT_POWER, l])
        # interpolate the shared module power walk at the same time.
        w_mod_p = w_lo[_SLOT_POWER, m] + frac * (w_hi[_SLOT_POWER, m] - w_lo[_SLOT_POWER, m])
        # add deterministic drift, correlated frequency walks, static offset and applied tuning to the nominal frequency.
        out_f[l] = (f0[l] + f_rate[l] * t + f_rw[l] * sqrt_grid * (wf_common * w_mod_f + wf_line * w_line_f)
                    + f_offset[l] + tune_hz[l])
        # express changes in optical power as a fraction of nominal power.
        p_drift_factor = 1.0 + p_rate[l] * t + p_rw[l] * sqrt_grid * (wp_common * w_mod_p + wp_line * w_line_p)
        # a negative extrapolated scale would produce unphysical negative light power.
        if p_drift_factor < 0.0:
            p_drift_factor = 0.0
        rin_factor = 1.0
        # intensity noise needs a normal draw only when its variance is positive.
        if sd_rin > 0.0:
            if l % 2 == 0:                      # one Box-Muller pair per two lines (ring word = line pair l // 2)
                # two adjacent lines share a counter index and receive separate independent normal draws.
                # z is the first of two standard normal draws for neighboring lines.
                z, z_next = rng.normal2(key_rin, l >> 1, k, _SLOT_RIN)
            else:
                # the second line consumes the unused member of the same independent Gaussian pair.
                z = z_next
            # scale the unit-variance draw to the RMS intensity noise of one tick.
            rin_factor = 1.0 + sd_rin * z
            # a rare negative intensity draw is clipped at zero optical power.
            if rin_factor < 0.0:
                rin_factor = 0.0
        p_step = p_scale[l] if p_scale[l] > 0.0 else 0.0     # optical power cannot go negative
        # a disabled line delivers zero light regardless of drift or tuning.
        out_p[l] = p0[l] * p_drift_factor * p_step * rin_factor if enable[l] else 0.0

laser_tick_row = physics_emit_laser_lines_for_world


# Batched `laser_tick_row` - (B, L) arrays - rho_f, rho_p, rin_per_hz, keys (B,) - cache_j (B, 1), w_lo / w_hi (B, 2, L + n_mod).
# axes - B = simulated worlds, L = laser lines, R = source lasers.
@njit(cache=True)
def physics_emit_laser_lines(
    k: int,  # k = k (ticks) - plant interval index - type int scalar
    dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
    tcomp: float,  # tcomp = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    grid_s: float,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    f0: NDArray[np.float64],  # f0 = f_0 (Hz) - carrier frequency including static offset - type float64 ndarray, shape (B,L)
    p0: NDArray[np.float64],  # p0 = P_0 (W) - nominal optical source power - type float64 ndarray, shape (B,L)
    f_rate: NDArray[np.float64],  # f_rate = df/dt (Hz/s) - deterministic frequency drift rate - type float64 ndarray, shape (B,L)
    p_rate: NDArray[np.float64],  # p_rate = dP_rel/dt (1/s) - deterministic fractional power drift rate - type float64 ndarray, shape (B,L)
    f_rw: NDArray[np.float64],  # f_rw = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type float64 ndarray, shape (B,L)
    p_rw: NDArray[np.float64],  # p_rw = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type float64 ndarray, shape (B,L)
    rho_f: NDArray[np.float64],  # rho_f = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    rho_p: NDArray[np.float64],  # rho_p = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    module: NDArray[np.int64],  # module = m (1) - source module index per line - type int64 ndarray, shape (L,)
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    rin_per_hz: NDArray[np.float64],  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type float64 ndarray, shape (B,)
    enable: NDArray[np.bool_],  # enable = e (1) - gate for each emitted line - type bool ndarray, shape (B,L)
    f_offset: NDArray[np.float64],  # f_offset = Delta_f (Hz) - scenario frequency step - type float64 ndarray, shape (B,L)
    p_scale: NDArray[np.float64],  # p_scale = s_P (1) - scenario power multiplier - type float64 ndarray, shape (B,L)
    tune_hz: NDArray[np.float64],  # tune_hz = Delta_f_tune (Hz) - frequency shift from the laser control register - type float64 ndarray, shape (B,L)
    key_drift: NDArray[np.uint64],  # key_drift = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    key_rin: NDArray[np.uint64],  # key_rin = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    cache_j: NDArray[np.int64],  # cache_j = j_cache (1) - grid interval whose endpoints are already stored - type int64 ndarray, shape (B,1)
    w_lo: NDArray[np.float64],  # w_lo = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    w_hi: NDArray[np.float64],  # w_hi = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    out_f: NDArray[np.float64],  # out_f = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (B,L)
    out_p: NDArray[np.float64],  # out_p = P (W) - emitted optical power written per line - type float64 ndarray, shape (B,L)
) -> (
    None  # return = None - update emitted frequencies, powers and Brownian node caches - type None
):
    # each world has its own drift history and noise keys.
    for b in range(f0.shape[0]):
        physics_emit_laser_lines_for_world(k, dt_s, tcomp, grid_s, depth, f0[b], p0[b], f_rate[b], p_rate[b], f_rw[b], p_rw[b],
                       rho_f[b], rho_p[b], module, n_mod, rin_per_hz[b], enable[b], f_offset[b], p_scale[b],
                       tune_hz[b], key_drift[b], key_rin[b], cache_j[b], w_lo[b], w_hi[b], out_f[b], out_p[b])

laser_tick = physics_emit_laser_lines


# `laser_tick` with prange over b (thread-count invariant).
# axes - B = simulated worlds, L = laser lines, R = source lasers.
@njit(cache=True, parallel=True)
def physics_emit_laser_lines_parallel(
    k: int,  # k = k (ticks) - plant interval index - type int scalar
    dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
    tcomp: float,  # tcomp = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    grid_s: float,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
    depth: int,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
    f0: NDArray[np.float64],  # f0 = f_0 (Hz) - carrier frequency including static offset - type float64 ndarray, shape (B,L)
    p0: NDArray[np.float64],  # p0 = P_0 (W) - nominal optical source power - type float64 ndarray, shape (B,L)
    f_rate: NDArray[np.float64],  # f_rate = df/dt (Hz/s) - deterministic frequency drift rate - type float64 ndarray, shape (B,L)
    p_rate: NDArray[np.float64],  # p_rate = dP_rel/dt (1/s) - deterministic fractional power drift rate - type float64 ndarray, shape (B,L)
    f_rw: NDArray[np.float64],  # f_rw = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type float64 ndarray, shape (B,L)
    p_rw: NDArray[np.float64],  # p_rw = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type float64 ndarray, shape (B,L)
    rho_f: NDArray[np.float64],  # rho_f = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    rho_p: NDArray[np.float64],  # rho_p = rho (1) - fraction of random walk variance common to the module - type float64 ndarray, shape (B,)
    module: NDArray[np.int64],  # module = m (1) - source module index per line - type int64 ndarray, shape (L,)
    n_mod: int,  # n_mod = n_mod (1) - number of independent laser modules - type int scalar
    rin_per_hz: NDArray[np.float64],  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type float64 ndarray, shape (B,)
    enable: NDArray[np.bool_],  # enable = e (1) - gate for each emitted line - type bool ndarray, shape (B,L)
    f_offset: NDArray[np.float64],  # f_offset = Delta_f (Hz) - scenario frequency step - type float64 ndarray, shape (B,L)
    p_scale: NDArray[np.float64],  # p_scale = s_P (1) - scenario power multiplier - type float64 ndarray, shape (B,L)
    tune_hz: NDArray[np.float64],  # tune_hz = Delta_f_tune (Hz) - frequency shift from the laser control register - type float64 ndarray, shape (B,L)
    key_drift: NDArray[np.uint64],  # key_drift = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    key_rin: NDArray[np.uint64],  # key_rin = key (1) - stream-specific counter random key - type uint64 ndarray, shape (B,)
    cache_j: NDArray[np.int64],  # cache_j = j_cache (1) - grid interval whose endpoints are already stored - type int64 ndarray, shape (B,1)
    w_lo: NDArray[np.float64],  # w_lo = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    w_hi: NDArray[np.float64],  # w_hi = W (sqrt(grid intervals)) - Brownian values for frequency and power at one grid endpoint - type float64 ndarray, shape (B,2,L+R)
    out_f: NDArray[np.float64],  # out_f = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (B,L)
    out_p: NDArray[np.float64],  # out_p = P (W) - emitted optical power written per line - type float64 ndarray, shape (B,L)
) -> (
    None  # return = None - update emitted frequencies, powers and Brownian node caches - type None
):
    # worlds write disjoint endpoint caches and outputs so their updates can run in parallel.
    for b in nb.prange(f0.shape[0]):
        physics_emit_laser_lines_for_world(k, dt_s, tcomp, grid_s, depth, f0[b], p0[b], f_rate[b], p_rate[b], f_rw[b], p_rw[b],
                       rho_f[b], rho_p[b], module, n_mod, rin_per_hz[b], enable[b], f_offset[b], p_scale[b],
                       tune_hz[b], key_drift[b], key_rin[b], cache_j[b], w_lo[b], w_hi[b], out_f[b], out_p[b])

laser_tick_par = physics_emit_laser_lines_parallel


# Python API
# copy a scalar or per-world input into a (B,) array.
# axes - B = simulated worlds.
def helper_broadcast_world_values(
    x: ArrayLike,  # x = x (input units) - parameter to broadcast to the requested layout - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    name: str,  # name = name (1) - parameter name for shape diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (input units) - world vector in the requested dtype - type numeric ndarray, shape (B,)
):
    array = np.asarray(x, dtype=dtype).reshape(-1)
    # a scalar parameter is shared across every simulated device.
    if array.size == 1:
        return np.full(B, array[0], dtype=dtype)
    # any nonscalar vector needs exactly one entry per device.
    if array.size != B:
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return array.copy()

_arr_b = helper_broadcast_world_values


# copy and broadcast an input to (B, L).
# a 1-D input with L entries is per line.
# otherwise a valid 1-D input must have B entries and is per world.
# when B == L, pass (B, 1) explicitly for per-world input.
# axes - B = simulated worlds, L = laser lines.
def helper_broadcast_line_values(
    x: ArrayLike,  # x = x (input units) - parameter to broadcast to the requested layout - type array-like, broadcast to (B,L)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    L: int,  # L = L (1) - number of optical lines - type int scalar
    name: str,  # name = name (1) - parameter name for shape diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (input units) - world-by-line field in the requested dtype - type numeric ndarray, shape (B,L)
):
    array = np.asarray(x, dtype=dtype)
    # interpret a line-length vector along the optical line axis.
    if array.ndim == 1:
        # a world-length vector needs a singleton line axis instead.
        array = array.reshape(1, -1) if array.shape[0] == L else array.reshape(-1, 1)
    # broadcasting creates the full device-by-line layout consumed by the kernel.
    try:
        return np.ascontiguousarray(np.broadcast_to(array, (B, L))).copy()
    except ValueError:
        # identify the offending laser parameter when its axes are incompatible.
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, L={L})") from None

_arr_bl = helper_broadcast_line_values


# Counter-RNG keys (B,) uint64 for per-world seeds and a stream number (mrm.core.rng.Stream).
# axes - B = simulated worlds.
def assembly_world_stream_keys(
    seeds: ArrayLike,  # seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    stream: str | int,  # stream = stream (1) - counter random stream identifier - type str | int
) -> (
    NDArray[np.uint64]  # return = keys (1) - counter random keys for each world - type uint64 ndarray, shape (B,)
):
    seeds = helper_broadcast_world_values(seeds, B, "seeds", np.int64)
    return np.array([rng.stream_key(int(s), int(stream)) for s in seeds], dtype=np.uint64)

_keys = assembly_world_stream_keys


# return device-seeded uniform draws for every world/line and world/module pair.
# use VARIATION with tag as its tick index.
# module draws occupy indices after the L line draws.
# axes - B = simulated worlds, L = laser lines, R = source lasers.
def helper_device_uniform_draws(
    device_seeds: ArrayLike,  # device_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
    lines: LineTable,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable
    tag: int,  # tag = tag (1) - counter that identifies the device parameter being sampled - type int scalar
    slot: int,  # slot = s (1) - random draw slot identifying frequency or power - type int scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = u_L (1) - uniform device draw per optical line - type float64 ndarray, shape (B,L)
    NDArray[np.float64],  # return[1] = u_M (1) - shared uniform draw per laser module - type float64 ndarray, shape (B,R)
]:
    seeds = np.atleast_1d(np.asarray(device_seeds, dtype=np.int64))
    n_worlds, n_lines, n_modules = seeds.size, lines.n_lines, lines.n_lasers
    keys = assembly_world_stream_keys(seeds, n_worlds, rng.Stream.VARIATION)
    line_draws = np.array([[rng.uniform(keys[b], l, tag, slot) for l in range(n_lines)] for b in range(n_worlds)])
    # module-level random draws use indices after all line-level draws to keep the streams independent.
    module_draws = np.array([[rng.uniform(keys[b], n_lines + m, tag,
        slot) for m in range(n_modules)] for b in range(n_worlds)])
    return (
        line_draws,
        module_draws,
    )

_device_uniforms = helper_device_uniform_draws


# static absolute frequency error (B, L), Hz, per device (Stream.VARIATION, device seed).
# e_l = bound [w U_m + (1 - w) U_l] with U uniform in [-1, 1] (dist 'uniform' - |e| <= bound always) or standard
# normals scaled so that the bound is 3 sigma (dist 'normal3sigma') - m = the line's source laser, w = common_weight (0 - independent lines - 1 - one offset per module).
# defaults - +-15 GHz demonstrated (YOLE) - the spec
# corner is LASER_ACCURACY_SPEC_HZ = 20 GHz.
# do not add it on top of a realized laser.line_offset_ghz (realize already puts that leaf's variation in PlantParams.laser.line_freq_hz).
# axes - B = simulated worlds, L = laser lines.
def physics_static_frequency_errors(
    device_seeds: ArrayLike,  # device_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
    lines: LineTable,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable
    bound_hz: float = LASER_ACCURACY_DEMONSTRATED_HZ,  # bound_hz = Delta_f_max (Hz) - specified absolute static frequency error scale - type float scalar
    *,
    common_weight: float = 0.0,  # common_weight = rho (1) - share of static error common to lines of one module - type float scalar
    dist: str = "uniform",  # dist = law (1) - uniform or three-sigma Gaussian error model - type str scalar
) -> (
    NDArray[np.float64]  # return = Delta_f (Hz) - realized static carrier frequency error - type float64 ndarray, shape (B,L)
):
    # the shared variance or amplitude fraction must stay between zero and one.
    if not 0.0 <= common_weight <= 1.0:
        raise ValueError("common_weight must be in [0, 1]")
    line_uniforms, module_uniforms = helper_device_uniform_draws(device_seeds, lines, _TAG_STATIC, 0)
    if dist == "uniform":
        # shift unit uniform draws to symmetric deviations around the nominal frequency.
        line_errors, module_errors = 2.0 * line_uniforms - 1.0, 2.0 * module_uniforms - 1.0
        # a convex mixture preserves the stated maximum uniform frequency error.
        return bound_hz * (common_weight * module_errors[:, lines.source_laser] + (1.0 - common_weight) * line_errors)
    # the Gaussian specification interprets the absolute bound as three standard deviations.
    if dist == "normal3sigma":
        from scipy.special import ndtri
        line_errors, module_errors = ndtri(line_uniforms), ndtri(module_uniforms)
        common_variance_fraction = common_weight
        # independent normal components add in variance so their coefficients enter as square roots.
        return bound_hz / 3.0 * (math.sqrt(common_variance_fraction) * module_errors[:,
            lines.source_laser] + math.sqrt(1.0 - common_variance_fraction) * line_errors)
    raise ValueError("dist must be 'uniform' or 'normal3sigma'")

draw_static_error_hz = physics_static_frequency_errors


# (linear rate, random-walk coefficient) consistent with a 24 h drift bound (ASSUMED split - module comments).
# bound - Hz (frequency, e.g. 3.5e9 for 0.02 nm at 1310 nm) or a fraction (power, 0.025).
# mode 'linear' - per-line rates uniform in [-bound, +bound]/24 h (device stream - needs device_seeds and lines), no random walk - 'worst_linear' - every line at +bound/24 h - 'random_walk' - no linear part, a random
# walk whose 24 h rms is bound/2 (95 % of lines inside the bound) - 'none' - zeros.
# returns (rate - scalar or (B, L), rw per sqrt(s)).
# axes - B = simulated worlds, L = optical lines.
def physics_drift_coefficients_from_daily_bound(
    bound: float,  # bound = Delta_24h (input units) - specified daily frequency or relative power excursion - type float scalar
    mode: str,  # mode = mode (1) - drift model selector - type str scalar
    *,
    device_seeds: ArrayLike | None = None,  # device_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
    lines: LineTable | None = None,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable or None
    what: str = "freq",  # what = quantity (1) - frequency or power tag for independent draws - type str scalar
) -> tuple[
    float | np.ndarray,  # return[0] = v (input units/s) - linear drift rate as a scalar or shape (B, L) - type float | np.ndarray
    float,  # return[1] = sigma (input units/sqrt(s)) - random walk amplitude - type float scalar
]:
    # the disabled drift model has neither deterministic nor stochastic growth.
    if mode == "none":
        return (
            0.0,
            0.0,
        )
    # a constant rate reaches the stated bound after one day.
    if mode == "worst_linear":
        # divide the daily excursion by seconds per day for the deterministic slope.
        return (
            bound / SECONDS_PER_24H,
            0.0,
        )
    # random-walk spread grows as the square root of elapsed time.
    if mode == "random_walk":
        # choose the walk amplitude so two standard deviations reach the daily bound.
        return (
            0.0,
            0.5 * bound / math.sqrt(SECONDS_PER_24H),
        )
    # signed linear rates vary across realized devices and lines.
    if mode == "linear":
        # individual line draws need both the device seed and the channel identity.
        if device_seeds is None or lines is None:
            raise ValueError("mode 'linear' draws per-line rates: give device_seeds and lines")
        # separate frequency and power draw keys so their signed drifts are independent.
        ul, _um = helper_device_uniform_draws(device_seeds, lines, _TAG_RATE_F if what == "freq" else _TAG_RATE_P, 0)
        # divide the signed daily excursion by one day to obtain the per-second slope.
        return (
            bound * (2.0 * ul - 1.0) / SECONDS_PER_24H,
            0.0,
        )
    raise ValueError("mode must be one of 'none', 'linear', 'worst_linear', 'random_walk'")

drift_from_24h_bound = physics_drift_coefficients_from_daily_bound


# Realized laser lines for B worlds and L lines, SI.
# build with `build` or `from_plant_params`.
@dataclass
class LaserHw:

    B: int
    L: int
    dt_s: float                  # plant tick, s
    lines: LineTable
    f0_hz: np.ndarray            # (B, L) grid + static error, Hz
    p0_w: np.ndarray             # (B, L) power at the module output, W
    f_rate_hz_per_s: np.ndarray  # (B, L) linear frequency drift, Hz/s
    p_rate_per_s: np.ndarray     # (B, L) linear relative power drift, 1/s
    f_rw_hz_per_rt_s: np.ndarray  # (B, L) frequency random walk, Hz/sqrt(s)
    p_rw_per_rt_s: np.ndarray    # (B, L) relative power random walk, 1/sqrt(s)
    rho_f: np.ndarray            # (B,) variance fraction of the frequency walk shared by a module's lines
    rho_p: np.ndarray            # (B,) the same for the power walk
    rin_per_hz: np.ndarray       # (B,) one-sided RIN, 1/Hz
    grid_s: float = DRIFT_GRID_S_DEFAULT   # Brownian grid period, scenario s
    depth: int = LEVY_DEPTH                # Levy construction depth (2^depth grid steps)
    tune_lsb_hz: float = 0.0               # frequency step per laser.tune code, Hz

    # build the laser lines of B worlds from their settings (plant tick dt_s, s - line table `lines`).
    # power_w, static_error_hz and the drift coefficients broadcast to (B, L) (1-D of length L - per line - of length B - per world).
    # rho_f, rho_p (the shared variance fraction per module - 0 = independent lines, 1 = the module drifts as one) and rin_per_hz (one-sided, 1/Hz - 10^(dB/10)) are per world.
    # axes - B = simulated worlds, L = laser lines.
    @classmethod
    def assembly_laser_hardware(
        cls: type[LaserHw],  # cls = LaserHw (mixed units) - realized optical source settings - type type[LaserHw]
        B: int,  # B = B (1) - number of simulated devices - type int scalar
        dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
        lines: LineTable,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable
        *,
        power_w: ArrayLike,  # power_w = P_0 (W) - nominal optical power before scenario disturbances - type array-like, broadcast to (B,L)
        static_error_hz: ArrayLike = 0.0,  # static_error_hz = Delta_f_static (Hz) - time-independent device frequency error - type array-like, broadcast to (B,L)
        f_rate_hz_per_s: ArrayLike = 0.0,  # f_rate_hz_per_s = df/dt (Hz/s) - deterministic frequency drift rate - type array-like, broadcast to (B,L)
        p_rate_per_s: ArrayLike = 0.0,  # p_rate_per_s = dP_rel/dt (1/s) - deterministic fractional power drift rate - type array-like, broadcast to (B,L)
        f_rw_hz_per_rt_s: ArrayLike = 0.0,  # f_rw_hz_per_rt_s = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type array-like, broadcast to (B,L)
        p_rw_per_rt_s: ArrayLike = 0.0,  # p_rw_per_rt_s = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type array-like, broadcast to (B,L)
        rho_f: ArrayLike = 0.0,  # rho_f = rho (1) - fraction of random walk variance common to the module - type array-like, broadcast to (B,)
        rho_p: ArrayLike = 0.0,  # rho_p = rho (1) - fraction of random walk variance common to the module - type array-like, broadcast to (B,)
        rin_per_hz: ArrayLike = 0.0,  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type array-like, broadcast to (B,)
        grid_s: float = DRIFT_GRID_S_DEFAULT,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
        depth: int = LEVY_DEPTH,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
        tune_lsb_hz: float = 0.0,  # tune_lsb_hz = g_tune (Hz/code) - frequency step produced by one tuning code - type float scalar
    ) -> (
        LaserHw  # return = hardware (mixed units) - realized line grid and laser drift parameters - type LaserHw
    ):
        L = lines.n_lines
        rf = helper_broadcast_world_values(rho_f, B, "rho_f")
        rp = helper_broadcast_world_values(rho_p, B, "rho_p")
        # shared variance fractions must leave a nonnegative independent component.
        if np.any((rf < 0) | (rf > 1)) or np.any((rp < 0) | (rp > 1)):
            raise ValueError("rho_f and rho_p must be in [0, 1]")
        rin = helper_broadcast_world_values(rin_per_hz, B, "rin_per_hz")
        # noise spectral density cannot produce a negative variance.
        if np.any(rin < 0):
            raise ValueError("rin_per_hz must be >= 0 (linear 1/Hz)")
        # a positive grid period and bounded tree depth keep Brownian node indices representable.
        if not (grid_s > 0 and 1 <= int(depth) <= 60):
            raise ValueError("need grid_s > 0 and 1 <= depth <= 60")
        p0 = helper_broadcast_line_values(power_w, B, L, "power_w")
        # nominal source power must be nonnegative for every line.
        if np.any(p0 < 0):
            raise ValueError("power_w must be >= 0")
        # combine the common grid with static device errors before time-dependent drift.
        return cls(B=int(B), L=L, dt_s=float(dt_s), lines=lines,
                   f0_hz=lines.freq_hz[None, :] + helper_broadcast_line_values(static_error_hz, B, L, "static_error_hz"), p0_w=p0,
                   f_rate_hz_per_s=helper_broadcast_line_values(f_rate_hz_per_s, B, L, "f_rate_hz_per_s"),
                   p_rate_per_s=helper_broadcast_line_values(p_rate_per_s, B, L, "p_rate_per_s"),
                   f_rw_hz_per_rt_s=helper_broadcast_line_values(f_rw_hz_per_rt_s, B, L, "f_rw_hz_per_rt_s"),
                   p_rw_per_rt_s=helper_broadcast_line_values(p_rw_per_rt_s, B, L, "p_rw_per_rt_s"), rho_f=rf, rho_p=rp, rin_per_hz=rin,
                   grid_s=float(grid_s), depth=int(depth), tune_lsb_hz=float(tune_lsb_hz))

    build = assembly_laser_hardware

    # build laser settings from realized line frequencies, power, RIN, and optional tuning scale.
    # realize already includes static line offsets.
    # compute their difference from the nominal grid rather than drawing another static error.
    # drift settings remain keyword overrides because they have no schema keys.
    # lines defaults to LineTable.from_plant_params.
    @classmethod
    def assembly_laser_from_preset(
        cls: type[LaserHw],  # cls = LaserHw (mixed units) - realized optical source settings - type type[LaserHw]
        pp: PlantParams,  # pp = params (mixed units) - realized laser parameters and channel plan - type PlantParams
        lines: LineTable | None = None,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable or None
        **kw: object,  # kw = override (field units) - named hardware settings overriding the preset - type object
    ) -> (
        LaserHw  # return = hardware (mixed units) - realized line grid and laser drift parameters - type LaserHw
    ):
        laser_params = pp.laser
        # use a supplied line plan when the caller selects a subset of the realized optical grid.
        lines = LineTable.from_plant_params(pp) if lines is None else lines
        B = int(pp.batch)
        realized_frequencies_hz = np.asarray(laser_params.line_freq_hz, dtype=float)
        # subtract the unperturbed grid to isolate fabrication offset from later drift.
        static_offsets_hz = realized_frequencies_hz - lines.freq_hz[None, :]
        # older realized parameter records can omit the optional laser-tuning calibration.
        tune_lsb_hz = pp.values.get("laser.tune.lsb_hz") if hasattr(pp, "values") else None
        # carry the realized per-line drift and nominal powers into the hardware constructor.
        settings = dict(power_w=np.asarray(laser_params.power_w, dtype=float), static_error_hz=static_offsets_hz,
                    rin_per_hz=np.asarray(laser_params.rin_per_hz, dtype=float).reshape(-1),
                    tune_lsb_hz=float(np.asarray(tune_lsb_hz).reshape(-1)[0]) if tune_lsb_hz is not None else 0.0)
        settings.update(kw)
        return cls.build(B, float(pp.timing.dt_s), lines, **settings)

    from_plant_params = assembly_laser_from_preset


# Per-tick line frequencies and powers for B worlds (the Python state over laser_tick).
# Usage - -
# hw = LaserHw.build(B, 1e-6, g26_line_table().select('tx'), power_w=10e-3, rin_per_hz=10**(-14.5))
# bank = LaserBank(hw, scenario_seeds=rng.batch_seeds(3, B), time_compression=1.0)
# f_hz, p_w = bank.tick(k, enable=..., f_offset_hz=..., p_scale=..., tune_codes=...)
class LaserBank:

    # allocate reusable laser outputs and independent random-walk state for each simulated device.
    # axes - B = simulated worlds.
    def assembly_laser_bank(
        self: LaserBank,  # self = LaserBank (mixed units) - cached drift endpoints and line output buffers - type LaserBank
        hw: LaserHw,  # hw = hardware (mixed units) - realized line grid and laser drift parameters - type LaserHw
        scenario_seeds: ArrayLike,  # scenario_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
        noise_seeds: ArrayLike | None = None,  # noise_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
        time_compression: float = 1.0,  # time_compression = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    ) -> (
        None  # return = None - initialize caches and reusable line outputs - type None
    ):
        self.hw = hw
        B, L = hw.B, hw.L
        # time compression scales drift forward at the physical rate or faster.
        if not (time_compression >= 1.0 and math.isfinite(time_compression)):
            raise ValueError("time_compression must be finite and >= 1")
        self.tcomp = float(time_compression)
        M = hw.lines.n_lasers
        self.cache_j = np.full((B, 1), -1, np.int64)
        # each cached endpoint stores both walks for every line and module.
        self.w_lo = np.zeros((B, 2, L + M))
        self.w_hi = np.zeros((B, 2, L + M))
        self.f = np.zeros((B, L))
        self.p = np.zeros((B, L))
        self._en = np.ones((B, L), np.bool_)
        self._zero = np.zeros((B, L))
        # reusable identity factors leave frequency and power unchanged in an undisturbed scenario.
        self._one = np.ones((B, L))
        self.reset(scenario_seeds, noise_seeds)

    __init__ = assembly_laser_bank

    # reset drift and RIN keys and invalidate cached Brownian nodes.
    # scenario_seeds keys drift.
    # noise_seeds keys RIN and defaults to scenario_seeds when supplied.
    # fixed line frequencies and other realized device properties stay unchanged.
    # axes - B = simulated worlds.
    def cache_reset_laser_noise_paths(
        self: LaserBank,  # self = LaserBank (mixed units) - cached drift endpoints and line output buffers - type LaserBank
        scenario_seeds: ArrayLike | None = None,  # scenario_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
        noise_seeds: ArrayLike | None = None,  # noise_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - invalidate saved drift intervals and apply the requested noise seeds - type None
    ):
        B = self.hw.B
        # changing the scenario seed selects a new slow drift history.
        if scenario_seeds is not None:
            self.key_drift = assembly_world_stream_keys(scenario_seeds, B, rng.Stream.LASER_DRIFT)
            # with only one seed supplied the two noise sources still use distinct stream identifiers.
            if noise_seeds is None:
                noise_seeds = scenario_seeds
        # rekey intensity fluctuations independently when the caller supplies a noise seed.
        if noise_seeds is not None:
            self.key_rin = assembly_world_stream_keys(noise_seeds, B, rng.Stream.LASER_RIN)
        self.cache_j[:] = -1

    reset = cache_reset_laser_noise_paths

    # return line frequencies in Hz and powers in W for interval [k, k+1).
    # both arrays have shape (B, L) and reuse internal buffers.
    # copy them to retain the result.
    # enable is clipped to [0, 1] and scales power.
    # f_offset_hz adds a scenario frequency shift.
    # p_scale is a linear power multiplier — convert laser.power_delta_db with 10**(dB/10).
    # tune_codes adds tune_codes*hw.tune_lsb_hz.
    # time compression acts on slow drift, not on RIN.
    # axes - B = simulated worlds, L = laser lines.
    def physics_emit_tick(
        self: LaserBank,  # self = LaserBank (mixed units) - cached drift endpoints and line output buffers - type LaserBank
        k: int,  # k = k (ticks) - plant interval index - type int scalar
        enable: ArrayLike | None = None,  # enable = e (1) - gate for each emitted line - type array-like, broadcast to (B,L) or None
        f_offset_hz: ArrayLike | None = None,  # f_offset_hz = Delta_f (Hz) - scenario frequency step - type array-like, broadcast to (B,L) or None
        p_scale: ArrayLike | None = None,  # p_scale = s_P (1) - scenario power multiplier - type array-like, broadcast to (B,L) or None
        tune_codes: ArrayLike | None = None,  # tune_codes = c_tune (codes) - laser tuning register per line - type array-like, broadcast to (B,L) or None
        parallel: bool = False,  # parallel = parallel (1) - whether device updates use the parallel kernel - type bool scalar
    ) -> tuple[
        NDArray[np.float64],  # return[0] = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (B,L)
        NDArray[np.float64],  # return[1] = P (W) - emitted optical power written per line - type float64 ndarray, shape (B,L)
    ]:
        hw = self.hw
        B, L = hw.B, hw.L
        # an omitted scenario offset leaves the carrier frequency at the drifted grid value.
        frequency_offset_hz = self._zero if f_offset_hz is None else helper_broadcast_line_values(f_offset_hz, B, L, "f_offset_hz")
        # unit gain preserves the drifted optical power in the absence of a power step.
        power_scale = self._one if p_scale is None else helper_broadcast_line_values(p_scale, B, L, "p_scale")
        # without a gate all lines use the preallocated enabled mask.
        if enable is None:
            enabled_lines = self._en
        else:
            enable_fraction = np.clip(helper_broadcast_line_values(enable, B, L, "enable"), 0.0,
                1.0)   # bool -> 0/1 - a fraction scales the power
            enabled_lines = enable_fraction > 0.0
            # fractional enables represent a power ramp before the line reaches full output.
            if np.any((enable_fraction > 0.0) & (enable_fraction < 1.0)):
                # scale the optical power once for a partially enabled line.
                power_scale = power_scale * enable_fraction
        # convert the tuning register to hertz using the calibrated frequency step per code.
        tuning_offset_hz = self._zero if tune_codes is None else helper_broadcast_line_values(tune_codes, B, L,
            "tune_codes") * hw.tune_lsb_hz
        # select the execution path by device parallelism while preserving the same per-world noise draws.
        tick_kernel = laser_tick_par if parallel else laser_tick
        tick_kernel(np.int64(k), hw.dt_s, self.tcomp, hw.grid_s, hw.depth, hw.f0_hz, hw.p0_w, hw.f_rate_hz_per_s,
           hw.p_rate_per_s, hw.f_rw_hz_per_rt_s, hw.p_rw_per_rt_s, hw.rho_f, hw.rho_p, hw.lines.source_laser,
           hw.lines.n_lasers, hw.rin_per_hz, enabled_lines, frequency_offset_hz, power_scale, tuning_offset_hz,
               self.key_drift, self.key_rin, self.cache_j, self.w_lo,
           self.w_hi, self.f, self.p)
        return (
            self.f,
            self.p,
        )

    tick = physics_emit_tick

__all__ += [
    "assembly_interleaved_g26_grid",
    "assembly_duplex_l20_grid",
    "assembly_uniform_frequency_grid",
    "physics_brownian_path_at_node",
    "physics_emit_laser_lines_for_world",
    "physics_emit_laser_lines",
    "physics_emit_laser_lines_parallel",
    "physics_static_frequency_errors",
    "physics_drift_coefficients_from_daily_bound",
]
