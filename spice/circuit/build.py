# draw the eight-ring transmit bank as LTspice schematics made of ordinary circuit parts.
# run `.venv/bin/python spice/circuit/build.py` from the repository root.
# it writes tx8.asc (the bank), ring.asc (one ring), tap.asc (one ring at one laser line) and two study sheets.
# every number comes from the same Bank record as the reference netlists in spice/.
# spice/circuit/README.md explains each panel and lists what is exact and what is simplified.
# positions below are in units of 16 LTspice grid points.
# text on the sheets uses short sentences with one idea each. one text line is about 1.3 units high at size 2.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CIRCUIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CIRCUIT_DIR))
sys.path.insert(0, str(CIRCUIT_DIR.parent))

import generate  # noqa: E402
from asc import HIDE_NAME, HIDE_VALUE, Sheet, write_block_symbol  # noqa: E402

GRID = 16
STEP_RING = generate.HEATER_STEP_RING        # ring whose heater code steps in the default run
STEP_CODES = generate.HEATER_STEP_CODES      # size of that step (codes)
STEP_S = generate.HEATER_STEP_TICK * 1e-6    # time of that step (s)
ADC_PERIOD_S = 4.0e-6                        # monitor conversion period (s)
ADC_WINDOW_S = 2.0e-6                        # monitor integration window (s)
ADC_FULL_SCALE_V = 1.0                       # integrator voltage at full-scale current - chosen, the model fixes only the current
RUN_STOP_S = 3.0e-3                          # length of the default run of tx8.asc (s)
LIGHT_SPEED_M_PER_S = 299792458.0

# pins of the two hierarchical blocks, as (name, x, y, side) in units, in netlist order
TAP_BOX = (-6, -4, 6, 4)
TAP_PINS = [("in", -6, 0, "LEFT"), ("out", 6, 0, "RIGHT"), ("drop", -3, 4, "BOTTOM"), ("absorb", 3, 4, "BOTTOM"),
            ("shift0", -3, -4, "TOP"), ("shift1", 3, -4, "TOP")]
RING_BOX = (-14, -28, 14, 28)
RING_SIDE_PINS = [("mon", -9, -28, "TOP"), ("t_ring", 0, -28, "TOP"), ("detune", 9, -28, "TOP"),
                  ("code", -11, 28, "BOTTOM"), ("bias", -6, 28, "BOTTOM"), ("t_sub", 0, 28, "BOTTOM"),
                  ("reset", 6, 28, "BOTTOM"), ("sample", 11, 28, "BOTTOM")]


# pins of the ring block for a bank with n_lines laser lines, bus pins first.
def ring_pins(n_lines: int) -> list[tuple[str, int, int, str]]:
    bus = [(f"in{l}", RING_BOX[0], -21 + 6 * l, "LEFT") for l in range(n_lines)]
    bus += [(f"out{l}", RING_BOX[2], -21 + 6 * l, "RIGHT") for l in range(n_lines)]
    return bus + RING_SIDE_PINS


# a sheet whose methods take positions in units of 16 grid points.
class UnitSheet(Sheet):
    def w(self, *points):
        self.wire(*[(GRID * x, GRID * y) for x, y in points])

    def lab(self, at, name, port=None):
        self.label((GRID * at[0], GRID * at[1]), name, port)

    def gnd(self, at):
        self.ground((GRID * at[0], GRID * at[1]))

    # run a wire through the points and name the net at its last point.
    # end the wire with a horizontal piece - LTspice then writes the name upright.
    def tag(self, name, *points, port=None):
        self.w(*points)
        self.lab(points[-1], name, port)

    def p(self, symbol, name, value, at, pin=None, rotation=0, **more):
        if "pins" in more:
            more["pins"] = tuple((n, GRID * x, GRID * y) for n, x, y in more["pins"])
        placed = self.part(symbol, name, value, (GRID * at[0], GRID * at[1]), pin, rotation, **more)
        return {key: (x // GRID, y // GRID) for key, (x, y) in placed.items()}

    def say(self, at, text, size=3):
        self.note((GRID * at[0], GRID * at[1]), text, size)

    def spice(self, at, text, size=2):
        self.directive((GRID * at[0], GRID * at[1]), text, size)

    def box(self, x1, y1, x2, y2, title):
        self.frame(GRID * x1, GRID * y1, GRID * x2, GRID * y2)
        self.say((x1 + 2, y1 + 2), title, size=4)

    # a source that pushes its current into the node at `into`, drawn lying down with ground at the far end.
    # from_left puts the grounded end on the left.
    def feed(self, symbol, name, value, into, from_left=True, **more):
        pins = self.p(symbol, name, value, into, "-", 270 if from_left else 90, **more)
        self.gnd(pins["+"])
        return pins

    # a parallel R and C between a top rail and a bottom rail 7 units below it. returns the bottom rail height.
    def rc_cell(self, x_r, x_c, y_top, r_name, r_value, c_name, c_value):
        self.p("res", r_name, r_value, (x_r, y_top + 1), "A")
        self.p("cap", c_name, c_value, (x_c, y_top + 1), "A")
        self.w((x_r, y_top), (x_r, y_top + 1))
        self.w((x_r, y_top + 6), (x_r, y_top + 7))
        self.w((x_c, y_top), (x_c, y_top + 1))
        self.w((x_c, y_top + 5), (x_c, y_top + 7))
        return y_top + 7

    # an ideal amplifier with its inputs on the left. returns its pins.
    # the minus input and the minus output go to ground.
    def amplifier(self, name, gain, input_at):
        pins = self.p("e", name, gain, input_at, "P")
        self.w(pins["N"], (pins["N"][0], pins["-"][1]), pins["-"])
        self.gnd(pins["-"])
        return pins


# format a number for a sheet with enough digits to reproduce the reference.
def num(value: float) -> str:
    return f"{float(value):.12g}"


# format a number that is only shown beside a part, where six digits are plenty.
def short(value: float) -> str:
    return f"{float(value):.6g}"


# parameters that every ring shares go on the top sheet as .param lines. the rest go on each ring instance.
# returns ({shared name: value}, [per-ring {name: value}]).
def split_ring_parameters(bank: generate.Bank) -> tuple[dict[str, float], list[dict[str, float]]]:
    ring = dict(bank.ring)
    unsupported = {
        "a loss that depends on temperature": np.any(ring["ctr"] != 0) or np.any(ring["cth"] != 0),
        "a tuning law expanded away from the reference temperature": np.any(ring["t0"] != ring["tref"]),
        "a junction exponent other than one half": np.any(ring["mj"] != 0.5),
        "a reference bias other than zero": np.any(ring["depref"] != 0),
        "a one-sided data driver": np.any(bank.driver["centered"] != 1),
    }
    found = [name for name, present in unsupported.items() if present]
    if found:
        raise NotImplementedError(f"the circuit view does not cover: {', '.join(found)}")
    # the junction shift per unit depletion is proportional to the cold resonance wavelength
    ring["kjn"] = ring.pop("kj") / ring["lamres"]
    for name in ("ctr", "cth", "t0", "mj", "depref"):
        ring.pop(name)
    shared = {name: float(values[0]) for name, values in ring.items() if np.allclose(values, values[0], rtol=1e-12)}
    per_ring = [{name: float(values[n]) for name, values in ring.items() if name not in shared}
                for n in range(bank.n_rings)]
    return shared, per_ring


# the thermal cells of the circuit view, read from the plant's lag list.
# own cells are shared by all rings. the substrate cells differ for each pair of rings.
def thermal_cells(bank: generate.Bank) -> dict:
    lags: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for source, observer, gain, tau in zip(bank.lag_source_node, bank.lag_observer_node, bank.lag_gain_k_per_w,
                                           bank.lag_tau_s):
        # nine digits are enough to tell paths apart and hide rounding in the last place
        lags.setdefault((source, observer), []).append((float(f"{gain:.9g}"), float(f"{tau:.9g}")))

    def own(source: str, observer: str, n: int) -> list[tuple[float, float]]:
        return sorted(lags[(f"{source}{n}", f"{observer}{n}")], key=lambda cell: cell[1])

    body = own("p_heater", "t_ring", 0)
    core = [cell for cell in own("p_abs", "t_ring", 0) if cell not in body]
    heater_node = [cell for cell in own("p_heater", "t_heater", 0) if cell not in body]
    for n in range(bank.n_rings):
        # the star network of the ring sheet holds only if every ring has this exact structure
        same = (own("p_heater", "t_ring", n) == body and own("p_abs", "t_heater", n) == body
                and own("p_abs", "t_ring", n) == sorted(body + core, key=lambda cell: cell[1])
                and own("p_junction", "t_ring", n) == own("p_abs", "t_ring", n)
                and own("p_heater", "t_heater", n) == sorted(body + heater_node, key=lambda cell: cell[1]))
        if not same or len(core) != 1 or len(heater_node) != 1:
            raise NotImplementedError("the plant's own-ring heat paths are not the star network of the circuit view")
    substrate = []
    for victim in range(bank.n_rings):
        row = {"neighbours": {}, "aggressor": lags[("p_aggr", f"t_ring{victim}")][0]}
        for source in range(bank.n_rings):
            if source == victim:
                continue
            (cell,) = lags[(f"p_heater{source}", f"t_ring{victim}")]
            if lags[(f"p_abs{source}", f"t_ring{victim}")] != [cell] or \
                    lags[(f"p_heater{source}", f"t_heater{victim}")] != [cell]:
                raise NotImplementedError("a neighbour heats the ring and its heater through different paths")
            row["neighbours"][source] = cell
        drivers = [lags[(f"p_driver{source}", f"t_ring{victim}")][0] for source in range(bank.n_rings)]
        # every driver dissipates the same steady power, so one cell with the summed gain gives the same settled rise
        row["drivers"] = (sum(gain for gain, _ in drivers), drivers[victim][1])
        substrate.append(row)
    die = {cell for (source, observer), cells in lags.items() if observer == "t_die0" for cell in cells}
    if len(die) != 1:
        raise NotImplementedError("the die sensor does not see every heat source through one path")
    return {"body": body, "core": core[0], "heater_node": heater_node[0], "substrate": substrate, "die": die.pop()}


# one ring at one laser line - a current divider. the current is light power, 1 A for 1 W.
def draw_tap() -> Sheet:
    s = UnitSheet()
    s.say((0, -44), "tap - one ring and one laser line", size=5)
    s.say((0, -37), """a current on this sheet is light power. 1 A = 1 W.
the light of one laser line comes in at `in`.
the light divides between four paths. the four resistors set the shares.
only Rthrough changes with tuning.
on resonance, Rthrough is large. most light then goes to the other three paths.
far from resonance, Rthrough is small. almost all light stays on the bus.""")
    s.tag("in", (12, 20), (0, 20), port="In")
    sense = s.p("voltage", "Vsense", "0", (12, 20), "+")
    s.gnd(sense["-"])
    s.say((4, 28), "ammeter (0 V).\nit measures the\nlight that comes in.")
    for bit, y in ((0, 0), (1, 44)):
        s.say((34, y - 10), f"data bit {bit}", size=4)
        s.feed("f", f"Fbit{bit}", f"Vsense {{share{bit}}}", (36, y))
        s.w((36, y), (102, y))
        for stem, x, net, role in (("drop", 46, "drop", "to the monitor"), ("absorb", 64, "absorb", "becomes heat"),
                                   ("scatter", 82, None, "is lost")):
            pins = s.p("res", f"R{stem}{bit}", f"{{r{stem}{bit}}}", (x, y), "A")
            if net is None:
                s.gnd(pins["B"])
            else:
                s.tag(net, pins["B"], (x, y + 8), (x + 3, y + 8), port="Out" if bit == 1 else None)
            s.say((x - 3, y + 10), role)
        through = s.p("res", f"Rthrough{bit}", f"R=rthrough{bit}(V(shift{bit}))", (102, y), "B", 90)
        s.w(through["A"], (122, y), (122, 22))
        s.say((98, y - 6), "stays on the bus")
    s.tag("out", (122, 22), (130, 22), port="Out")
    for bit, y in ((0, 38), (1, 43)):
        s.tag(f"shift{bit}", (6, y), (0, y), port="In")
    s.say((0, 62), """shift0 and shift1 show how far the ring is tuned, for data bit 0 and data bit 1. 1 V = 1 nm.
the data switches the ring between these two states, 50e9 times each second.
the model uses the time average. Fbit1 takes the share `rho` of the light. Fbit0 takes the remainder.
Fbit0 and Fbit1 copy the current of Vsense. thus a ring farther along the bus cannot change this ring.
the resistor values have no unit. only their ratios are important.""")
    s.say((140, -37), """values on this sheet
   lam            wavelength of this laser line (m)
   lamres, neff   cold resonance wavelength and index of this ring
   phi            phase of the light after one turn in the ring
                  the ring is on resonance when phi is a multiple of 2*pi
   kt, kd         share of the power that crosses the bus coupler and the drop coupler
   t1, t2         field that stays in the ring at each coupler
   a0, a1         field that remains after one turn, for data bit 0 and 1
   eta0, eta1     share of the lost light that becomes heat
tx8.asc holds the values that have no line here.""")
    s.spice((140, -17), """.param xl={lam-shref*1e-9} dl={xl-lamres}
.param phi0={2*pi*(neff+(neff-ng)*dl/lamres-0.5*dng*dl*dl/lamres)*len/xl}
.param kphi={2*pi*(ng+dng*dl)*len/(xl*xl)*1e-9}
.param kt={k2t*exp(dk2t*(lam-lamres))} kd={k2d*exp(dk2d*(lam-lamres))}
.param t1={sqrt(1-kt)} t2={sqrt(1-kd)}
.param gl0={kt*(1-t2*t2*a0*a0-kd*a0)} gl1={kt*(1-t2*t2*a1*a1-kd*a1)}
.param rdrop0={1/(kt*kd*a0)} rabsorb0={1/(eta0*gl0)} rscatter0={1/((1-eta0)*gl0)}
.param rdrop1={1/(kt*kd*a1)} rabsorb1={1/(eta1*gl1)} rscatter1={1/((1-eta1)*gl1)}
.param share0={(1-rho)*tin} share1={rho*tin}
.func gthrough(s,a) {(t1-t2*a)**2+4*t1*t2*a*sin(0.5*(phi0+kphi*(s-shref)))**2}
.func rthrough0(s) {1/gthrough(s,a0)}
.func rthrough1(s) {1/gthrough(s,a1)}""")
    s.say((140, 2), """the exact ring equation, as three conductances
   drop      kt*kd*a
   lost      kt*(1 - t2^2*a^2 - kd*a)      heat takes the share eta. scatter takes the remainder.
   through   (t1 - t2*a)^2 + 4*t1*t2*a*sin(phi/2)^2
phi = phi0 + kphi*(shift - shref). this line is exact at the lock point and near it.
study_ring_rlc.asc shows the same resonance as an RLC circuit.""")
    return s


# one ring - heater, heat flow, resonance shift, light, monitor and modulator.
def draw_ring(bank: generate.Bank, per_ring_names: list[str]) -> Sheet:
    s = UnitSheet()
    s.say((0, -18), "ring - one microring modulator", size=5)
    s.say((0, -11), "follow the loop - 1 heater, 2 heat flow, 3 resonance shift, 4 light, 5 monitor. panel 6 adds the data.\n"
                    "the light that the ring absorbs is also heat. it goes back into panel 2. this makes a fast loop inside the ring.")

    # 1 heater
    s.box(0, 0, 100, 76, "1  heater")
    s.say((2, 8), "Edac changes the code into a voltage, 0 V to 1.6 V.\n"
                  "the voltage heats the resistor Rheater.\n"
                  "Rheater increases 0.14 % for each kelvin. thus a hot heater takes less power.\n"
                  "Bpower in panel 2 puts the heater power (V x I) into the heat network.")
    dac = s.amplifier("Edac", "{vfs/65535}", (16, 42))
    s.tag("code", dac["P"], (4, 42), port="In")
    meter = s.p("voltage", "Vheater_i", "0", (40, 41), "+", 270)
    s.w(dac["+"], meter["+"])
    heater = s.p("res", "Rheater", "R=rheater(V(t_heater))", (68, 41), "A")
    s.w(meter["-"], heater["A"])
    s.gnd(heater["B"])
    s.lab((56, 41), "v_heater")
    s.say((12, 52), "DAC")
    s.say((38, 47), "ammeter (0 V)")
    s.say((62, 52), "heater resistor")
    s.spice((2, 68), ".func rheater(t) {r0h*(1+tcr*(t-trefh))}")

    # 2 heat flow
    s.box(104, 0, 248, 76, "2  heat flow")
    s.say((106, 8), "voltage is temperature and current is heat. 1 V = 1 K and 1 A = 1 W.\n"
                    "each R with its C is one delay of the heat. R is in K/W. the delay is R x C.\n"
                    "light heats the ring core first. heater power starts at the heater.\n"
                    "the two paths then go together to the substrate, `t_sub`.")
    y_top, y_body = 36, 43
    s.say((112, 22), "light that the ring absorbs")
    s.feed("f", "Flight", "Vabsorb 1", (126, 28))
    s.feed("bi", "Bdata", "I=pdata(V(v_bit1),V(v_bit0))", (126, 44))
    s.say((112, 50), "heat from the data switching")
    s.w((126, 28), (134, 28), (134, y_top))
    s.w((126, 44), (134, 44), (134, y_top), (170, y_top))
    s.rc_cell(154, 170, y_top, "Rcore", "{rcore}", "Ccore", "{ccore}")
    s.tag("t_ring", (142, y_top), (142, y_top - 4), (146, y_top - 4), port="Out")
    s.rc_cell(196, 212, y_top, "Rhtr", "{rhn}", "Chtr", "{chn}")
    s.feed("bi", "Bpower", "I=V(v_heater)*I(Vheater_i)", (230, y_top), from_left=False)
    s.w((196, y_top), (230, y_top))
    s.say((218, y_top - 9), "heater power")
    s.tag("t_heater", (220, y_top), (220, y_top - 4), (216, y_top - 4))
    s.w((154, y_body), (212, y_body))
    s.lab((162, y_body), "t_body")
    y = y_body
    for index in range(1, 4):
        y = s.rc_cell(174, 190, y, f"Rbody{index}", f"{{rb{index}}}", f"Cbody{index}", f"{{cb{index}}}")
        s.w((174, y), (190, y))
    s.tag("t_sub", (182, y), (182, y + 4), (188, y + 4), port="BiDir")
    collector = s.p("voltage", "Vabsorb", "0", (112, 62), "+")
    s.gnd(collector["-"])
    s.tag("absorb", (112, 62), (112, 59), (116, 59))
    s.say((126, 60), "ammeter (0 V). the absorbed\nlight of all eight taps.")
    s.spice((106, 71), ".func pdata(u,v) {traffic*kq*(sqrt(1+u/vbi)-sqrt(1+v/vbi))*(u-v)}")

    # 3 resonance shift
    s.box(252, 0, 376, 76, "3  resonance shift")
    s.say((254, 8), "heat and junction voltage move the resonance. 1 V = 1 nm.\n"
                    "the sources are in series. thus their shifts add.\n"
                    "Bshift_heat - warm silicon slows the light. about 0.065 nm for each kelvin.\n"
                    "Bshift_bit0, Bshift_bit1 - the junction voltage of each data bit adds a small shift.")
    heat_shift = s.p("bv", "Bshift_heat", "V=sheat(V(t_ring))", (296, 48), "+")
    s.gnd(heat_shift["-"])
    s.w((268, 48), (324, 48))
    s.lab((310, 48), "shift_heat")
    for bit, x in ((0, 268), (1, 324)):
        junction = s.p("bv", f"Bshift_bit{bit}", f"V=sbit(V(v_bit{bit}))", (x, 40), "-")
        s.w(junction["-"], (x, 48))
        s.tag(f"shift{bit}", junction["+"], (x, 31), (x + 4, 31))
    probe = s.p("bv", "Bdetune", "V=dpm(V(shift0),V(shift1))", (352, 48), "+", lines={"SpiceLine": "tripdv=1e9 tripdt=1p"})
    s.gnd(probe["-"])
    s.tag("detune", (352, 48), (352, 44), (356, 44), port="Out")
    s.say((340, 56), "probe. detuning in pm.\n0 = the ring is on its laser line.")
    s.spice((254, 62), """.func sheat(t) {s0*1e9*((t-tref)+0.5*beta*(t-tref)*(t-tref))}
.func sbit(v) {lamres*kjn*1e9*dep(v)}
.func dpm(u,v) {1000*(0.5*(u+v)-shres)}
.param xo={lamown-shref*1e-9} do={xo-lamres} ko={2*pi*(ng+dng*do)*len/(xo*xo)*1e-9}
.param po={2*pi*(neff+(neff-ng)*do/lamres-0.5*dng*do*do/lamres)*len/xo} shres={shref-atan2(sin(po),cos(po))/ko}""")

    # 4 light
    rows = (bank.n_lines + 1) // 2
    y_light = 80
    s.box(0, y_light, 150, y_light + 22 + 26 * rows, "4  light")
    s.say((2, y_light + 8), "the ring takes light from each of the eight laser lines.\n"
                            "each tap is a current divider. open tap.asc to see it.\n"
                            "all drop-port light goes to the wire `drop`. all absorbed light goes to the wire `absorb`.")
    passed = " ".join(f"{name}={{{name}}}" for name in per_ring_names if name != "lamown")
    for line in range(bank.n_lines):
        cx, yc = 38 + 74 * (line // rows), y_light + 30 + 26 * (line % rows)
        pins = s.p("tap", f"Xline{line}", None, (cx - 6, yc), "in", pins=[(n, x, y) for n, x, y, _ in TAP_PINS],
                   lines={"SpiceLine": f"lam={{lam{line}}} {passed}"})
        s.tag(f"in{line}", pins["in"], (cx - 18, yc), port="In")
        s.tag(f"out{line}", pins["out"], (cx + 18, yc), port="Out")
        for pin, side in (("shift0", -1), ("shift1", 1)):
            x, y = pins[pin]
            s.tag(pin, (x, y), (x, y - 3), (x + 5 * side, y - 3))
        for pin, side in (("drop", -1), ("absorb", 1)):
            x, y = pins[pin]
            s.tag(pin, (x, y), (x, y + 3), (x + 5 * side, y + 3))

    # 5 monitor
    s.box(154, y_light, 376, y_light + 70, "5  monitor")
    s.say((156, y_light + 8), "Fphoto is the photodiode. it changes drop-port light into current, `resp` amps for each watt.\n"
                              "Sreset keeps Cint empty. then Sreset opens for 2 us, and the current fills Cint.\n"
                              "Ssample then copies the voltage of Cint to Chold. this occurs every 4 us.\n"
                              "Ecode changes the voltage of Chold into a 16-bit code.")
    y = y_light + 44
    drop_meter = s.p("voltage", "Vdrop", "0", (164, y), "+")
    s.gnd(drop_meter["-"])
    s.tag("drop", (164, y), (164, y - 3), (168, y - 3))
    s.say((158, y + 9), "ammeter (0 V).\nthe drop-port light\nof all eight taps.")
    s.feed("f", "Fphoto", "Vdrop {resp}", (196, y - 7))
    s.feed("bi", "Bdark", "I=idark_at(V(t_sub))", (196, y + 7))
    s.say((186, y + 13), "dark current")
    s.w((196, y - 7), (204, y - 7), (204, y))
    s.w((196, y + 7), (204, y + 7), (204, y), (268, y))
    s.lab((212, y), "v_int")
    integrator = s.p("cap", "Cint", "{cint}", (226, y), "A")
    s.gnd(integrator["B"])
    reset = s.p("sw", "Sreset", "SWM", (248, y), "A")
    s.gnd(reset["B"])
    s.w(reset["NC-"], (242, y + 1), (242, y + 2))
    s.gnd((242, y + 2))
    s.tag("reset", reset["NC+"], (245, y + 12), (241, y + 12), port="In")
    buffer = s.amplifier("Ebuffer", "1", (268, y))
    sample = s.p("sw", "Ssample", "SWM", (292, y - 1), "A", 270, hide=(HIDE_VALUE,))
    s.w(buffer["+"], sample["A"])
    s.w(sample["NC-"], (293, y + 3))
    s.gnd((293, y + 3))
    s.tag("sample", sample["NC+"], (296, y + 12), (300, y + 12), port="In")
    hold = s.p("cap", "Chold", "{chold}", (314, y - 1), "A")
    s.gnd(hold["B"])
    s.lab((324, y - 1), "v_hold")
    code = s.amplifier("Ecode", "{65535/vfsadc}", (336, y - 1))
    s.w(sample["B"], code["P"])
    s.tag("mon", code["+"], (339, y - 7), (344, y - 7), port="Out")
    s.spice((156, y_light + 65), ".func idark_at(t) {idark*exp(-eak*(1/t-1/tdark))}")

    # 6 modulator
    y_mod = y_light + 74
    s.box(154, y_mod, 376, y_mod + 52, "6  modulator")
    s.say((156, y_mod + 8), "Djunction is the PN junction in the ring. the bias holds it in reverse.\n"
                            "at this time scale, no current flows. the junction only sets a voltage.\n"
                            "the data switches the junction between two voltages. the model keeps them as two DC levels.\n"
                            "v_bit1 is the junction voltage for a 1. v_bit0 is the junction voltage for a 0.\n"
                            "study_modulator.asc drives the same diode at 50 Gb/s.")
    y = y_mod + 36
    series = s.p("res", "Rseries", "{rsj}", (170, y), "B", 90)
    s.tag("bias", series["B"], (160, y), port="In")
    s.w(series["A"], (250, y))
    s.lab((186, y), "v_junction")
    high = s.p("voltage", "Vbit1", "{swing/2}", (212, y), "-")
    s.tag("v_bit1", high["+"], (212, y - 8), (216, y - 8))
    low = s.p("voltage", "Vbit0", "{swing/2}", (212, y), "+")
    s.tag("v_bit0", low["-"], (212, y + 8), (216, y + 8))
    diode = s.p("diode", "Djunction", "DJ", (250, y), "-", 90)
    s.gnd(diode["+"])
    return s


# the bank - lasers, bus, eight rings, the substrate between them and the shared sources.
def draw_bank(bank: generate.Bank, shared: dict[str, float], per_ring: list[dict[str, float]], cells: dict) -> Sheet:
    s = UnitSheet()
    n_rings, n_lines = bank.n_rings, bank.n_lines
    pitch, first, centre_y = 48, 90, 40
    bus_y = [centre_y - 21 + 6 * line for line in range(n_lines)]
    right_edge = first + pitch * (n_rings - 1) + RING_BOX[2]
    s.say((0, -44), "tx8 - eight microring modulators on one bus", size=6)
    s.say((0, -34), f"""how to use this sheet
1. click Run. the simulation takes about 30 seconds.
2. click a wire to plot it. try t_ring{STEP_RING} (K), detune{STEP_RING} (pm) and mon{STEP_RING} (code).
3. right-click a ring block. then open its schematic.""", size=4)
    s.say((190, -34), f"""what you see
- the eight horizontal wires are the eight laser lines on the bus.
- a current on these wires is light power. 1 A = 1 W.
- each ring block is one microring modulator with its heater and its monitor.
- at the start, all rings are locked. at {num(STEP_S * 1e6)} us, the heater code of ring {STEP_RING} increases by {STEP_CODES}.""", size=4)

    pins_table = ring_pins(n_lines)
    for line in range(n_lines):
        s.feed("current", f"Ilaser{line}", "{plaser}", (first - 30, bus_y[line]), hide=(HIDE_VALUE,))
        s.w((first - 30, bus_y[line]), (first + RING_BOX[0], bus_y[line]))
        s.say((first - 62, bus_y[line] - 1), f"line {line}   {bank.line_wavelength_m[line] * 1e9:.1f} nm")
        receiver = s.p("voltage", f"Vout{line}", "0", (right_edge + 16, bus_y[line]), "+", 270, hide=(HIDE_VALUE,))
        s.gnd(receiver["-"])
        s.w((right_edge, bus_y[line]), receiver["+"])
    s.say((first - 62, bus_y[-1] + 5), f"lasers. each source supplies\n{bank.line_power_w[0] * 1e3:.3f} mW to the bus.")
    s.say((right_edge + 12, bus_y[-1] + 5), "ammeters (0 V).\nI(Vout3) is the light that\nremains on line 3.")

    for position, n in enumerate(bank.bus_order):
        cx = first + pitch * position
        spice_line = " ".join(f"{name}={num(value)}" for name, value in per_ring[n].items())
        pins = s.p("ring", f"Xring{n}", None, (cx + RING_BOX[0], bus_y[0]), "in0",
                   pins=[(name, x, y) for name, x, y, _ in pins_table],
                   lines={"SpiceLine": f"{spice_line} lamown={{lam{bank.ring_to_line[n]}}}"})
        if position + 1 < n_rings:
            for line in range(n_lines):
                s.w(pins[f"out{line}"], (cx + pitch + RING_BOX[0], bus_y[line]))
        for pin in ("mon", "t_ring", "detune"):
            x, y = pins[pin]
            s.tag(f"{pin}{n}", (x, y), (x, y - 4), (x + 3, y - 4))
        for pin, side in (("bias", 1), ("reset", -1), ("sample", 1)):
            x, y = pins[pin]
            s.tag(pin, (x, y), (x, y + 4), (x + 3 * side, y + 4))
        x, y = pins["code"]
        code = s.p("voltage", f"Vcode{n}", f"{{code{n}}}", (x, y + 10), "+")
        s.w((x, y), code["+"])
        if n == STEP_RING:
            s.tag("code_step", code["-"], (x, y + 18), (x - 4, y + 18))
        else:
            s.gnd(code["-"])
        # the ring's heat leaves through an ammeter into a buffer that holds the substrate temperature
        meter = s.p("voltage", f"Vheat{n}", "0", (cx, y + 20), "+")
        s.w(pins["t_sub"], meter["+"])
        buffer = s.p("e", f"Esub{n}", "1", meter["-"], "+")
        s.w(buffer["N"], (cx - 3, buffer["-"][1]), buffer["-"])
        s.tag("heat_return", buffer["-"], (cx, buffer["-"][1] + 3), (cx + 4, buffer["-"][1] + 3))
        s.tag(f"t_under{n}", buffer["P"], (cx - 10, buffer["P"][1]))
    y_note = bus_y[0] + 28 + 21 + 26
    s.say((first - 62, y_note - 20), "Vcode - the heater code\nof the ring.")
    s.say((first - 62, y_note - 12), "Vheat - ammeter (0 V).\nthe heat that leaves the ring.")
    s.say((first - 62, y_note - 4), "Esub - holds the base of the ring\nat the temperature `t_under`.")

    # the substrate matrix - row = the spot under one ring, column = the heat source
    x0, y0, column, row_pitch = first, 150, 16, 30
    sources = [f"ring {n}" for n in range(n_rings)] + ["data drivers", "aggressor"]
    s.say((x0 - 30, y0 - 34), "substrate - how the rings heat each other", size=5)
    s.say((x0 - 30, y0 - 27), """each row is the place under one ring. read a row from left to right.
the row starts at the package temperature, `t_base`. each cell adds the temperature rise from one heat source.
the row ends at `t_under`. that is the temperature under the ring.
in each cell, the F source copies the heat of the source. R is in K/W. the delay of the heat is R x C.
a ring is not in its own row. the ring sheet contains the heat of the ring itself.""")
    for index, title in enumerate(sources):
        s.say((x0 + column * index + 3, y0 - 9), title)
    for victim in range(n_rings):
        y = y0 + row_pitch * victim
        row = cells["substrate"][victim]
        s.say((x0 - 30, y - 1), f"under ring {victim}")
        s.tag("t_base", (x0, y), (x0 - 6, y))
        for index in range(len(sources)):
            xl = x0 + column * index
            if index == victim:
                s.w((xl, y), (xl + column, y))
                continue
            if index < n_rings:
                control, (gain, tau), tag = f"Vheat{index} 1", row["neighbours"][index], f"{victim}_{index}"
            elif index == n_rings:
                control, (gain, tau), tag = "Vdrivers 1", row["drivers"], f"{victim}_d"
            else:
                control, (gain, tau), tag = "Vaggressor 1", row["aggressor"], f"{victim}_a"
            s.w((xl, y), (xl, y + 16))
            s.w((xl + column, y), (xl + column, y + 16))
            source = s.p("f", f"Fx{tag}", control, (xl + 11, y), "-", 270, hide=(HIDE_NAME,))
            s.w((xl, y), source["+"])
            s.w(source["-"], (xl + column, y))
            resistor = s.p("res", f"Rx{tag}", short(gain), (xl + 6, y + 8), "B", 90, hide=(HIDE_NAME,))
            s.w((xl, y + 8), resistor["B"])
            s.w(resistor["A"], (xl + column, y + 8))
            capacitor = s.p("cap", f"Cx{tag}", short(tau / gain), (xl + 6, y + 16), "B", 90, hide=(HIDE_NAME,))
            s.w((xl, y + 16), capacitor["B"])
            s.w(capacitor["A"], (xl + column, y + 16))
        x_end = x0 + column * len(sources)
        s.tag(f"t_under{victim}", (x_end, y), (x_end + 6, y))

    # shared sources
    xs, ys = x0 + column * len(sources) + 40, y0
    s.say((xs, ys - 34), "shared sources", size=5)
    rows = [
        ("Vt_base", "{tbase0}", "t_base", "temperature of the package (K)."),
        ("Vbias", "{vbias}", "bias", "junction bias of all rings (V)."),
        ("Vcode_step", f"PULSE(0 {STEP_CODES} {num(STEP_S)} 1n 1n 1 2)", "code_step",
         f"step of the heater code of ring {STEP_RING}.\nto step a different ring, move the label `code_step` to its Vcode."),
        ("Vreset", "PULSE(1 0 {tadc-twin-25n} 10n 10n {twin+10n} {tadc})", "reset",
         "clock of the monitors. high = empty the integrators."),
        ("Vsample", "PULSE(0 1 {tadc-135n} 10n 10n 100n {tadc})", "sample",
         "clock of the monitors. high = copy the integrator to the hold capacitor."),
        ("Vheat_total", "0", "heat_return", "ammeter (0 V). all heat of the bank returns here (W)."),
    ]
    for index, (name, value, net, comment) in enumerate(rows):
        y = ys + 16 * index
        pins = s.p("voltage", name, value, (xs + 6, y), "+")
        s.gnd(pins["-"])
        s.tag(net, pins["+"], (xs + 6, y - 3), (xs + 2, y - 3))
        s.say((xs + 14, y - 6), comment)
    for index, (name, meter, value, comment) in enumerate((
            ("Idrivers", "Vdrivers", "{traffic*pdrv}", "heat of each data driver (W). Vdrivers is its ammeter."),
            ("Iaggressor", "Vaggressor", "0",
             "aggressor heater near ring 0 (W). Vaggressor is its ammeter.\nto use it, set the value to PULSE(0 20m 1m 1u 1u 1 2)."))):
        y = ys + 16 * (len(rows) + index) + 2
        s.feed("current", name, value, (xs + 11, y))
        sense = s.p("voltage", meter, "0", (xs + 22, y), "+", 270)
        s.w((xs + 11, y), sense["+"])
        s.tag("heat_return", sense["-"], (xs + 32, y))
        s.say((xs + 40, y - 3), comment)
    y = ys + 16 * (len(rows) + 2) + 6
    s.say((xs, y - 8), "die sensor - all heat of the bank warms the die through one slow cell.")
    s.tag("t_base", (xs + 6, y), (xs, y))
    s.w((xs + 6, y), (xs + 6, y + 16))
    s.w((xs + 22, y), (xs + 22, y + 16))
    source = s.p("f", "Fdie", "Vheat_total 1", (xs + 17, y), "-", 270)
    s.w((xs + 6, y), source["+"])
    s.w(source["-"], (xs + 22, y))
    resistor = s.p("res", "Rdie", short(cells["die"][0]), (xs + 12, y + 8), "B", 90)
    s.w((xs + 6, y + 8), resistor["B"])
    s.w(resistor["A"], (xs + 22, y + 8))
    capacitor = s.p("cap", "Cdie", short(cells["die"][1] / cells["die"][0]), (xs + 12, y + 16), "B", 90)
    s.w((xs + 6, y + 16), capacitor["B"])
    s.w(capacitor["A"], (xs + 22, y + 16))
    s.tag("t_die", (xs + 22, y), (xs + 28, y))

    # parameters and run settings
    named_cells = {"core": cells["core"], "hn": cells["heater_node"],
                   **{f"b{index}": cell for index, cell in enumerate(cells["body"], start=1)}}
    thermal = {}
    for name, (gain, tau) in named_cells.items():
        thermal[f"r{name}"], thermal[f"c{name}"] = gain, tau / gain
    monitor_full_scale_a = bank.monitor["lsb"][0] * bank.monitor["full"][0]
    lock_shift_nm = [1e9 * (shared["s0"] * ((t - shared["tref"]) + 0.5 * shared["beta"] * (t - shared["tref"]) ** 2))
                     for t in bank.lock["t_ring_k"]]
    # the phase is made linear around the shift that the rings hold when locked
    junction_shift_nm = 1e9 * mean_junction_shift_m(bank, {**shared, **per_ring[0]})
    groups = {
        "laser lines - wavelength (m) and power at the chip input (W)":
            {**{f"lam{l}": bank.line_wavelength_m[l] for l in range(n_lines)}, "plaser": bank.line_power_w[0]},
        "heater codes that lock the rings": {f"code{n}": bank.heater_codes[n] for n in range(n_rings)},
        "data - share of ones, bias (V), swing (V), drivers on (1) or off (0)":
            {"rho": bank.ones_density, "vbias": bank.bias_v[0], "swing": bank.swing_v, "traffic": 1.0},
        "ring design, the same for all rings - spice/mrm_cells.lib explains each name":
            {**shared, "shref": round(float(np.mean(lock_shift_nm)) + junction_shift_nm, 2)},
        "junction - series resistance (ohm), capacitance at 0 V (F) and exponent, switching heat (W), driver heat (W)":
            {"rsj": bank.junction["series_resistance_ohm"], "cj0": bank.junction["capacitance_f"],
             "mcj": bank.junction["capacitance_exponent"], "kq": bank.driver["kq"][0], "pdrv": bank.driver["pdrv"][0]},
        "heater - cold resistance (ohm), increase for each kelvin, reference (K), DAC full scale (V)":
            {"r0h": bank.heater["r0"][0], "tcr": bank.heater["tcr"][0], "trefh": bank.heater["tref"][0],
             "vfs": bank.heater["vfs"][0]},
        "heat paths of one ring - R (K/W) and C (J/K)": thermal,
        "monitor - responsivity (A/W), dark current (A) at tdark (K), activation (K)":
            {"resp": bank.monitor["resp"][0], "idark": bank.monitor["idark"][0], "tdark": bank.monitor["tdark"][0],
             "eak": bank.monitor["eak"][0]},
        "monitor converter - period (s), integration time (s), full-scale voltage (V), capacitors (F)":
            {"tadc": ADC_PERIOD_S, "twin": ADC_WINDOW_S, "vfsadc": ADC_FULL_SCALE_V,
             "cint": monitor_full_scale_a * ADC_WINDOW_S / ADC_FULL_SCALE_V, "chold": 100e-12},
        "temperature of the package (K)": {"tbase0": bank.base_temperature_k},
    }
    text = []
    for title, values in groups.items():
        text.append(f"* {title}")
        items = [f"{name}={num(value)}" for name, value in values.items()]
        text += [".param " + " ".join(items[i:i + 5]) for i in range(0, len(items), 5)]
    text += ["* loss and heat share of the ring for each data bit, from the bias and the swing",
             ".func dep(v) {sqrt(max(v+vbi,1u))-sqrt(vbi)}",
             ".param al0={alpha-ka*dep(vbias-swing/2)} al1={alpha-ka*dep(vbias+swing/2)}",
             ".param a0={exp(-0.5*al0*len)} a1={exp(-0.5*al1*len)} eta0={1-anh/al0} eta1={1-anh/al1}"]
    y_text = y0 + row_pitch * n_rings + 14
    s.say((x0 - 30, y_text - 8), "values of the g26 device", size=5)
    s.spice((x0 - 30, y_text), "\n".join(text))
    nodeset = " ".join(f"V(t_ring{n})={bank.lock['t_ring_k'][n]:.2f}" for n in range(n_rings))
    s.say((xs, y_text - 8), "simulation settings", size=5)
    s.spice((xs, y_text), f""".tran 0 {num(RUN_STOP_S)} 0 5u
.model SWM SW(Ron=10 Roff=1e12 Vt=0.5)
.model DJ D(Is=1e-18 Cjo={{cj0}} Vj={{vbi}} M={{mcj}})
* light power is milliamps and microamps on this sheet. thus the tolerances are small.
.options reltol=1e-4 vntol=1e-9 abstol=1e-13
* keep the nodes inside the ring sheets and the tap sheets. then you can plot them.
.save V(*) V(*:*) I(V*)
* a ring can also be stable when it is cold. these lines start the rings in the locked state.
.options noopiter gminsteps=0
.nodeset {nodeset}""")
    return s


# loaded Q of a ring at one laser line, from its decay per round trip.
def values_q(values: dict[str, float], lam: float) -> float:
    kt = values["k2t"] * np.exp(values["dk2t"] * (lam - values["lamres"]))
    kd = values["k2d"] * np.exp(values["dk2d"] * (lam - values["lamres"]))
    decay = -np.log(1 - kt) - np.log(1 - kd) + values["alpha"] * values["len"]
    return float(2 * np.pi * values["ng"] * values["len"] / values["lamres"] / decay)


# junction depletion term of the tuning law at reverse voltage v (V^0.5).
def depletion(v: float, v_bi: float) -> float:
    return float(np.sqrt(max(v + v_bi, 1e-6)) - np.sqrt(v_bi))


# round-trip field amplitude of the ring, averaged over the two data levels at the nominal bias.
def mean_round_trip_amplitude(bank: generate.Bank, values: dict[str, float]) -> float:
    levels = (bank.bias_v[0] - bank.swing_v / 2, bank.bias_v[0] + bank.swing_v / 2)
    loss = np.mean([values["alpha"] - values["ka"] * depletion(v, values["vbi"]) for v in levels])
    return float(np.exp(-0.5 * loss * values["len"]))


# resonance shift from the junction, averaged over the two data levels at the nominal bias (m).
def mean_junction_shift_m(bank: generate.Bank, values: dict[str, float]) -> float:
    levels = (bank.bias_v[0] - bank.swing_v / 2, bank.bias_v[0] + bank.swing_v / 2)
    return float(values["lamres"] * values["kjn"] * np.mean([depletion(v, values["vbi"]) for v in levels]))


# heat in the junction series resistance that the model assigns to random data (W), from its closed form.
def model_junction_heat_w(bank: generate.Bank) -> float:
    v_bi = bank.driver["vbi"][0]
    low, high = bank.bias_v[0] - bank.swing_v / 2, bank.bias_v[0] + bank.swing_v / 2
    exponent = bank.driver["mq"][0]
    return float(bank.driver["kq"][0] * ((1 + high / v_bi) ** exponent - (1 + low / v_bi) ** exponent) * (high - low))


# study sheet - the ring's resonance as a parallel RLC tank on a matched source, for an AC sweep.
# it uses ring 0 near its own laser line. the bank keeps only the settled result of this tank.
def draw_study_rlc(bank: generate.Bank, shared: dict[str, float], per_ring: list[dict[str, float]]) -> Sheet:
    s = UnitSheet()
    ring, line = 0, bank.ring_to_line[0]
    values = {**shared, **per_ring[ring]}
    lam = float(bank.line_wavelength_m[line])
    lock_rise_k = float(bank.lock["t_ring_k"][ring] - shared["tref"])
    # the same loaded Q as the .param lines of this sheet give
    kt = values["k2t"] * np.exp(values["dk2t"] * (lam - values["lamres"]))
    kd = values["k2d"] * np.exp(values["dk2d"] * (lam - values["lamres"]))
    decay = -np.log(1 - kt) - np.log(1 - kd) - 2 * np.log(mean_round_trip_amplitude(bank, values))
    q_loaded = float(2 * np.pi * values["ng"] * values["len"] / values["lamres"] / decay)
    frequency_thz = LIGHT_SPEED_M_PER_S / lam / 1e12
    spacing_thz = LIGHT_SPEED_M_PER_S / (values["ng"] * values["len"]) / 1e12
    s.say((0, -66), "study - the ring resonance as an RLC circuit", size=5)
    s.say((0, -59), f"""this circuit is an equivalent. it shows what one ring does to one laser line.
V1 and Rbus are the light on the bus. Rbus is the bus coupler.
L1 and C1 are the ring. they resonate at the frequency of the ring.
Rloss takes the light that the ring loses. Rdrop takes the light for the monitor.
the circuit reflects the power that it cannot take. that reflection is the light that stays on the bus.
when Rbus is equal to Rloss in parallel with Rdrop, nothing reflects. the bus is then dark at resonance.
heat makes C1 larger. thus the resonance moves to a lower frequency.""")
    s.say((0, -44), f"""how to use this sheet
1. click Run. the sweep covers 500 GHz around laser line {line}, at {frequency_thz:.1f} THz.
2. plot V(thru), V(drop) and V(lost). in dB, each curve is 10*log10 of the power share at that port.
3. each step is one ring temperature, in kelvin above {values['tref'] - 273.15:.0f} C. the ring locks near {lock_rise_k:.0f} K.
the loaded Q is {q_loaded:.0f}. thus the resonance is {frequency_thz * 1e3 / q_loaded:.0f} GHz wide.""")
    source = s.p("voltage", "V1", "AC 1", (8, 0), "+")
    s.gnd(source["-"])
    coupler = s.p("res", "Rbus", "{rbus}", (22, 0), "B", 90)
    s.w((8, 0), coupler["B"])
    s.lab((14, 0), "src")
    s.w(coupler["A"], (94, 0))
    s.lab((36, 0), "ring")
    for name, x, value, symbol, extra, role in (
            ("L1", 46, "{ltank}", "ind", {"SpiceLine": "Rser=0"}, "the ring"), ("C1", 62, "{ctank}", "cap", None, "the ring"),
            ("Rloss", 78, "{rloss}", "res", None, "light that\nis lost"), ("Rdrop", 94, "{rdrop}", "res", None, "light to\nthe monitor")):
        pins = s.p(symbol, name, value, (x, 0), "A", lines=extra)
        s.gnd(pins["B"])
        s.say((x - 3, 9), role)
    s.say((0, 16), "probes", size=4)
    s.say((0, 20), "these ideal amplifiers change the voltage of the tank into the wave at each port.\n"
                   "thru = 2*V(ring) - V(src). that is the reflected wave.\n"
                   "the square of each probe voltage is the share of the power that goes to that port.")
    first = s.p("e", "Ethru_a", "2", (20, 36), "+")
    second = s.p("e", "Ethru_b", "-1", first["-"], "+")
    s.gnd(second["-"])
    for stage, net in ((first, "ring"), (second, "src")):
        s.tag(net, stage["P"], (stage["P"][0] - 6, stage["P"][1]))
        s.w(stage["N"], (stage["N"][0] - 3, stage["N"][1]))
        s.gnd((stage["N"][0] - 3, stage["N"][1]))
    s.tag("thru", first["+"], (20, 32), (24, 32))
    for name, x, gain, net in (("Edrop", 56, "{2*sqrt(rbus/rdrop)}", "drop"), ("Elost", 92, "{2*sqrt(rbus/rloss)}", "lost")):
        probe = s.amplifier(name, gain, (x - 3, 37))
        s.tag("ring", probe["P"], (x - 9, 37))
        s.tag(net, probe["+"], (x, 32), (x + 4, 32))
    s.say((0, 52), f"""limits of this equivalent
- one L and one C make one resonance. a real ring has a resonance every {spacing_thz:.2f} THz. tap.asc contains all of them.
- L1 and C1 have no physical size. only their ratio and the Q are important.
- the tx8 sheets do not simulate this oscillation. light settles in the ring in picoseconds. heat moves in microseconds.
  thus the tx8 sheets use only the settled result. that is why tap.asc has resistors where this sheet has L1 and C1.""")
    s.spice((0, 64), f"""* ring {ring} at laser line {line}
.param c0={LIGHT_SPEED_M_PER_S:.0f} lam={num(lam)} lamres={num(values['lamres'])} ng={num(values['ng'])} len={num(values['len'])}
.param kt={num(values['k2t'] * np.exp(values['dk2t'] * (lam - values['lamres'])))} kd={num(values['k2d'] * np.exp(values['dk2d'] * (lam - values['lamres'])))} art={num(mean_round_trip_amplitude(bank, values))}
.param s0={num(values['s0'])} beta={num(values['beta'])} shj={num(mean_junction_shift_m(bank, values))}
* decay for each turn of the light into each path, and the loaded Q
.param gbus={{-ln(1-kt)}} gdrop={{-ln(1-kd)}} gloss={{-2*ln(art)}} trt={{ng*len/c0}}
.param f00={{c0/lamres}} qload={{2*pi*f00*trt/(gbus+gdrop+gloss)}}
* the circuit values. Rbus is a free choice. the other values follow from it.
.param rbus=50 rdrop={{rbus*gbus/gdrop}} rloss={{rbus*gbus/gloss}}
.param ltank={{1/(2*pi*f00*qload*(1/rbus+1/rdrop+1/rloss))}}
* heat and bias make the optical path longer. in the circuit, C1 becomes larger.
.param shift={{s0*(dT+0.5*beta*dT*dT)+shj}} ctank={{1/((2*pi*c0/(lamres+shift))**2*ltank)}}
.step param dT list {round(lock_rise_k) - 12} {round(lock_rise_k) - 6} {round(lock_rise_k) - 2} {num(round(lock_rise_k, 2))} {round(lock_rise_k) + 4}
.ac lin 2001 {{c0/lam-250e9}} {{c0/lam+250e9}}""")
    return s


# study sheet - the modulator junction driven at the bit rate, to measure the heat that the model takes from a formula.
def draw_study_modulator(bank: generate.Bank) -> Sheet:
    s = UnitSheet()
    junction = bank.junction
    bit_s = 1.0 / junction["bitrate_hz"]
    model_mw = model_junction_heat_w(bank) * 1e3
    s.say((0, -62), "study - the modulator junction at 50 Gb/s", size=5)
    s.say((0, -55), """this is the diode of panel 6 in ring.asc. here the data drives it.
Vdata switches between the two data voltages at each bit. the pattern is 1010.
Rdriver is the output resistance of the driver. Rseries is the resistance of the junction contacts.
Djunction is the junction in reverse bias. its capacitance decreases when the voltage increases.
each transition moves charge through Rdriver and Rseries. the heat in Rseries warms the ring.""")
    s.say((0, -44), f"""how to use this sheet
1. click Run. then open the log with Cmd-L.
2. read p_rseries and p_rdriver. they are the average heat in each resistor (W).
3. plot V(v_junction) and I(Rseries) to see the junction follow the data.""")
    s.say((0, -35), f"""what the model does
the tx8 sheets do not simulate bits. they use a formula for this heat.
the formula is - half of the moved charge, multiplied by the swing, for each transition.
random data has half as many transitions as 1010. for random data, the formula gives {model_mw:.4f} mW in Rseries.
compare that value with p_rseries / 2.
the formula assumes abrupt edges. set `trise` to 8p and run again. slow edges make less heat.""")
    source = s.p("voltage", "Vdata", "PULSE({vlo} {vhi} {tbit/2} {trise} {trise} {tbit-trise} {2*tbit})", (8, 0), "+")
    s.gnd(source["-"])
    driver = s.p("res", "Rdriver", "{rdrv}", (70, 0), "B", 90)
    s.w((8, 0), driver["B"])
    s.lab((14, 0), "v_data")
    series = s.p("res", "Rseries", "{rsj}", (94, 0), "B", 90)
    s.w(driver["A"], series["B"])
    s.lab((84, 0), "pad")
    diode = s.p("diode", "Djunction", "DJ", (120, 0), "-", 90)
    s.w(series["A"], diode["-"])
    s.gnd(diode["+"])
    s.lab((108, 0), "v_junction")
    s.spice((0, 16), f""".param vbias={num(bank.bias_v[0])} swing={num(bank.swing_v)} vlo={{vbias-swing/2}} vhi={{vbias+swing/2}}
.param tbit={num(bit_s)} trise=0.05p
.param rdrv={num(junction['driver_resistance_ohm'])} rsj={num(junction['series_resistance_ohm'])}
.model DJ D(Is=1e-18 Cjo={num(junction['capacitance_f'])} Vj={num(bank.driver['vbi'][0])} M={num(junction['capacitance_exponent'])})
.tran 0 {{21*tbit}} 0 {{tbit/2000}}
.meas TRAN p_rseries AVG V(v_junction,pad)*I(Rseries) FROM {{tbit}} TO {{21*tbit}}
.meas TRAN p_rdriver AVG V(pad,v_data)*I(Rdriver) FROM {{tbit}} TO {{21*tbit}}""")
    return s


# write every sheet and symbol of the circuit view.
def main() -> None:
    bank = generate.load_bank()
    shared, per_ring = split_ring_parameters(bank)
    cells = thermal_cells(bank)
    draw_tap().write(CIRCUIT_DIR / "tap.asc")
    write_block_symbol(CIRCUIT_DIR / "tap.asy", "tap", tuple(GRID * v for v in TAP_BOX),
                       [(name, x * GRID, y * GRID, side) for name, x, y, side in TAP_PINS])
    draw_ring(bank, list(per_ring[0]) + ["lamown"]).write(CIRCUIT_DIR / "ring.asc")
    write_block_symbol(CIRCUIT_DIR / "ring.asy", "ring", tuple(GRID * v for v in RING_BOX),
                       [(name, x * GRID, y * GRID, side) for name, x, y, side in ring_pins(bank.n_lines)])
    draw_bank(bank, shared, per_ring, cells).write(CIRCUIT_DIR / "tx8.asc")
    draw_study_rlc(bank, shared, per_ring).write(CIRCUIT_DIR / "study_ring_rlc.asc")
    draw_study_modulator(bank).write(CIRCUIT_DIR / "study_modulator.asc")
    for name in ("tap.asc", "tap.asy", "ring.asc", "ring.asy", "tx8.asc", "study_ring_rlc.asc", "study_modulator.asc"):
        print(f"wrote spice/circuit/{name}")


if __name__ == "__main__":
    main()
