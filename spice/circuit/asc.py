# write LTspice schematic files and turn them back into a netlist.
# Sheet collects wires, labels, parts and text, then writes one .asc file.
# netlist_from_schematic reads .asc and .asy files by geometry alone, the way LTspice does, and returns the netlist.
# the second half exists because LTspice on macOS has no command-line netlister.
# it lets spice/circuit/check.py simulate exactly what the drawn sheets connect.
# all coordinates are LTspice grid units. parts sit on the 16-unit grid.

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# pin offsets of the standard LTspice symbols at rotation R0, in netlist order, copied from lib/sym/*.asy
LIBRARY_PINS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "res": (("A", 16, 16), ("B", 16, 96)),
    "cap": (("A", 16, 0), ("B", 16, 64)),
    "ind": (("A", 16, 16), ("B", 16, 96)),
    "diode": (("+", 16, 0), ("-", 16, 64)),
    "voltage": (("+", 0, 16), ("-", 0, 96)),
    "bv": (("+", 0, 16), ("-", 0, 96)),
    "current": (("+", 0, 0), ("-", 0, 80)),
    "bi": (("+", 0, 0), ("-", 0, 80)),
    "f": (("+", 0, 0), ("-", 0, 80)),
    "e": (("+", 0, 16), ("-", 0, 96), ("P", -48, 32), ("N", -48, 80)),
    "sw": (("A", 0, 16), ("B", 0, 96), ("NC+", -48, 80), ("NC-", -48, 32)),
}
# first letter of the netlist line of each standard symbol
LIBRARY_PREFIX = {"res": "R", "cap": "C", "ind": "L", "diode": "D", "voltage": "V", "bv": "B", "current": "I",
                  "bi": "B", "f": "F", "e": "E", "sw": "S"}
# where the name (window 0) and value (window 3) of a part go, by symbol and rotation.
# the rotated entries are what LTspice itself writes for a part turned by 90 or 270 degrees - text stays horizontal.
# the upright sources get their text beside the body, clear of the wires at their pins.
_BESIDE = ("WINDOW 0 36 40 Left 2", "WINDOW 3 36 72 Left 2")
_ALONG_VOLTAGE = {90: ("WINDOW 0 -32 56 VBottom 2", "WINDOW 3 32 56 VTop 2"),
                  270: ("WINDOW 0 32 56 VTop 2", "WINDOW 3 -32 56 VBottom 2")}
_ALONG_CURRENT = {90: ("WINDOW 0 -32 40 VBottom 2", "WINDOW 3 32 40 VTop 2"),
                  270: ("WINDOW 0 32 40 VTop 2", "WINDOW 3 -32 40 VBottom 2")}
DEFAULT_WINDOWS = {
    ("res", 90): ("WINDOW 0 0 56 VBottom 2", "WINDOW 3 32 56 VTop 2"),
    ("cap", 90): ("WINDOW 0 0 32 VBottom 2", "WINDOW 3 32 32 VTop 2"),
    ("diode", 90): ("WINDOW 0 0 32 VBottom 2", "WINDOW 3 32 32 VTop 2"),
    **{(symbol, 0): _BESIDE for symbol in ("voltage", "bv", "e", "sw")},
    **{(symbol, turn): text for symbol in ("voltage", "bv", "sw") for turn, text in _ALONG_VOLTAGE.items()},
    **{(symbol, turn): text for symbol in ("current", "bi", "f") for turn, text in _ALONG_CURRENT.items()},
}
HIDE_NAME = "WINDOW 0 0 0 Invisible 2"    # keeps a part's name off the sheet
HIDE_VALUE = "WINDOW 3 0 0 Invisible 2"   # keeps a part's value off the sheet


# height of one text line for each LTspice text size index, in grid points - measured on LTspice 17.2 for macOS
TEXT_LINE_HEIGHT = {0: 9, 1: 14, 2: 21, 3: 28, 4: 35, 5: 49, 6: 70, 7: 98}


# turn a symbol-frame offset by a rotation of 0, 90, 180 or 270 degrees, as LTspice does for R0..R270.
def rotate(dx: int, dy: int, rotation: int) -> tuple[int, int]:
    return {0: (dx, dy), 90: (-dy, dx), 180: (-dx, -dy), 270: (dy, -dx)}[rotation]


# one schematic sheet under construction.
# every method takes absolute sheet coordinates.
@dataclass
class Sheet:
    wires: list[tuple[int, int, int, int]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    shapes: list[str] = field(default_factory=list)
    extent: list[int] = field(default_factory=lambda: [0, 0])
    joints: set[tuple[int, int]] = field(default_factory=set)

    def _grow(self, x: int, y: int) -> None:
        self.extent = [max(self.extent[0], x), max(self.extent[1], y)]

    # draw a wire through the given points. consecutive points must share x or y.
    def wire(self, *points: tuple[int, int]) -> None:
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if x1 != x2 and y1 != y2:
                raise ValueError(f"wire {x1},{y1} -> {x2},{y2} is not horizontal or vertical")
            if (x1, y1) != (x2, y2):
                self.wires.append((x1, y1, x2, y2))
                self.joints |= {(x1, y1), (x2, y2)}
                self._grow(max(x1, x2), max(y1, y2))

    # name the net at a point. "0" is ground. port marks a pin of a hierarchical block (In, Out or BiDir).
    def label(self, at: tuple[int, int], name: str, port: str | None = None) -> None:
        self.flags.append(f"FLAG {at[0]} {at[1]} {name}")
        if port:
            self.flags.append(f"IOPIN {at[0]} {at[1]} {port}")
        self.joints.add(tuple(at))
        self._grow(*at)

    def ground(self, at: tuple[int, int]) -> None:
        self.label(at, "0")

    # place a part so that its pin `pin` lands on `at`. returns {pin name: sheet position}.
    # pins maps pin names to R0 offsets for a hierarchical block - standard symbols use LIBRARY_PINS.
    # lines are extra SYMATTR entries, such as {"SpiceLine": "r=1 tau=2"}.
    def part(self, symbol: str, name: str, value: str | None, at: tuple[int, int], pin: str | None = None,
             rotation: int = 0, pins: tuple[tuple[str, int, int], ...] | None = None,
             lines: dict[str, str] | None = None, hide: tuple[str, ...] = ()) -> dict[str, tuple[int, int]]:
        pin_table = pins if pins is not None else LIBRARY_PINS[symbol]
        anchor = next(p for p in pin_table if pin is None or p[0] == pin)
        ax, ay = rotate(anchor[1], anchor[2], rotation)
        origin = (at[0] - ax, at[1] - ay)
        entry = [f"SYMBOL {symbol} {origin[0]} {origin[1]} R{rotation}"]
        windows = [text for text in DEFAULT_WINDOWS.get((symbol, rotation), ()) if text.split()[1] not in
                   [hidden.split()[1] for hidden in hide]]
        entry += windows + list(hide)
        entry.append(f"SYMATTR InstName {name}")
        if value is not None:
            entry.append(f"SYMATTR Value {value}")
        entry += [f"SYMATTR {key} {text}" for key, text in (lines or {}).items()]
        self.symbols.append("\n".join(entry))
        positions = {}
        for pin_name, dx, dy in pin_table:
            rx, ry = rotate(dx, dy, rotation)
            positions[pin_name] = (origin[0] + rx, origin[1] + ry)
            self.joints.add(positions[pin_name])
            self._grow(*positions[pin_name])
        return positions

    # a comment on the sheet, with its top-left corner at `at`. size is the LTspice text size index.
    def note(self, at: tuple[int, int], text: str, size: int = 2) -> None:
        self._text(at, ";" + text.strip("\n"), size)

    # a SPICE directive on the sheet, one or more lines, with its top-left corner at `at`.
    def directive(self, at: tuple[int, int], text: str, size: int = 1) -> None:
        self._text(at, "!" + text.strip("\n"), size)

    # LTspice anchors left-justified text at the middle of its first line. later lines hang below it.
    def _text(self, at: tuple[int, int], text: str, size: int) -> None:
        line_height = TEXT_LINE_HEIGHT[size]
        n_lines = text.count("\n") + 1
        y = at[1] + line_height // 2
        self.texts.append(f"TEXT {at[0]} {y} Left {size} " + text.replace("\n", "\\n"))
        self._grow(at[0], at[1] + n_lines * line_height)

    # a dashed frame around a group of parts.
    def frame(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.shapes.append(f"RECTANGLE Normal {x1} {y1} {x2} {y2} 2")
        self._grow(x2, y2)

    # write the sheet. a wire is cut wherever a pin, a label or another wire's end touches its middle,
    # so every connection is a shared end point, as in files that LTspice saves itself.
    def write(self, path: Path) -> None:
        pieces = []
        for x1, y1, x2, y2 in self.wires:
            inside = [(x, y) for x, y in self.joints
                      if (x1 == x2 == x and min(y1, y2) < y < max(y1, y2)) or (y1 == y2 == y and min(x1, x2) < x < max(x1, x2))]
            stops = sorted({(x1, y1), (x2, y2), *inside})
            pieces += [f"WIRE {a[0]} {a[1]} {b[0]} {b[1]}" for a, b in zip(stops, stops[1:])]
        head = ["Version 4", f"SHEET 1 {self.extent[0] + 400} {self.extent[1] + 200}"]
        Path(path).write_text("\n".join(head + pieces + self.flags + self.symbols + self.texts + self.shapes) + "\n")


# write the symbol of a hierarchical block - a box with named pins.
# pins are (name, x, y, side) with side LEFT, RIGHT, TOP or BOTTOM, in netlist order.
def write_block_symbol(path: Path, title: str, box: tuple[int, int, int, int],
                       pins: list[tuple[str, int, int, str]]) -> None:
    lines = ["Version 4", "SymbolType BLOCK", "RECTANGLE Normal {} {} {} {}".format(*box),
             f"TEXT {(box[0] + box[2]) // 2} {(box[1] + box[3]) // 2} Center 2 {title}",
             f"WINDOW 0 {(box[0] + box[2]) // 2} {box[1] - 24} Bottom 2"]
    for order, (name, x, y, side) in enumerate(pins, start=1):
        lines += [f"PIN {x} {y} {side} 8", f"PINATTR PinName {name}", f"PINATTR SpiceOrder {order}"]
    Path(path).write_text("\n".join(lines) + "\n")


# ---- from here on - read schematics back into a netlist ----

# pin table of a block symbol file, as ((name, x, y), ...) in netlist order.
def read_block_pins(symbol_path: Path) -> tuple[tuple[str, int, int], ...]:
    pins, current = [], None
    for line in Path(symbol_path).read_text().splitlines():
        words = line.split()
        if words[:1] == ["PIN"]:
            current = {"x": int(words[1]), "y": int(words[2])}
        elif words[:2] == ["PINATTR", "PinName"]:
            current["name"] = words[2]
        elif words[:2] == ["PINATTR", "SpiceOrder"]:
            current["order"] = int(words[2])
            pins.append(current)
    return tuple((p["name"], p["x"], p["y"]) for p in sorted(pins, key=lambda p: p["order"]))


# merge points that a wire joins. find returns one representative point per net.
class _Nets:
    def __init__(self) -> None:
        self.parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(self, point: tuple[int, int]) -> tuple[int, int]:
        self.parent.setdefault(point, point)
        while self.parent[point] != point:
            self.parent[point] = self.parent[self.parent[point]]
            point = self.parent[point]
        return point

    def join(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        self.parent[self.find(a)] = self.find(b)


# netlist lines of one sheet, and the block symbols it uses.
# two things connect when they touch a common wire. a wire end, a pin or a label that lies on another wire joins it.
# wires that only cross do not connect.
# ports lists the net names that are pins of this sheet when it is used as a block.
def _sheet_lines(path: Path) -> tuple[list[str], set[str]]:
    wires, labels, parts, directives = [], [], [], []
    for line in Path(path).read_text().splitlines():
        words = line.split()
        if words[:1] == ["WIRE"]:
            x1, y1, x2, y2 = map(int, words[1:5])
            wires.append(((x1, y1), (x2, y2)))
        elif words[:1] == ["FLAG"]:
            labels.append(((int(words[1]), int(words[2])), words[3]))
        elif words[:1] == ["SYMBOL"]:
            parts.append({"symbol": words[1], "origin": (int(words[2]), int(words[3])),
                          "rotation": int(words[4][1:]), "attrs": {}})
        elif words[:1] == ["SYMATTR"]:
            parts[-1]["attrs"][words[1]] = line.split(None, 2)[2]
        elif words[:1] == ["TEXT"] and "!" in line and line.split(None, 5)[5].startswith("!"):
            directives += line.split(None, 5)[5][1:].split("\\n")

    nets = _Nets()
    for a, b in wires:
        nets.join(a, b)
    pin_points = []
    for part in parts:
        table = LIBRARY_PINS.get(part["symbol"]) or read_block_pins(Path(path).with_name(part["symbol"] + ".asy"))
        part["pins"] = []
        for _, dx, dy in table:
            rx, ry = rotate(dx, dy, part["rotation"])
            point = (part["origin"][0] + rx, part["origin"][1] + ry)
            part["pins"].append(point)
            pin_points.append(point)
    for point in pin_points + [at for at, _ in labels]:
        nets.find(point)
        for (x1, y1), (x2, y2) in wires:
            on_vertical = x1 == x2 == point[0] and min(y1, y2) <= point[1] <= max(y1, y2)
            on_horizontal = y1 == y2 == point[1] and min(x1, x2) <= point[0] <= max(x1, x2)
            if on_vertical or on_horizontal:
                nets.join(point, (x1, y1))
    for (x1, y1), (x2, y2) in wires:
        for end in ((x1, y1), (x2, y2)):
            for (u1, v1), (u2, v2) in wires:
                if (u1 == u2 == end[0] and min(v1, v2) < end[1] < max(v1, v2)) or \
                        (v1 == v2 == end[1] and min(u1, u2) < end[0] < max(u1, u2)):
                    nets.join(end, (u1, v1))

    names: dict[tuple[int, int], str] = {}
    for at, name in labels:
        root = nets.find(at)
        if names.get(root, name) != name and "0" not in (names[root], name):
            raise ValueError(f"{path.name}: one net carries two labels, {names[root]} and {name}")
        names[root] = "0" if "0" in (names.get(root), name) else name
    # a label may sit on several separate wire groups - all of them are one net
    counter = 0

    def net_name(point: tuple[int, int]) -> str:
        nonlocal counter
        root = nets.find(point)
        if root not in names:
            counter += 1
            names[root] = f"N{counter:03d}"
        return names[root]

    lines, blocks = [], set()
    for part in parts:
        attrs = part["attrs"]
        nodes = " ".join(net_name(point) for point in part["pins"])
        tail = " ".join(attrs[key] for key in ("Value", "Value2", "SpiceLine", "SpiceLine2") if key in attrs)
        if part["symbol"] in LIBRARY_PINS:
            if not attrs["InstName"].upper().startswith(LIBRARY_PREFIX[part["symbol"]]):
                raise ValueError(f"{path.name}: {attrs['InstName']} must start with {LIBRARY_PREFIX[part['symbol']]}")
            lines.append(f"{attrs['InstName']} {nodes} {tail}")
        else:
            blocks.add(part["symbol"])
            lines.append(f"{attrs['InstName']} {nodes} {part['symbol']} {tail}")
    return lines + directives, blocks


# the complete netlist of a top-level schematic, with one .subckt per hierarchical block it uses.
def netlist_from_schematic(top: Path) -> str:
    top = Path(top)
    lines, pending = _sheet_lines(top)
    out = [f"* {top.name} - netlist read back from the drawn sheets by spice/circuit/asc.py"] + lines
    done: set[str] = set()
    while pending - done:
        block = sorted(pending - done)[0]
        done.add(block)
        body, inner = _sheet_lines(top.with_name(block + ".asc"))
        pending |= inner
        ports = " ".join(name for name, _, _ in read_block_pins(top.with_name(block + ".asy")))
        out += ["", f".subckt {block} {ports}"] + body + [f".ends {block}"]
    return "\n".join(out) + "\n.end\n"
