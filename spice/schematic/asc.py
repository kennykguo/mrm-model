# write LTspice schematic files (.asc) and read them back as netlists.
# Sheet collects symbols, wires, net labels and text, then writes one .asc file.
# netlist_from_asc turns an .asc file back into a SPICE netlist from its wires alone.
# the check script simulates that netlist, so a misplaced wire shows up as a wrong result.
# LTspice for macOS cannot simulate an .asc file in batch mode, which is why the reader exists.

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# pin offsets of the standard LTspice symbols at rotation R0, in SPICE node order (schematic units)
SYMBOL_PINS = {
    "res": ((16, 16), (16, 96)),
    "cap": ((16, 0), (16, 64)),
    "ind": ((16, 16), (16, 96)),
    "diode": ((16, 0), (16, 64)),
    "voltage": ((0, 16), (0, 96)),
    "current": ((0, 0), (0, 80)),
    "bv": ((0, 16), (0, 96)),
    "bi": ((0, 0), (0, 80)),
    "e": ((0, 16), (0, 96), (-48, 32), (-48, 80)),
    "g": ((0, 96), (0, 16), (-48, 32), (-48, 80)),
}

# label positions that LTspice itself writes for rotated symbols, as (name window, value window)
ROTATED_WINDOWS = {
    ("res", "R90"): ("0 0 56 VBottom 2", "3 32 56 VTop 2"),
    ("cap", "R90"): ("0 0 32 VBottom 2", "3 32 32 VTop 2"),
    ("ind", "R90"): ("0 5 56 VBottom 2", "3 32 56 VTop 2"),
    ("current", "R180"): ("0 24 80 Left 2", "3 24 0 Left 2"),
    ("bi", "R180"): ("0 24 80 Left 2", "3 24 0 Left 2"),
    ("voltage", "R180"): ("0 24 96 Left 2", "3 24 16 Left 2"),
}


# rotate a symbol-frame offset into the sheet frame for an LTspice rotation code.
def rotate(offset: tuple[int, int], rotation: str) -> tuple[int, int]:
    x, y = offset
    if rotation == "R0":
        return x, y
    if rotation == "R90":
        return -y, x
    if rotation == "R180":
        return -x, -y
    if rotation == "R270":
        return y, -x
    raise ValueError(f"unsupported rotation {rotation!r}")


# one schematic sheet under construction.
# block_pins maps the name of a hierarchical block symbol to its pin offsets, in node order.
@dataclass
class Sheet:
    lines: list[str] = field(default_factory=list)
    block_pins: dict[str, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    extent: list[int] = field(default_factory=lambda: [0, 0])

    # grow the recorded sheet size to hold a point.
    def _cover(self, x: int, y: int) -> None:
        self.extent[0] = max(self.extent[0], x)
        self.extent[1] = max(self.extent[1], y)

    # place a symbol and return the sheet coordinates of its pins, in SPICE node order.
    # value2 holds extra text on the instance line, such as an AC amplitude.
    # spice_line holds the parameters handed to a hierarchical block.
    def symbol(self, kind: str, x: int, y: int, name: str, value: str = "", rotation: str = "R0",
               value2: str = "", spice_line: str = "") -> list[tuple[int, int]]:
        self.lines.append(f"SYMBOL {kind} {x} {y} {rotation}")
        for window in ROTATED_WINDOWS.get((kind, rotation), ()):
            self.lines.append(f"WINDOW {window}")
        self.lines.append(f"SYMATTR InstName {name}")
        if value:
            self.lines.append(f"SYMATTR Value {value}")
        if value2:
            self.lines.append(f"SYMATTR Value2 {value2}")
        if spice_line:
            self.lines.append(f"SYMATTR SpiceLine {spice_line}")
        offsets = SYMBOL_PINS[kind] if kind in SYMBOL_PINS else self.block_pins[kind]
        pins = []
        for offset in offsets:
            dx, dy = rotate(offset, rotation)
            pins.append((x + dx, y + dy))
            self._cover(x + dx, y + dy)
        return pins

    # draw a wire through the given points, one straight segment between each pair.
    def wire(self, *points: tuple[int, int]) -> None:
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if (x1, y1) != (x2, y2):
                self.lines.append(f"WIRE {x1} {y1} {x2} {y2}")
            self._cover(max(x1, x2), max(y1, y2))

    # name the net at a point. the name 0 draws a ground symbol.
    def label(self, point: tuple[int, int], net: str) -> None:
        self.lines.append(f"FLAG {point[0]} {point[1]} {net}")
        self._cover(*point)

    # connect a point to ground.
    def ground(self, point: tuple[int, int]) -> None:
        self.label(point, "0")

    # put a comment on the sheet. size 2 is the normal text size.
    def comment(self, x: int, y: int, text: str, size: int = 2) -> None:
        self.lines.append(f"TEXT {x} {y} Left {size} ;" + text.replace("\n", "\\n"))
        self._cover(x, y)

    # put SPICE directives on the sheet, one per line of `text`.
    def directive(self, x: int, y: int, text: str) -> None:
        self.lines.append(f"TEXT {x} {y} Left 2 !" + text.strip().replace("\n", "\\n"))
        self._cover(x, y + 24 * text.count("\n"))

    # the finished .asc text.
    def text(self) -> str:
        width = (self.extent[0] // 16 + 60) * 16
        height = (self.extent[1] // 16 + 12) * 16
        return "\n".join(["Version 4", f"SHEET 1 {width} {height}", *self.lines]) + "\n"


# write the symbol file (.asy) of a hierarchical block - a box with named pins on its left and right sides.
# returns the pin offsets in node order, for Sheet.block_pins.
def block_symbol(path: Path, left: list[str], right: list[str], width: int = 256) -> tuple[tuple[int, int], ...]:
    rows = max(len(left), len(right))
    half_w, half_h = width // 2, 16 * rows + 16
    lines = ["Version 4", "SymbolType BLOCK", f"RECTANGLE Normal {-half_w} {-half_h} {half_w} {half_h}",
             f"WINDOW 0 0 {-half_h - 8} Bottom 2"]
    offsets = []
    for side, names in (("LEFT", left), ("RIGHT", right)):
        for row, name in enumerate(names):
            x = -half_w if side == "LEFT" else half_w
            y = -half_h + 32 + 32 * row
            lines += [f"PIN {x} {y} {side} 8", f"PINATTR PinName {name}", f"PINATTR SpiceOrder {len(offsets) + 1}"]
            offsets.append((x, y))
    path.write_text("\n".join(lines) + "\n")
    return tuple(offsets)


# read the pin names and offsets of a block symbol file, in node order.
def read_block_symbol(path: Path) -> list[tuple[str, tuple[int, int]]]:
    pins: list[list] = []
    for line in path.read_text().splitlines():
        words = line.split()
        if words[:1] == ["PIN"]:
            pins.append([None, (int(words[1]), int(words[2])), len(pins) + 1])
        elif words[:2] == ["PINATTR", "PinName"]:
            pins[-1][0] = words[2]
        elif words[:2] == ["PINATTR", "SpiceOrder"]:
            pins[-1][2] = int(words[2])
    return [(name, offset) for name, offset, _ in sorted(pins, key=lambda pin: pin[2])]


# true when point p lies on the straight wire from a to b, ends included.
def _on_segment(p: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> bool:
    if a[0] == b[0] == p[0]:
        return min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    if a[1] == b[1] == p[1]:
        return min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
    return False


# turn an .asc file into a SPICE netlist.
# two points share a net when a wire joins them. a pin, label or wire end that touches a wire joins that wire.
# a labelled net takes its label. other nets are numbered n001, n002 and so on.
# a symbol that is not a standard part is a hierarchical block - its own .asc and .asy sit beside this file.
# each block becomes a .subckt whose ports are the pin names of its symbol.
# as_subckt names the subcircuit when this call converts a block.
def netlist_from_asc(path: Path, as_subckt: str | None = None, _done: set[str] | None = None) -> str:
    done = set() if _done is None else _done
    wires, labels, parts, directives = [], [], [], []
    for line in path.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "WIRE":
            x1, y1, x2, y2 = map(int, words[1:5])
            wires.append(((x1, y1), (x2, y2)))
        elif words[0] == "FLAG":
            labels.append(((int(words[1]), int(words[2])), words[3]))
        elif words[0] == "SYMBOL":
            parts.append({"kind": words[1], "at": (int(words[2]), int(words[3])), "rotation": words[4]})
        elif words[0] == "SYMATTR":
            parts[-1][words[1]] = line.split(None, 2)[2] if len(words) > 2 else ""
        elif words[0] == "TEXT" and "!" in line:
            directives += line.split("!", 1)[1].split("\\n")

    blocks = []
    for part in parts:
        if part["kind"] in SYMBOL_PINS:
            offsets = SYMBOL_PINS[part["kind"]]
        else:
            offsets = [offset for _, offset in read_block_symbol(path.with_name(part["kind"] + ".asy"))]
            if part["kind"] not in done:
                done.add(part["kind"])
                blocks.append(netlist_from_asc(path.with_name(part["kind"] + ".asc"), part["kind"], done))
        part["pins"] = [(part["at"][0] + dx, part["at"][1] + dy)
                        for dx, dy in (rotate(offset, part["rotation"]) for offset in offsets)]

    # join every point to the wires it touches, then name the resulting nets
    points = {p for wire in wires for p in wire} | {p for p, _ in labels} | {p for part in parts for p in part["pins"]}
    parent = {p: p for p in points}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for a, b in wires:
        for p in points:
            if _on_segment(p, a, b):
                parent[find(p)] = find(a)
    names: dict[tuple[int, int], str] = {}
    for p, net in labels:
        root = find(p)
        if names.setdefault(root, net) != net:
            raise ValueError(f"{path.name}: labels {names[root]!r} and {net!r} are wired together")

    def net_of(p):
        return names.setdefault(find(p), f"n{len(names) + 1:03d}")

    body = []
    for part in parts:
        nodes = " ".join(net_of(p) for p in part["pins"])
        if part["kind"] in SYMBOL_PINS:
            body.append(" ".join(filter(None, [part["InstName"], nodes, part.get("Value", ""), part.get("Value2", "")])))
        else:
            name = part["InstName"] if part["InstName"][0] in "xX" else "X" + part["InstName"]
            body.append(" ".join(filter(None, [name, nodes, part["kind"], part.get("SpiceLine", "")])))
    if as_subckt is None:
        return "\n".join([f"* netlist read from {path.name}", *blocks, *body, *directives, ".end"]) + "\n"
    ports = " ".join(name for name, _ in read_block_symbol(path.with_name(as_subckt + ".asy")))
    return "\n".join([*blocks, f".subckt {as_subckt} {ports}", *body, *directives, f".ends {as_subckt}"])
