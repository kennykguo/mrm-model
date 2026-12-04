# draw the schematic sheets as PNG pictures, without LTspice.
# run `.venv/bin/python spice/circuit/picture.py` from the repository root. it writes spice/circuit/pictures/.
# a picture is not a screen capture. it puts every wire, part and text where the .asc file puts it.
# part shapes come from the LTspice symbol files. text sizes follow the measurements in asc.TEXT_LINE_HEIGHT.
# positions in PICTURES are in units of 16 LTspice grid points, as in build.py.

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

CIRCUIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CIRCUIT_DIR))

from asc import TEXT_LINE_HEIGHT, rotate  # noqa: E402

LIBRARY_DIR = Path.home() / "Library/Application Support/LTspice/lib/sym"
PICTURE_DIR = CIRCUIT_DIR / "pictures"
GRID = 16
# height of the letters for each LTspice text size index, in grid points. one character is about 0.6 of it wide.
TEXT_EM = {0: 7.5, 1: 12.0, 2: 18.0, 3: 24.0, 4: 30.0, 5: 42.0, 6: 60.0, 7: 84.0}
TEXT_GAP = 4             # space between a part and the text above or below it, in grid points
DPI = 100
INK = "#14213d"          # wires and parts
NOTE_INK = "#3d4a5c"     # comments
DIRECTIVE_INK = "#0b6e4f"  # SPICE lines
LABEL_INK = "#9b2226"    # net names
# (file name, sheet, region as (x1, y1, x2, y2) in units or None for the whole sheet, pixels for each unit)
PICTURES = (
    ("heat_one_ring.png", "study_heat.asc", None, 10),
    ("heat_heater_and_network.png", "study_heat.asc", (-2, -2, 264, 82), 15),
    ("heat_network.png", "study_heat.asc", (118, -2, 264, 82), 24),
    ("heat_resonance_shift.png", "study_heat.asc", (264, -2, 386, 82), 24),
    ("heat_light_divider.png", "study_heat.asc", (-2, 84, 264, 182), 15),
    ("heat_between_rings.png", "tx8.asc", (56, 112, 266, 386), 15),
)


# the shapes, text positions and pins of one part symbol, in grid points at rotation R0.
@dataclass
class Symbol:
    lines: list[tuple[int, int, int, int]] = field(default_factory=list)
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    circles: list[tuple[int, int, int, int]] = field(default_factory=list)
    texts: list[tuple[int, int, str]] = field(default_factory=list)
    windows: dict[int, tuple[int, int, str, int]] = field(default_factory=dict)
    pins: list[tuple[int, int, str, str]] = field(default_factory=list)
    is_block: bool = False


# read a symbol file. a block symbol lies beside the sheet. a standard part lies in the LTspice library.
def read_symbol(name: str, sheet_dir: Path) -> Symbol:
    path = sheet_dir / f"{name}.asy"
    symbol = Symbol(is_block=path.exists())
    if not symbol.is_block:
        path = LIBRARY_DIR / f"{name}.asy"
    for line in path.read_text(errors="ignore").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "LINE":
            symbol.lines.append(tuple(int(w) for w in words[2:6]))
        elif words[0] == "RECTANGLE":
            symbol.boxes.append(tuple(int(w) for w in words[2:6]))
        elif words[0] in ("CIRCLE", "ARC"):
            symbol.circles.append(tuple(int(w) for w in words[2:6]))
        elif words[0] == "TEXT":
            symbol.texts.append((int(words[1]), int(words[2]), line.split(None, 5)[5]))
        elif words[0] == "WINDOW":
            symbol.windows[int(words[1])] = (int(words[2]), int(words[3]), words[4], int(words[5]))
        elif words[0] == "PIN":
            symbol.pins.append((int(words[1]), int(words[2]), words[3], ""))
        elif words[:2] == ["PINATTR", "PinName"]:
            symbol.pins[-1] = (*symbol.pins[-1][:3], words[2])
    return symbol


# one part on a sheet - its symbol name, origin, rotation, attributes and its own text positions.
@dataclass
class Part:
    symbol: str
    origin: tuple[int, int]
    rotation: int
    attributes: dict[str, str] = field(default_factory=dict)
    windows: dict[int, tuple[int, int, str, int]] = field(default_factory=dict)


# everything that one .asc file draws, in grid points.
@dataclass
class Drawing:
    wires: list[tuple[int, int, int, int]] = field(default_factory=list)
    flags: list[tuple[int, int, str]] = field(default_factory=list)
    ports: set[tuple[int, int]] = field(default_factory=set)
    parts: list[Part] = field(default_factory=list)
    texts: list[tuple[int, int, int, str]] = field(default_factory=list)
    frames: list[tuple[int, int, int, int]] = field(default_factory=list)


# read a schematic file into a Drawing.
def read_sheet(path: Path) -> Drawing:
    drawing = Drawing()
    for line in path.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "WIRE":
            drawing.wires.append(tuple(int(w) for w in words[1:5]))
        elif words[0] == "FLAG":
            drawing.flags.append((int(words[1]), int(words[2]), words[3]))
        elif words[0] == "IOPIN":
            drawing.ports.add((int(words[1]), int(words[2])))
        elif words[0] == "SYMBOL":
            drawing.parts.append(Part(words[1], (int(words[2]), int(words[3])), int(words[4][1:])))
        elif words[0] == "WINDOW":
            drawing.parts[-1].windows[int(words[1])] = (int(words[2]), int(words[3]), words[4], int(words[5]))
        elif words[0] == "SYMATTR":
            drawing.parts[-1].attributes[words[1]] = line.split(None, 2)[2]
        elif words[0] == "TEXT":
            drawing.texts.append((int(words[1]), int(words[2]), int(words[4]), line.split(None, 5)[5]))
        elif words[0] == "RECTANGLE":
            drawing.frames.append(tuple(int(w) for w in words[2:6]))
    return drawing


# where LTspice puts the name or value of a part, as (x, y, horizontal anchor, vertical anchor, turn in degrees).
# a window that starts with V holds upright text. a part turned by 90 or 270 degrees lays it flat again.
# LTspice never writes text upside down. at 270 degrees it flips the text, and the anchor edge flips with it.
def window_placement(part: Part, window: tuple[int, int, str, int]) -> tuple[float, float, str, str, int]:
    x, y, justification, _ = window
    dx, dy = rotate(x, y, part.rotation)
    at = (part.origin[0] + dx, part.origin[1] + dy)
    upright = justification.startswith("V")
    edge = justification[1:] if upright else justification
    turned = part.rotation in (90, 270)
    if upright and turned:
        flipped = part.rotation == 270
        vertical = {"Top": "bottom" if flipped else "top", "Bottom": "top" if flipped else "bottom"}.get(edge, "center")
        # the letters stand a little clear of the anchor edge
        clear = {"top": TEXT_GAP, "bottom": -TEXT_GAP}.get(vertical, 0)
        return (at[0], at[1] + clear, "center", vertical, 0)
    horizontal = {"Left": "left", "Right": "right"}.get(edge, "center")
    vertical = {"Top": "top", "Bottom": "bottom"}.get(edge, "center")
    return (*at, horizontal, vertical, 90 if upright != turned else 0)


# draw one sheet, or one region of it, into a PNG file.
# region is (x1, y1, x2, y2) in units of 16 grid points. pixels_per_unit sets the size of the picture.
def draw_picture(sheet: Path, out: Path, region: tuple[float, float, float, float] | None, pixels_per_unit: float) -> None:
    drawing = read_sheet(sheet)
    symbols = {part.symbol: read_symbol(part.symbol, sheet.parent) for part in drawing.parts}
    figure, axes = plt.subplots()
    points_per_grid = pixels_per_unit / GRID * 72 / DPI

    # LTspice anchors a block of text at the middle of its first line. each later line is one line height lower.
    def write(x, y, text, size, color, horizontal="left", vertical="center", turn=0):
        for index, row in enumerate(text.split("\n")):
            axes.text(x, y + index * TEXT_LINE_HEIGHT[size], row, fontsize=TEXT_EM[size] * points_per_grid, color=color,
                      ha=horizontal, va=vertical, rotation=turn, clip_on=True)

    ends = Counter()
    extent_x, extent_y = [], []
    # for each pin, the direction in which its part lies. a ground symbol on a pin points away from the part.
    pin_outward = {}
    for x1, y1, x2, y2 in drawing.wires:
        axes.plot([x1, x2], [y1, y2], color=INK, lw=1.1, solid_capstyle="round")
        ends.update([(x1, y1), (x2, y2)])
        extent_x += [x1, x2]
        extent_y += [y1, y2]
    for x1, y1, x2, y2 in drawing.frames:
        axes.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ls=(0, (6, 4)), lw=0.9, ec="#8d99ae"))
        extent_x += [x1, x2]
        extent_y += [y1, y2]
    for part in drawing.parts:
        symbol = symbols[part.symbol]

        def place(x, y, part=part):
            dx, dy = rotate(x, y, part.rotation)
            return part.origin[0] + dx, part.origin[1] + dy

        for x1, y1, x2, y2 in symbol.lines:
            (ax, ay), (bx, by) = place(x1, y1), place(x2, y2)
            axes.plot([ax, bx], [ay, by], color=INK, lw=1.1, solid_capstyle="round")
        for shapes, patch in ((symbol.boxes, Rectangle), (symbol.circles, Ellipse)):
            for x1, y1, x2, y2 in shapes:
                (ax, ay), (bx, by) = place(x1, y1), place(x2, y2)
                if patch is Rectangle:
                    axes.add_patch(Rectangle((min(ax, bx), min(ay, by)), abs(ax - bx), abs(ay - by), fill=False, lw=1.3, ec=INK))
                else:
                    axes.add_patch(Ellipse(((ax + bx) / 2, (ay + by) / 2), abs(ax - bx), abs(ay - by), fill=False, lw=1.1, ec=INK))
        for x, y, text in symbol.texts:
            write(*place(x, y), text, 2, INK, "center")
        centre_x = sum(place(x, y)[0] for x, y, _, _ in symbol.pins) / max(len(symbol.pins), 1)
        for x, y, side, name in symbol.pins:
            ends.update([place(x, y)])
            if len(symbol.pins) == 2 and part.rotation in (90, 270):
                pin_outward[place(x, y)] = 1 if place(x, y)[0] > centre_x else -1
            if symbol.is_block and name:
                dx, dy, horizontal, vertical = {"LEFT": (8, 0, "left", "center"), "RIGHT": (-8, 0, "right", "center"),
                                                "TOP": (0, 8, "center", "top"), "BOTTOM": (0, -8, "center", "bottom")}[side]
                px, py = place(x, y)
                write(px + dx, py + dy, name, 1, INK, horizontal, vertical)
        for index, key in ((0, "InstName"), (3, "Value")):
            window = part.windows.get(index, symbol.windows.get(index))
            if key in part.attributes and window and window[2] != "Invisible":
                x, y, horizontal, vertical, turn = window_placement(part, window)
                write(x, y, part.attributes[key], window[3], INK, horizontal, vertical, turn)
        extent_x.append(part.origin[0])
        extent_y.append(part.origin[1])
    for x, y, name in drawing.flags:
        if name == "0" and (x, y) in pin_outward:
            tip = 16 * pin_outward[(x, y)]
            axes.plot([x, x, x + tip, x], [y - 16, y + 16, y, y - 16], color=INK, lw=1.1)
        elif name == "0":
            axes.plot([x - 16, x + 16, x, x - 16], [y, y, y + 16, y], color=INK, lw=1.1)
        elif (x, y) in drawing.ports:
            axes.text(x, y, name, fontsize=TEXT_EM[2] * points_per_grid, color=LABEL_INK, ha="center", va="center",
                      bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": LABEL_INK, "lw": 0.9}, clip_on=True)
        else:
            write(x, y - 2, name, 2, LABEL_INK, "center", "bottom")
    # a dot where three or more wire ends and pins meet
    for (x, y), count in ends.items():
        if count >= 3:
            axes.add_patch(Rectangle((x - 3, y - 3), 6, 6, fc=INK, ec=INK))
    for x, y, size, text in drawing.texts:
        body = text[1:].replace("\\n", "\n")
        write(x, y, body, size, DIRECTIVE_INK if text[0] == "!" else NOTE_INK)
        extent_x += [x, x + max(len(row) for row in body.split("\n")) * TEXT_EM[size] * 0.6]
        extent_y += [y, y + body.count("\n") * TEXT_LINE_HEIGHT[size]]

    if region is None:
        x1, y1, x2, y2 = min(extent_x) - 48, min(extent_y) - 64, max(extent_x) + 48, max(extent_y) + 64
    else:
        x1, y1, x2, y2 = (GRID * value for value in region)
    axes.set_xlim(x1, x2)
    axes.set_ylim(y2, y1)
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_position((0, 0, 1, 1))
    figure.set_size_inches((x2 - x1) / GRID * pixels_per_unit / DPI, (y2 - y1) / GRID * pixels_per_unit / DPI)
    figure.savefig(out, dpi=DPI, facecolor="white")
    plt.close(figure)


# draw every picture in PICTURES.
def main() -> None:
    PICTURE_DIR.mkdir(exist_ok=True)
    for name, sheet, region, pixels_per_unit in PICTURES:
        draw_picture(CIRCUIT_DIR / sheet, PICTURE_DIR / name, region, pixels_per_unit)
        print(f"wrote spice/circuit/pictures/{name}")


if __name__ == "__main__":
    main()
