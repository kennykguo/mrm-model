"""Draw the solved temperature on the actual tetrahedral mesh around the heated ring.

Two planar cuts through the 3-D mesh: a top view through the silicon device layer and a
vertical section through the ring centre. Every polygon is one cut tetrahedron.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import vtk
from matplotlib.collections import PolyCollection
from vtk.util.numpy_support import vtk_to_numpy

ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / "solve-summary.json").read_text())
names = summary["region_names"]
ring = summary["heated_ring_one_based"] - 1
cx = float(summary["heated_ring_x_um"])

reader = vtk.vtkXMLUnstructuredGridReader()
reader.SetFileName(str(ROOT / "heater-4-steady-temperature.vtu"))
reader.Update()
grid = reader.GetOutput()

BG, FG, MUTED = "#ffffff", "#1a2230", "#55657a"
SILICON, HEATER, METAL = "#1769c4", "#5b2a86", "#55657a"
CMAP = "YlOrRd"


def cut(origin, normal, box):
    """Cut the mesh with a plane inside a box and return polygons, temperatures, regions."""
    region = vtk.vtkBox()
    region.SetBounds(*box)
    crop = vtk.vtkExtractGeometry()
    crop.SetInputData(grid)
    crop.SetImplicitFunction(region)
    crop.ExtractBoundaryCellsOn()
    plane = vtk.vtkPlane()
    plane.SetOrigin(*origin)
    plane.SetNormal(*normal)
    cutter = vtk.vtkCutter()
    cutter.SetInputConnection(crop.GetOutputPort())
    cutter.SetCutFunction(plane)
    cutter.GenerateTrianglesOff()
    cutter.Update()
    out = cutter.GetOutput()
    points = vtk_to_numpy(out.GetPoints().GetData())
    temperature = vtk_to_numpy(out.GetPointData().GetArray("temperature_rise_K"))
    regions = vtk_to_numpy(out.GetCellData().GetArray("region_index")).astype(int)
    polygons, values = [], []
    ids = vtk.vtkIdList()
    for index in range(out.GetNumberOfCells()):
        out.GetCellPoints(index, ids)
        corner = [ids.GetId(k) for k in range(ids.GetNumberOfIds())]
        polygons.append(points[corner])
        values.append(temperature[corner].mean())
    return polygons, np.array(values), regions


def draw(ax, polygons, values, regions, axes, norm):
    faces = [p[:, axes] for p in polygons]
    ax.add_collection(PolyCollection(
        faces, array=values, cmap=CMAP, norm=norm,
        edgecolors=(0, 0, 0, 0.30), linewidths=0.28, antialiaseds=True))
    # outline the cut cells of the device parts so the materials read through the mesh.
    for prefixes, color, width in (
        ((f"rib{ring}", "bus"), SILICON, 0.45),
        ((f"heater{ring}_",), HEATER, 0.7),
        ((f"via{ring}_", f"m1_{ring}_"), METAL, 0.7),
    ):
        wanted = {i for i, name in enumerate(names) if name.startswith(prefixes)}
        part = [f for f, r in zip(faces, regions) if r in wanted]
        ax.add_collection(PolyCollection(part, facecolors="none", edgecolors=color, linewidths=width))
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    for spine in ax.spines.values():
        spine.set_color("#b9c4d2")


plt.rcParams["font.family"] = "monospace"
fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG)
top = fig.add_axes([0.05, 0.13, 0.44, 0.83])
side = fig.add_axes([0.54, 0.13, 0.42, 0.83])

half = 13.0
top_cut = cut((0, 0, 0.03), (0, 0, 1), (cx - half - 3, cx + half + 3, -half - 3, half + 3, -1, 1))
side_box = (cx - 13, cx + 13, -2, 2, -9, 10)
side_cut = cut((0, 0.0, 0), (0, 1, 0), side_box)
peak = max(top_cut[1].max(), side_cut[1].max())
low = min(top_cut[1].min(), side_cut[1].min())
norm = matplotlib.colors.Normalize(low, peak)

draw(top, *top_cut, [0, 1], norm)
top.set_xlim(cx - half, cx + half)
top.set_ylim(-half, half)
top.set_xlabel("x (µm)", color=MUTED)
top.set_ylabel("y (µm)", color=MUTED)

draw(side, *side_cut, [0, 2], norm)
side.set_xlim(side_box[0], side_box[1])
side.set_ylim(-8, 10)
side.set_xlabel("x (µm)", color=MUTED)
side.set_ylabel("z (µm)", color=MUTED)
side.set_anchor("N")
top.set_anchor("N")
for z, label in ((-5.0, "silicon substrate"), (-1.0, "buried oxide"), (0.75, "cladding"),
                 (2.75, "lower interconnect"), (6.5, "upper interconnect"), (9.5, "passivation")):
    side.text(side_box[1] - 0.4, z, label, color=FG, fontsize=8.5, ha="right", va="center",
              bbox=dict(facecolor=BG, edgecolor="none", alpha=0.7, pad=1.5))

for x, text, color in ((0.05, "Silicon waveguide", SILICON), (0.19, "Heater", HEATER)):
    fig.text(x, 0.045, text, color=color, fontsize=10)
bar = fig.add_axes([0.62, 0.05, 0.28, 0.014])
colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=bar, orientation="horizontal")
colorbar.outline.set_edgecolor("#b9c4d2")
bar.tick_params(colors=MUTED, labelsize=9)
fig.text(0.61, 0.05, "Temperature rise (K)", color=MUTED, fontsize=10, ha="right", va="bottom")

fig.savefig(ROOT / "thermal-fem-mesh.png", facecolor=BG)
print("Saved thermal-fem-mesh.png", len(top_cut[0]), "top polygons,", len(side_cut[0]), "side polygons")
