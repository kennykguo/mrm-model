"""Draw the Meep ring field on its actual FDTD grid.

Reads ring-fdtd-field.npz and ring-fdtd-summary.json written by run_ring_fdtd.py.
The simulation is cylindrical at one angular order m, so the field around the ring is
Re[E(r, z) exp(i m phi)] with no further approximation.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parent
info = json.loads((ROOT / "ring-fdtd-summary.json").read_text())
data = np.load(ROOT / "ring-fdtd-field.npz")
r, z, er = data["r_um"], data["z_um"], data["er"]
R, W, H, M = info["radius_um"], info["width_um"], info["height_um"], info["angular_order"]
cell = info["cell_nm"] / 1000
pml = info["pml_um"]

# rotate the global phase so the strongest point is real, then scale to +/-1.
peak = er.flat[np.abs(er).argmax()]
field = er / peak

BG, FG, MUTED, SILICON = "#ffffff", "#1a2230", "#55657a", "#1a2230"
cmap = LinearSegmentedColormap.from_list(
    "field", ["#053061", "#2166ac", "#67a9cf", "#ffffff", "#ef8a62", "#b2182b", "#67001f"])
plt.rcParams["font.family"] = "monospace"


def edges(centres):
    return np.concatenate([centres - cell / 2, [centres[-1] + cell / 2]])


def style(ax):
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    for spine in ax.spines.values():
        spine.set_color("#b9c4d2")


fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG)
top = fig.add_axes([0.04, 0.12, 0.42, 0.84])
section = fig.add_axes([0.52, 0.60, 0.44, 0.36])
zoom = fig.add_axes([0.52, 0.10, 0.44, 0.36])

# top view: the mid-height row of the grid swept around the ring.
row = np.abs(z).argmin()
keep = (r > R - 1.3) & (r < r.max() - pml)
phi = np.linspace(0, 2 * np.pi, 2400)
rr, pp = np.meshgrid(edges(r[keep]), phi, indexing="ij")
swept = np.real(field[keep, row][:, None] * np.exp(1j * M * phi[None, :-1]))
top.pcolormesh(rr * np.cos(pp), rr * np.sin(pp), swept, cmap=cmap, vmin=-1, vmax=1, rasterized=True)
for radius in (R - W / 2, R + W / 2):
    top.add_patch(Circle((0, 0), radius, fill=False, edgecolor=SILICON, linewidth=0.5, alpha=0.6))
style(top)
top.set_xlim(-9.2, 9.2)
top.set_ylim(-9.2, 9.2)
top.set_xlabel("x (µm)", color=MUTED)
top.set_ylabel("y (µm)", color=MUTED)

# the simulated (r, z) cell, with the absorbing layers marked.
show = r > R - 1.6
section.pcolormesh(edges(r[show]), edges(z), np.real(field[show]).T, cmap=cmap, vmin=-1, vmax=1, rasterized=True)
section.add_patch(Rectangle((R - W / 2, -H / 2), W, H, fill=False, edgecolor=SILICON, linewidth=0.9))
z_top, r_end = z.max() + cell / 2, r.max() + cell / 2
for corner, width, height in (((r_end - pml, -z_top), pml, 2 * z_top),
                              ((R - 1.6, z_top - pml), r_end - R + 1.6, pml),
                              ((R - 1.6, -z_top), r_end - R + 1.6, pml)):
    section.add_patch(Rectangle(corner, width, height, facecolor="#55657a", alpha=0.12, edgecolor="none"))
section.text(r_end - pml / 2, 0, "absorbing\nlayer", color=MUTED, fontsize=8, ha="center", va="center")
section.text(R, 0.36 + 0.08, "silicon", color=FG, fontsize=8.5, ha="center", va="bottom")
section.text(R - 1.5, -z_top + pml + 0.12, "oxide", color=MUTED, fontsize=8.5, va="bottom")
style(section)
section.set_xlim(R - 1.6, r_end)
section.set_ylim(-z_top, z_top)
section.set_ylabel("z (µm)", color=MUTED)
section.set_xlabel("r (µm)", color=MUTED)

# zoom on the core with every grid cell drawn.
r_window, z_window = (R - 0.56, R + 0.56), (-0.36, 0.36)
pick_r = (r > r_window[0] - cell) & (r < r_window[1] + cell)
pick_z = (z > z_window[0] - cell) & (z < z_window[1] + cell)
zoom.pcolormesh(edges(r[pick_r]), edges(z[pick_z]), np.real(field[np.ix_(pick_r, pick_z)]).T,
                cmap=cmap, vmin=-1, vmax=1, edgecolors=(0, 0, 0, 0.18), linewidth=0.25)
zoom.add_patch(Rectangle((R - W / 2, -H / 2), W, H, fill=False, edgecolor=SILICON, linewidth=1.3))
section.add_patch(Rectangle((r_window[0], z_window[0]), r_window[1] - r_window[0], z_window[1] - z_window[0],
                            fill=False, edgecolor=MUTED, linewidth=0.7, linestyle=(0, (3, 3))))
style(zoom)
zoom.set_xlim(*r_window)
zoom.set_ylim(*z_window)
zoom.set_xlabel("r, distance from the ring centre (µm)", color=MUTED)
zoom.set_ylabel("z (µm)", color=MUTED)

bar = fig.add_axes([0.24, 0.035, 0.2, 0.012])
colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-1, 1), cmap=cmap),
                        cax=bar, orientation="horizontal", ticks=[-1, 0, 1])
colorbar.outline.set_edgecolor("#b9c4d2")
bar.tick_params(colors=MUTED, labelsize=9)
fig.text(0.23, 0.035, "Radial electric field (normalized)", color=MUTED, fontsize=10, ha="right", va="bottom")

fig.savefig(ROOT / "ring-fdtd-field.png", facecolor=BG)
print("Saved ring-fdtd-field.png")
