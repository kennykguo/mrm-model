"""Run the isolated-ring Meep FDTD check and save the resonant field on its grid.

Same ring as local/research/05_tools_smoke/t03_meep_cyl_ring.py: a 400 x 200 nm silicon
ring of radius 7.5 um in oxide, solved in cylindrical coordinates at angular order m = 89.
Run with the Meep environment:
  /Users/kenny/photonics-simulations/.meep/bin/python run_ring_fdtd.py
"""
from pathlib import Path
import json
import time

import meep as mp
import numpy as np

OUT = Path(__file__).resolve().parent
RES, M = 50, 89
R, W, H = 7.5, 0.40, 0.20
NSI, NOX = 3.5005287, 1.4468043
DPML, PAD = 1.0, 1.2
sr = R + W / 2 + PAD + DPML
sz = H + 2 * (PAD + DPML)
fcen, df = 1 / 1.334, 0.04

mp.verbosity(0)
sim = mp.Simulation(
    cell_size=mp.Vector3(sr, 0, sz),
    geometry=[mp.Block(center=mp.Vector3(R, 0, 0), size=mp.Vector3(W, mp.inf, H), material=mp.Medium(index=NSI))],
    sources=[mp.Source(mp.GaussianSource(fcen, fwidth=df), component=mp.Er, center=mp.Vector3(R + 0.05, 0, 0.03))],
    resolution=RES,
    boundary_layers=[mp.PML(DPML, direction=mp.R, side=mp.High), mp.PML(DPML, direction=mp.Z)],
    dimensions=mp.CYLINDRICAL,
    m=M,
    default_material=mp.Medium(index=NOX),
)
harminv = mp.Harminv(mp.Er, mp.Vector3(R - 0.07, 0, -0.04), fcen, df)
start = time.time()
sim.run(mp.after_sources(harminv), until_after_sources=150)

modes = [dict(freq=m.freq, lam_um=1 / m.freq, Q=m.Q, amp=abs(m.amp)) for m in harminv.modes]
best = max(modes, key=lambda d: d["amp"])
# Meep returns cylindrical arrays as (z, r); store them as (r, z).
er = sim.get_array(component=mp.Er, cmplx=True).T
# Meep gives no coordinates in cylindrical mode, so use the cell centres of the array.
r = (np.arange(er.shape[0]) + 0.5) / RES
z = (np.arange(er.shape[1]) + 0.5) / RES - er.shape[1] / (2 * RES)
np.savez_compressed(OUT / "ring-fdtd-field.npz", r_um=r, z_um=z, er=er,
                    eps=sim.get_array(component=mp.Dielectric).T)
summary = dict(
    solver=f"Meep {mp.__version__}", coordinates="cylindrical (r, z)", angular_order=M,
    resolution_px_per_um=RES, cell_nm=1000 / RES, radius_um=R, width_um=W, height_um=H,
    pml_um=DPML, grid_shape=[len(r), len(z)],
    lambda_res_um=best["lam_um"], q_radiation=best["Q"],
    n_eff_bend=M * best["lam_um"] / (2 * np.pi * R), seconds=round(time.time() - start, 1),
)
(OUT / "ring-fdtd-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
