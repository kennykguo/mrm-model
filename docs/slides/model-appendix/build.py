"""Build the model-appendix slide figures.

Run from the repository root:  .venv/bin/python docs/slides/model-appendix/build.py
Writes data/*.dat and src/values.tex from the nominal Lightmatter 2026 eight-ring transmitter, then compiles every src/model-*.tex with
tectonic and converts it to figures/model-*.png with pdftocairo (the same stack as docs/architecture.tex).
"""

import subprocess
from math import erfc
from pathlib import Path

import numpy as np
from scipy.special import erfcinv

from mrm.params import assembly_device_worlds, io_load_device

HERE = Path(__file__).parent
DATA, SRC, FIG = HERE / "data", HERE / "src", HERE / "figures"
C_LIGHT, Q_E, K_B = 299792458.0, 1.602176634e-19, 1.380649e-23
V_BIAS = 1.05  # scenario.bias_v of the device preset; data levels are V_BIAS -/+ swing/2
RX_SENS_W, BER_REF, LINK_T = 10 ** (-12.8 / 10) * 1e-3, 1e-9, 10 ** (-3 / 10)  # mrm.plant.traffic defaults
RING = 3  # ring D

P = assembly_device_worlds(io_load_device("lightmatter_2026_eight_ring_transmitter"), 1, 0, uncertainty="nominal", variation="off")
O, TH, TS, J, M, L, D, H = P.optics, P.thermal.inputs, P.thermal.system, P.junction, P.monitor, P.laser, P.datapath, P.heater
A_RT = float(O.round_trip_amplitude[0, RING])
K1SQ, K2SQ = float(O.kappa2_through[0, RING]), float(O.kappa2_drop[0, RING])
T1, T2 = np.sqrt(1 - K1SQ), np.sqrt(1 - K2SQ)
FSR = float(O.fsr_hz[0, RING])
ETA = float(O.heat_fraction[0, RING])
HZ_PER_M = C_LIGHT / float(O.lambda_line_m[0, RING]) ** 2
P_RING_W = float(L.power_w[0, RING] * L.input_transmission[0, 0])
SWING = float(D.swing_pp_v[0, RING])
VBI = float(J.v_bi_v[0, 0])


def ring(detune_hz):
    """Through and drop power fractions against laser-minus-resonance frequency (zero backscatter)."""
    phi = 2 * np.pi * np.asarray(detune_hz) / FSR
    den = np.abs(1 - A_RT * T1 * T2 * np.exp(-1j * phi)) ** 2
    return np.abs(T1 - A_RT * T2 * np.exp(-1j * phi)) ** 2 / den, K1SQ * K2SQ * A_RT / den


def junction_shift_m(v):
    """Resonance shift against reverse bias from the square-root depletion law."""
    return float(J.depletion_a_m[0, RING]) * (np.sqrt(np.asarray(v) + VBI) - np.sqrt(VBI))


def level_offsets_hz():
    """Laser-minus-resonance offsets added by the two data levels, relative to the bias point."""
    mid = junction_shift_m(V_BIAS)
    return [(junction_shift_m(V_BIAS + s * SWING / 2) - mid) * HZ_PER_M for s in (-1, 1)]


def lags(src, obs):
    m = (TS.lag_src == src) & (TS.lag_obs == obs)
    return TS.taus_s[0][m], TS.res_k_per_w[0][m]


def save(name, header, *cols):
    np.savetxt(DATA / name, np.column_stack(cols), header=header, comments="", fmt="%.6e")


def main():
    for d in (DATA, FIG):
        d.mkdir(exist_ok=True)
    vals = {}
    d0, d1 = level_offsets_hz()

    # ring response
    f = np.linspace(-100e9, 100e9, 401)
    (t0, r0), (t1, r1) = ring(f + d0), ring(f + d1)
    save("ring.dat", "f t0 t1 d0 d1", f / 1e9, t0, t1, 20 * r0, 20 * r1)
    lock = 20e9
    vals["RingLock"] = lock / 1e9
    vals["RingPa"], vals["RingPb"] = float(ring(lock + d0)[0]), float(ring(lock + d1)[0])

    # shared bus spectrum, every ring heated onto its own line
    lines = L.line_freq_hz[0]
    res = lines - lock
    span = np.linspace(lines.min() - 0.5e12, lines.max() + 0.5e12, 900)
    near = np.concatenate([c + np.linspace(-60e9, 60e9, 81) for k in range(8) for c in (res[k], res[k] + FSR, res[k] - FSR)])
    fb = np.unique(np.concatenate([span, near]))
    fb = fb[(fb >= span[0]) & (fb <= span[-1])]
    total = np.ones_like(fb)
    for k in range(8):
        total *= ring(fb - res[k])[0]
    save("bank.dat", "f db", (fb - lines[0]) / 1e12, 10 * np.log10(total))

    # heat paths (K/mW)
    t = np.logspace(-8, -1.5, 260)
    step = lambda src, obs: sum(g * (1 - np.exp(-t / tau)) for tau, g in zip(*lags(src, obs))) * 1e-3
    save("thermal.dat", "t own light near", t * 1e6, step(TS.heater_src[RING], TS.ring_obs[RING]),
         step(TS.wg_src[RING], TS.ring_obs[RING]), 10 * step(TS.heater_src[RING], TS.ring_obs[RING + 1]))

    # self-heating balance (single thermal state, R = light-to-ring resistance)
    zopt = float(TH.z_opt_ring_k_per_w[0, RING]) * 1e-3
    s0 = float(TH.dlambda_dt_s0_m_per_k[0, RING])
    dT = np.linspace(0, 40, 801)
    x = dT * s0 * HZ_PER_M - 250e9
    absorbed = lambda xh: sum(0.5 * ETA * P_RING_W * (1 - sum(ring(xh + d))) for d in (d0, d1)) * 1e3
    pabs = absorbed(x)
    cool = dT / zopt - 1.0
    save("selfheat.dat", "dT pabs cool", dT, pabs, cool)
    fine = np.linspace(0, 40, 40001)
    diff = absorbed(fine * s0 * HZ_PER_M - 250e9) - (fine / zopt - 1.0)
    roots = fine[np.where(np.diff(np.sign(diff)) != 0)[0]]
    for name, r in zip(("SHa", "SHb", "SHc"), roots):
        vals[name + "x"], vals[name + "y"] = float(r), float(r / zopt - 1.0)

    # heater drive: power against DAC fraction, with and without resistance rise
    u = np.linspace(0, 1, 101)
    ideal = (u * float(H.full_scale_v[0, 0])) ** 2 / float(H.r_cold_ohm[0, RING]) * 1e3
    y = float(H.tcr_per_k[0, 0]) * lags(TS.heater_src[RING], TS.heater_obs[RING])[1].sum() * 1e-3
    save("heater.dat", "u ideal real", u, ideal, (-1 + np.sqrt(1 + 4 * y * ideal)) / (2 * y))

    # junction
    v = np.linspace(0, 4, 161)
    save("junction.dat", "v dl c", v, junction_shift_m(v) * 1e12, float(J.capacitance_at_0v_f[0, RING]) * 1e15 / np.sqrt(1 + v / VBI))
    vals["JVa"], vals["JVb"] = V_BIAS - SWING / 2, V_BIAS + SWING / 2

    # laser comb
    save("laser.dat", "lam p", C_LIGHT / lines * 1e9, L.power_w[0] * 1e3)

    # dark current
    tc = np.linspace(0, 100, 101)
    tk = tc + 273.15
    save("dark.dat", "t i", tc, float(M.dark_i0_a[0, 0]) * np.exp(-float(M.dark_activation_j[0, 0]) / K_B * (1 / tk - 1 / float(M.dark_t0_k[0, 0]))) * 1e9)

    # monitor noise per sample
    i = np.logspace(-8, np.log10(4e-5), 121)
    bw = 1 / (2 * M.integration_window_ticks * 1e-6)
    shot = np.sqrt(2 * Q_E * (i + float(M.dark_i0_a[0, 0])) * bw)
    amp = float(M.input_noise_a_per_rt_hz[0, 0]) * np.sqrt(bw) * np.ones_like(i)
    rin = i * np.sqrt(float(L.rin_per_hz[0, 0]) * bw)
    save("noise.dat", "i total shot amp rin", i * 1e6, np.sqrt(shot**2 + amp**2 + rin**2) * 1e9, shot * 1e9, amp * 1e9, rin * 1e9)

    # received OMA and bit error probability against detuning
    xb = np.linspace(-150e9, 150e9, 601)
    oma = P_RING_W * np.abs(ring(xb + d1)[0] - ring(xb + d0)[0]) * LINK_T
    q = np.sqrt(2) * erfcinv(2 * BER_REF) * oma / RX_SENS_W
    ber = np.maximum(1e-30, 0.5 * np.array([erfc(z / np.sqrt(2)) for z in q]))
    save("ber.dat", "x oma ber", xb / 1e9, oma * 1e6, ber)

    (SRC / "values.tex").write_text("".join(f"\\def\\{k}{{{v:.4f}}}\n" for k, v in vals.items()))
    print({k: round(v, 3) for k, v in vals.items()}, "level split GHz", round((d1 - d0) / 1e9, 2))

    for tex in sorted(SRC.glob("model-*.tex")):
        subprocess.run(["tectonic", "--chatter", "minimal", tex.name], cwd=SRC, check=True)
        subprocess.run(["pdftocairo", "-png", "-r", "400", "-singlefile", tex.stem + ".pdf", str(FIG / tex.stem)], cwd=SRC, check=True)
        (SRC / (tex.stem + ".pdf")).unlink()


if __name__ == "__main__":
    main()
