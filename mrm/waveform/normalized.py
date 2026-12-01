# compute normalized ring waveforms and sample their mean energy and optical modulation amplitude.
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numpy.typing import ArrayLike

from mrm.waveform.eye import _helper_best_phase
from mrm.waveform.patterns import helper_pattern_densities
from mrm.waveform.propagation import _physics_mode_step

_LN9 = math.log(9.0)   # 10-90 % rise of a single pole = tau_e ln 9


# samples per UI of a normalized node — at least `base`, and h <= tau_p/2 (rounded up to a multiple of 8).
def helper_samples_per_bit(
    tau_ui: float,  # tau_ui = tau_p/UI (1) - photon energy lifetime in unit intervals - type float scalar
    base: int = 32,  # base = s_min (1) - smallest number of samples per unit interval - type int scalar
) -> int:  # return = s (1) - samples per unit interval of the normalized node - type int scalar
    # s >= 2/tau_ui keeps the step h = 1/s within half the photon lifetime, and the base count sets a floor.
    return max(int(base), 8 * int(math.ceil(2.0 / (8.0 * tau_ui))))


# normalized node
# run one normalized node on an arbitrary cyclic pattern (for example a PRBS), without the table.
# x0, x1 — the static detunings (2 Delta/kappa) of levels 0 and 1.
# tau_ui = tau_p/UI.
# tr_ui = t_r/UI.
# returns {"u_td", "u_st", "c_mean", "oma_drop_td", "oma_drop_st", "oma_thru_td" (n_re,), "oma_thru_st" (n_re,), "re", "p1", "td", "samples_per_bit"}, with the OMA in u units (drop) and in P_in units (through).
def physics_normalized_node(
    x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of bit level 0 - type float scalar
    x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of bit level 1 - type float scalar
    bits: ArrayLike,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type ArrayLike of length n_bits
    tau_ui: float,  # tau_ui = tau_p/UI (1) - photon energy lifetime in unit intervals - type float scalar
    tr_ui: float,  # tr_ui = t_r/UI (1) - 10-90 % rise time of the junction-charge edge in unit intervals - type float scalar
    re_grid: ArrayLike = (0.5,),  # re_grid = r_e (1) - ratios kappa_e/kappa for the through-port OMA - type ArrayLike of length n_re
    *,
    samples_per_bit: int | None = None,  # samples_per_bit = s (1) - samples per unit interval, or None to use helper_samples_per_bit(tau_ui) - type int scalar or None
    n_warm: int | None = None,  # n_warm = n_warm (1) - bits run before recording, or None for at most 32 bits - type int scalar or None
) -> dict:  # return = node (mixed units) - energies and OMA in u units, through OMA in P_in units, and pattern statistics - type dict
    # the compiled kernel reads the pattern as contiguous unsigned bytes.
    bits = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8))
    # a caller-supplied sample count overrides the photon-lifetime default.
    samples = helper_samples_per_bit(tau_ui) if samples_per_bit is None else int(samples_per_bit)
    # a caller-supplied warm-up overrides the default of at most 32 bits.
    warm_bits = min(bits.size, 32) if n_warm is None else int(n_warm)
    coupling_ratios = np.ascontiguousarray(np.asarray(re_grid, dtype=float))
    # out6 (4,) holds energy and drop OMA, and out7 (2, n_re) holds through OMA for each r_e.
    energy_outputs = np.zeros(4)
    through_outputs = np.zeros((2, coupling_ratios.size))
    _physics_normalized_node_outputs(float(x0), float(x1), bits, warm_bits, samples, float(tau_ui), float(tr_ui),
        coupling_ratios, energy_outputs, through_outputs)
    p1, td = helper_pattern_densities(bits)
    # c_mean = <u>_time / <u>_static is the mean-energy correction of the node.
    return {"u_td": energy_outputs[0], "u_st": energy_outputs[1], "c_mean": energy_outputs[0] / energy_outputs[1],
        "oma_drop_td": energy_outputs[2], "oma_drop_st": energy_outputs[3],
            "oma_thru_td": through_outputs[0].copy(), "oma_thru_st": through_outputs[1].copy(),
                "re": coupling_ratios, "p1": p1, "td": td,
            "samples_per_bit": samples}


# mean-energy correction c = <u>_time / <u>_static of one normalized node (drop, loss, heat).
def physics_normalized_mean_correction(
    x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of bit level 0 - type float scalar
    x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of bit level 1 - type float scalar
    bits: ArrayLike,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type ArrayLike of length n_bits
    tau_ui: float,  # tau_ui = tau_p/UI (1) - photon energy lifetime in unit intervals - type float scalar
    tr_ui: float,  # tr_ui = t_r/UI (1) - 10-90 % rise time of the junction-charge edge in unit intervals - type float scalar
    **kw: ArrayLike | int | None,  # kw = options (mixed units) - re_grid, samples_per_bit or n_warm forwarded to physics_normalized_node - type ArrayLike, int scalar or None for each keyword
) -> float:  # return = c_mean (1) - time-domain mean energy divided by the static two-level mean - type float scalar
    # the full node run supplies c_mean among its outputs.
    return physics_normalized_node(x0, x1, bits, tau_ui, tr_ui, **kw)["c_mean"]


# l(x) = 1/(1 + x^2) — the static normalized stored energy at detuning x.
@njit(cache=True)
def _physics_lorentzian(
    x: float,  # x = x (1) - detuning 2 Delta/kappa in half-widths - type float scalar
) -> float:  # return = l (1) - static stored energy in units of the on-resonance energy - type float scalar
    # l(x) = 1/(1 + x^2) is the squared magnitude of the static field -j/(1 + j x).
    return 1.0 / (1.0 + x * x)


# largest |level_diff| over the phases, refined by the parabola vertex (the OMA definition of eye.py).
@njit(cache=True)
def _physics_refined_oma(
    level_diff: np.ndarray,  # level_diff = P_1 - P_0 (u or P_in units) - difference of conditional level means at each phase - type float array of length n_phase
) -> float:  # return = OMA (u or P_in units) - parabola-refined peak of the absolute level difference - type float scalar
    n_phase = level_diff.shape[0]
    abs_diff = np.empty(n_phase)
    # OMA counts the level difference of either polarity.
    for j in range(n_phase):
        abs_diff[j] = abs(level_diff[j])  # |P_1 - P_0| at phase j
    # the parabola vertex refines the discrete maximum between samples.
    _j_best, _d, peak = _helper_best_phase(abs_diff)
    return peak


# one normalized node (module comments).
# Simulates the cyclic pattern `bits` (warm-up n_warm bits, then n + 1 recorded bits) at s samples per UI.
# Writes out6 (4,) = (u_td, u_st with the pattern's p1, oma_drop_td, oma_drop_st) and out7 (2, n_re) =
# (oma_thru_td, oma_thru_st) per r_e.
@njit(cache=True)
def _physics_normalized_node_outputs(
    x0: float,  # x0 = x_0 (1) - static detuning 2 Delta/kappa of bit level 0 - type float scalar
    x1: float,  # x1 = x_1 (1) - static detuning 2 Delta/kappa of bit level 1 - type float scalar
    bits: np.ndarray,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type uint8 array of length n
    n_warm: int,  # n_warm = n_warm (1) - bits run before recording starts - type int scalar
    s: int,  # s = s (1) - samples per unit interval - type int scalar
    tau_ui: float,  # tau_ui = tau_p/UI (1) - photon energy lifetime in unit intervals - type float scalar
    tr_ui: float,  # tr_ui = t_r/UI (1) - 10-90 % rise time of the junction-charge edge in unit intervals - type float scalar
    re_grid: np.ndarray,  # re_grid = r_e (1) - ratios kappa_e/kappa for the through-port OMA - type float array of length n_re
    out6: np.ndarray,  # out6 = (u_td, u_st, oma_drop_td, oma_drop_st) (u units) - destination for energy and drop OMA - type float array of length 4
    out7: np.ndarray,  # out7 = (oma_thru_td, oma_thru_st) (P_in units) - destination for through OMA at each r_e - type float array of shape (2, n_re)
) -> None:  # return = effect (1) - fill out6 and out7 for this node - type None
    # n is the number of bits in the cyclic pattern.
    n = bits.shape[0]
    # n + 1 bits are recorded so phases up to 2 UI after each of the n bits stay in the record.
    n_tot = n_warm + n + 1
    h = 1.0 / s                                        # h = 1/s is the step in UI
    half_rate = 0.5 / tau_ui                           # 1/(2 tau_p) - the field decay rate (1/UI)
    beta = -1j * half_rate                             # forcing -i/(2 tau_p)
    dx = x1 - x0                                       # detuning swing between the two levels
    # the single-pole edge e(t) relaxes toward the current bit by this factor per half step
    edge_decay = math.exp(-0.5 * h * _LN9 / tr_ui) if tr_ui > 0.0 else 0.0
    b_rec = np.empty((n + 1) * s, np.complex128)       # b at the recorded samples
    # the edge state starts at the bit that precedes the warm-up.
    edge = float(bits[(-n_warm) % n])
    # b is the normalized field amplitude, with stored energy u = |b|^2.
    b = -1j / (1.0 + 1j * (x0 + dx * edge))            # start in the static state of the first bit
    # advance the cyclic pattern one bit at a time through warm-up and recording.
    for i in range(n_tot):
        # the pattern is cyclic, so the bit index wraps modulo n.
        bit = float(bits[(i - n_warm) % n])
        # a zero rise time switches the edge to the new bit at the bit boundary.
        if tr_ui <= 0.0:
            edge = bit
        # samples are stored only after the warm-up bits.
        recording = i >= n_warm
        base = (i - n_warm) * s  # first recorded sample of this bit
        # take s exponential steps of h across this bit.
        for j in range(s):
            # store the field at the start of each recorded step.
            if recording:
                b_rec[base + j] = b  # sample j of the recorded bit at offset base
            # the edge relaxes toward the bit over each half step to give the start, midpoint and end values.
            edge0 = edge
            edge_mid = bit + (edge0 - bit) * edge_decay  # edge value after the first half step
            edge1 = bit + (edge_mid - bit) * edge_decay  # edge value after the second half step
            # db/dt = -(1 + j x) b/(2 tau_p) - j/(2 tau_p) gives the rate lambda = -(1 + j x)/(2 tau_p) with x = x0 + dx e.
            lam0 = -half_rate * (1.0 + 1j * (x0 + dx * edge0))
            lam_mid = -half_rate * (1.0 + 1j * (x0 + dx * edge_mid))  # rate lambda at the step midpoint
            lam1 = -half_rate * (1.0 + 1j * (x0 + dx * edge1))  # rate lambda at the step end
            b = _physics_mode_step(b, beta, lam0, lam_mid, lam1, h)
            edge = edge1
    u_sum = 0.0
    # the time-average energy u = |b|^2 runs over the n recorded bits.
    for k in range(n * s):
        z = b_rec[k]  # z is the recorded field at sample k
        u_sum += z.real * z.real + z.imag * z.imag  # u = |b|^2 at this sample
    n_ones = 0
    # the recorded pattern's own mark density weights the static mean.
    for k in range(n):
        n_ones += int(bits[k])  # count the ones in the pattern
    # p1_emp is the fraction of ones in the pattern.
    p1_emp = n_ones / n
    lor0 = _physics_lorentzian(x0)
    lor1 = _physics_lorentzian(x1)
    # time-domain mean energy, static two-level mean energy and static drop OMA.
    out6[0] = u_sum / (n * s)
    out6[1] = p1_emp * lor1 + (1.0 - p1_emp) * lor0  # static mean p1 l(x1) + (1 - p1) l(x0)
    out6[3] = abs(lor1 - lor0)  # static drop OMA |l(x1) - l(x0)|
    n_re = re_grid.shape[0]
    # static through OMA is 4 r_e (1 - r_e) times the static drop OMA.
    for r in range(n_re):
        out7[1, r] = 4.0 * re_grid[r] * (1.0 - re_grid[r]) * abs(lor1 - lor0)  # 4 r_e (1 - r_e) |l(x1) - l(x0)|
    # a pattern without both levels has no conditional level difference, so its time-domain OMA is zero.
    if n_ones == 0 or n_ones == n:
        out6[2] = 0.0
        # clear the time-domain through OMA at each r_e.
        for r in range(n_re):
            out7[0, r] = 0.0
        # every output of this node is now written.
        return
    # conditional sums over the phases j in [0, 2s) - sample k s + j is labelled with bit k
    n_phase = 2 * s
    u_sum_by_bit = np.zeros((2, n_phase))
    im_sum_by_bit = np.zeros((2, n_phase))
    # accumulate u and Im(b) for each bit value and phase.
    for k in range(n):
        bit_k = bits[k]
        # each phase within two unit intervals after the start of bit k.
        for j in range(n_phase):
            z = b_rec[k * s + j]  # sample k s + j lies j samples after the start of bit k
            u_sum_by_bit[bit_k, j] += z.real * z.real + z.imag * z.imag  # add u = |b|^2 for this bit value
            im_sum_by_bit[bit_k, j] += z.imag  # add Im(b) for this bit value
    # the counts of ones and zeros turn the conditional sums into means.
    n1_f = float(n_ones)
    n0_f = float(n - n_ones)  # number of zeros in the pattern
    level_diff = np.empty(n_phase)
    # drop OMA in u units is the difference of the conditional mean energies at each phase.
    for j in range(n_phase):
        level_diff[j] = u_sum_by_bit[1, j] / n1_f - u_sum_by_bit[0, j] / n0_f  # mean u given bit 1 minus mean u given bit 0
    out6[2] = _physics_refined_oma(level_diff)
    # repeat the OMA search for the through port at each r_e.
    for r in range(n_re):
        r_e = re_grid[r]
        # form the through-power level difference at each phase.
        for j in range(n_phase):
            # through power / P_in = 1 + 4 r_e Im(b) + 4 r_e^2 u (module comments) - the 1 cancels in P1 - P0
            level_diff[j] = 4.0 * r_e * (im_sum_by_bit[1, j] / n1_f - im_sum_by_bit[0, j] / n0_f) + 4.0 * r_e * r_e * (
                u_sum_by_bit[1, j] / n1_f - u_sum_by_bit[0, j] / n0_f)
        out7[0, r] = _physics_refined_oma(level_diff)


# all (xc, w, tr, tau) nodes of one pattern, in parallel.
# out6 (nxc, nw, ntr, ntau, 4) and out7 (nxc, nw, ntr, ntau, 2, nre) as in `_physics_normalized_node_outputs`.
@njit(cache=True, parallel=True)
def _assembly_lut_group_nodes(
    ax_xc: np.ndarray,  # ax_xc = x_c (1) - midpoint detunings (x0 + x1)/2 - type float array of length nxc
    ax_w: np.ndarray,  # ax_w = w (1) - half swings |x1 - x0|/2 - type float array of length nw
    ax_tr: np.ndarray,  # ax_tr = t_r/UI (1) - edge rise times in unit intervals - type float array of length ntr
    ax_tau: np.ndarray,  # ax_tau = tau_p/UI (1) - photon energy lifetimes in unit intervals - type float array of length ntau
    s_tau: np.ndarray,  # s_tau = s (1) - samples per unit interval for each lifetime - type int64 array of length ntau
    re_grid: np.ndarray,  # re_grid = r_e (1) - ratios kappa_e/kappa for the through-port OMA - type float array of length nre
    bits: np.ndarray,  # bits = b_k (1) - cyclic bit pattern shared by every node - type uint8 array of length n_bits
    n_warm: int,  # n_warm = n_warm (1) - bits run before recording starts - type int scalar
    out6: np.ndarray,  # out6 = (u_td, u_st, oma_drop_td, oma_drop_st) (u units) - destination for each node - type float array of shape (nxc, nw, ntr, ntau, 4)
    out7: np.ndarray,  # out7 = (oma_thru_td, oma_thru_st) (P_in units) - destination for each node and r_e - type float array of shape (nxc, nw, ntr, ntau, 2, nre)
) -> None:  # return = effect (1) - fill out6 and out7 at every node - type None
    nxc = ax_xc.shape[0]
    nw = ax_w.shape[0]
    ntr = ax_tr.shape[0]
    ntau = ax_tau.shape[0]
    # each flat index names one (xc, w, tr, tau) node.
    total = nxc * nw * ntr * ntau
    for flat in prange(total):
        # flat index -> (ix, iw, ir, it), C order over (xc, w, tr, tau)
        it = flat % ntau
        r1 = flat // ntau
        ir = r1 % ntr
        r2 = r1 // ntr
        iw = r2 % nw
        ix = r2 // nw
        # read the midpoint detuning and half swing of this node.
        xc = ax_xc[ix]
        w = ax_w[iw]
        if w <= 0.0:                    # no swing - the static level, OMA 0
            static_energy = _physics_lorentzian(xc)
            out6[ix, iw, ir, it, 0] = static_energy
            out6[ix, iw, ir, it, 1] = static_energy
            out6[ix, iw, ir, it, 2] = 0.0
            out6[ix, iw, ir, it, 3] = 0.0
            # both through OMA entries are zero at every r_e.
            for f in range(2):
                # clear each r_e entry of this field.
                for r in range(out7.shape[5]):
                    out7[ix, iw, ir, it, f, r] = 0.0
            # the static node needs no time-domain run.
            continue
        # the two levels sit one half swing either side of the midpoint detuning.
        _physics_normalized_node_outputs(xc - w, xc + w, bits, n_warm, s_tau[it], ax_tau[it], ax_tr[ir], re_grid,
                            out6[ix, iw, ir, it], out7[ix, iw, ir, it])
