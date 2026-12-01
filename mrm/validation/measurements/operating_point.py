# Find the heater code for each ring with its assigned laser line and the other rings present.
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from mrm.params.realization.properties import PlantParams
from mrm.plant import electrical

from mrm.validation.measurements.bank import _physics_bus_segment_t2, physics_bank_gains
from mrm.validation.measurements.static_ring import StaticRing


# Replicas - heater codes under the aggressor (CAL-9a/b/c, VAL-6)
# compute heater codes (T, N) that hold all rings in world b at their lock points.
# mode selects StaticRing.physics_lock's rule.
# agg_r and agg_h give aggressor rises at ring and heater-resistor observers in K, with shape (T, N).
# each row is a time sample.
# a missing aggressor uses one row of zero rise.
# acquire each ring's first reachable order with its heater off at t_order_base in K.
# None uses t_base plus the first aggressor ring rise.
# hold that order for all samples.
# a resonance red of the line can therefore acquire the next bluer order.
# lock rings in layout.bus_order.
# each ring sees lines after upstream through transmission and bus loss.
# p_in_w overrides every line's bus-input power in W.
# bus_filter=False uses chip-input powers everywhere.
# lines='all' also includes the other TX lines' absorbed heat and drop leakage.
# solve the bank heat balance with N x N DC gain matrices so heater powers include crosstalk, Z_hr P_h = T_lock - T_base - Z_or P_abs - Z_jr P_j - Z_dr P_d - agg_r
# convert powers to codes through the driver law, heater TCR and realized DAC at each sample.
# flag negative power, u > 1 or exceeded voltage compliance in infeasible.
# clip codes to the DAC range.
# locks contains the single-ring lock points.
# t_pd_k (T, N) gives the bank's monitor-PD temperatures in K.
# it excludes the aggressor's direct heat at the PD.
# axes - T = time samples, N = rings, L = laser lines.
def _solver_bank_codes(
    pp: PlantParams,  # pp = bank (mixed units) - realized rings, thermal coupling, heater drivers and laser lines - type PlantParams
    b: int,  # b = world (1) - device realization whose rings are locked - type int scalar
    *,
    t_base: float,  # t_base = t_base (K) - stage temperature - type float scalar
    bias: float,  # bias = bias (V) - reverse bias - type float scalar
    mode: str,  # mode = rule (1) - lock rule of StaticRing.physics_lock - type str scalar
    agg_r: ArrayLike | None = None,  # agg_r = rise_r (K) - aggressor rise at each ring observer per time sample, or None for one row of zero rise - type array-like, shape (T, N), or None
    agg_h: ArrayLike | None = None,  # agg_h = rise_h (K) - aggressor rise at each heater-resistor observer per time sample, or None for zero rise - type array-like, shape (T, N), or None
    modulate: bool = True,  # modulate = data (1) - NRZ at the datapath swing around the bias, with its junction and driver heat - type bool scalar
    t_order_base: float | None = None,  # t_order_base = T_order (K) - base temperature for acquiring each ring's order, or None for t_base plus the first aggressor ring rise - type float | None
    p_in_w: float | None = None,  # p_in_w = P_in (W) - bus-input power of every line, or None for the chip-input powers - type float | None
    lines: str = "all",  # lines = lines (1) - own for the probe line only, all to add the other TX lines' absorbed heat and drop leakage - type str scalar
    bus_filter: bool = True,  # bus_filter = filter (1) - filter lines through upstream rings and bus loss, False for chip-input powers everywhere - type bool scalar
) -> dict:  # return = bank (mixed units) - codes, p_w, u, t_heater_k and t_pd_k shape (T, N), t_lock_k shape (N,), infeasible flags, orders, locks, p_lines_at_ring_w shape (N, L) and driver law - type dict
    N = int(pp.n_rings)
    rings = [StaticRing(pp, b=b, n=n) for n in range(N)]
    # a missing aggressor contributes zero rise to the order search - otherwise its first sample does.
    agg_r_first = np.zeros(N) if agg_r is None else np.atleast_2d(agg_r)[0]
    orders = []
    # acquire each ring's first reachable order with its heater off.
    for n, ring in enumerate(rings):
        # NRZ uses the datapath levels around the bias - without data both levels sit at the bias.
        v_lo, v_hi = ring.physics_nrz_levels(bias) if modulate else (bias, bias)
        p_j, p_d = ring.physics_data_heat(v_lo, v_hi, enable=modulate)
        # heater-off ring temperature - the order base plus the ring rise from junction and driver heat.
        t_floor_k = ((t_base + agg_r_first[n] if t_order_base is None else float(t_order_base))
                     + ring.z["jr"] * p_j + ring.z["dr"] * p_d)
        # seek the order at the mean of the two junction levels.
        orders.append(ring.helper_first_order(ring.lam_line, 0.5 * (v_lo + v_hi), t_floor_k))
    # locks in bus order - each ring sees the lines as the rings before it on the bus left them (single forward pass, as the plant's bus walk - the bus segment loss included)
    locks = [None] * N
    p_lines_at_ring = np.zeros((N, rings[0].p_lines_w.size))
    # p_in_w overrides every line's bus-input power.
    p_at = (rings[0].p_lines_w.copy() if p_in_w is None else np.full(rings[0].p_lines_w.size, float(p_in_w)))
    seg_t2 = _physics_bus_segment_t2(pp, b)
    # lock rings in layout.bus_order so each ring sees the lines left by the rings before it.
    for q, n in enumerate(np.asarray(pp.layout.bus_order, dtype=np.int64).reshape(-1)):
        # bus_filter=False uses chip-input powers everywhere - otherwise each later bus segment applies its loss.
        if q > 0 and bus_filter:
            # each later bus segment multiplies the line powers by its transmission.
            p_at = p_at * seg_t2
        ring = rings[n]
        p_lines_at_ring[n] = p_at
        locks[n] = ring.physics_lock(mode=mode, t_base=t_base, p_in_w=float(p_at[ring.line]), bias_v=bias,
                             modulate=modulate, order=orders[n], lines=lines, p_lines_w=p_at)
        # the locked ring filters the lines for the rings after it.
        if bus_filter:
            # without data the ring is CW at the bias.
            lo, hi = ring.physics_nrz_levels(bias) if modulate else (bias, None)
            o = ring.physics_optics(ring.lam_lines, [locks[n].t_ring_k], None, lo, hi)
            # NRZ data is at level 1 half the time - CW has no level 1.
            rho_ = 0.5 if modulate else 0.0
            # multiply the lines by the level-averaged through transmission at the lock temperature.
            p_at = p_at * (rho_ * o["thru1"][0] + (1.0 - rho_) * o["thru0"][0])
    # solve the N x N heater gains for heater powers (T, N) at every aggressor sample
    G = physics_bank_gains(pp, b)
    t_lock_k = np.array([lp.t_ring_k for lp in locks])
    p_abs_w = np.array([lp.p_abs_w for lp in locks])
    p_j_w = np.array([lp.p_j_w for lp in locks])
    p_d_w = np.array([lp.p_d_w for lp in locks])
    # a missing aggressor uses one row of zero rise.
    agg_r = np.zeros((1, N)) if agg_r is None else np.atleast_2d(agg_r)
    # a missing heater-resistor rise is zero at every sample.
    agg_h = np.zeros_like(agg_r) if agg_h is None else np.atleast_2d(agg_h)
    # Z_hr P_h = T_lock - T_base - Z_or P_abs - Z_jr P_j - Z_dr P_d - agg_r - this is the right side before the aggressor term.
    rhs = t_lock_k - t_base - G["or"] @ p_abs_w - G["jr"] @ p_j_w - G["dr"] @ p_d_w
    # solve the crosstalk-coupled heater gains for the heater powers at each sample.
    p_heater_w = np.linalg.solve(G["hr"], (rhs[None, :] - agg_r).T).T
    # heater-resistor temperature T_H = T_base + Z_hh P_h + Z_oh P_abs + Z_jh P_j + Z_dh P_d + agg_h.
    t_heater_k = (t_base + p_heater_w @ G["hh"].T + (G["oh"] @ p_abs_w + G["jh"] @ p_j_w + G["dh"] @ p_d_w)[None, :]
                  + agg_h)
    # monitor-PD temperature from the bank's own heat sources - it excludes the aggressor's direct heat at the PD.
    t_pd_k = t_base + p_heater_w @ G["hp"].T + (G["op"] @ p_abs_w + G["jp"] @ p_j_w + G["dp"] @ p_d_w)[None, :]
    codes = np.zeros_like(p_heater_w)
    u = np.zeros_like(p_heater_w)
    compliance_ok = np.ones(p_heater_w.shape, bool)
    # convert powers to codes through the driver law, heater TCR and realized DAC at each sample.
    for n, ring in enumerate(rings):
        u[:, n] = ring.physics_u_from_power(p_heater_w[:, n], t_heater_k[:, n])
        # negative drive has no code - clip codes to the DAC range.
        codes[:, n] = ring.physics_u_to_code(np.clip(u[:, n], 0.0, None))
        compliance_ok[:, n] = ring.validation_compliance_ok(p_heater_w[:, n], t_heater_k[:, n])
    # flag negative power, u > 1 or exceeded voltage compliance as infeasible.
    return {"codes": codes, "p_w": p_heater_w, "u": u, "t_lock_k": t_lock_k, "t_heater_k": t_heater_k,
            "t_pd_k": t_pd_k, "infeasible": (p_heater_w < 0) | (u > 1.0) | ~compliance_ok, "orders": orders,
            "locks": locks, "p_lines_at_ring_w": p_lines_at_ring,
            "law": {v: k for k, v in electrical.DRIVER_LAWS.items()}[rings[0].law]}


# Statistics of one die's codes (T, N) over one aggressor period - per-lane swing, maxima and minima.
# axes - T = time samples, N = rings.
def _helper_code_stats(
    codes: np.ndarray,  # codes = codes (codes) - one die's heater codes over one aggressor period - type float64 ndarray, shape (T, N)
) -> dict:  # return = stats (codes) - swing, lane offsets, code range and per-lane swing, maxima and minima - type dict
    cmax, cmin = codes.max(axis=0), codes.min(axis=0)
    # the per-lane swing is the code maximum minus the minimum over the period.
    sw = cmax - cmin
    # lane offsets are max - min over lanes of the per-lane code maxima and minima.
    return {"swing": [float(sw.min()), float(sw.max())],
            "lane_offsets": {"at_code_maxima": float(cmax.max() - cmax.min()),
                             "at_code_minima": float(cmin.max() - cmin.min())},
            "code_range": [float(cmin.min()), float(cmax.max())],
            "per_lane_swing": sw.tolist(), "per_lane_max": cmax.tolist(), "per_lane_min": cmin.tolist()}


# the median over dies of one `_helper_code_stats` output (a number, a [lo, hi] pair or the lane-offset dict).
def _helper_median_stats(
    stats: list[dict],  # stats = per_die (codes) - one _helper_code_stats output per die - type list[dict]
    output: str,  # output = statistic (1) - lane_offsets, swing, code_range or another scalar key of the statistics - type str scalar
) -> dict[str, float] | list[float] | float:  # return = median (codes) - the lane-offset dict, a [lo, hi] pair or a number - type dict[str, float] | list[float] | float
    # the lane-offset dict takes the median of each entry.
    if output == "lane_offsets":
        return {k: float(np.median([s["lane_offsets"][k] for s in stats])) for k in ("at_code_maxima",
                                                                                   "at_code_minima")}
    # a [lo, hi] pair takes the median of each end.
    if output in ("swing", "code_range"):
        lo = float(np.median([s[output][0] for s in stats]))
        hi = float(np.median([s[output][1] for s in stats]))
        # the two medians form the reported [lo, hi] pair.
        return [lo, hi]
    return float(np.median([s[output] for s in stats]))
