"""Checks the streaming metric accumulators and the record specs of mrm.sim.metrics.

Read this first
---------------
The engine computes its metrics online, tick by tick, in accumulators; it does not keep the full trace. Traces are
recorded decimated (mean | min | max | last per window). The tests check:

- The accumulators updated every plant tick equal the metrics computed from the full trace (a 10 ms plant run and a
  synthetic run with every lock state transition), via the independent NumPy reference validation_scores_from_full_trace.
- A 5 us spike in a 1 s run decimated to 1 ms gives excursion_count == 1, and the min/max envelope keeps the spike
  that the 1 ms mean hides.
- Record reducers (mean | min | max | last) and multi-tick steps; histogram mass; BER windows.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from numba import njit

from mrm.sim.metrics import (AI_ABOVE0, MetricsSpec, MetricsState, RecordSet, RecordSpec, TR, assembly_record_envelope,
                             validation_scores_from_full_trace, packing_accumulate_world_scores, packing_record_step, packing_run_scores)


def _metrics_state(B, N, spec=None, dt=1e-6, hist=True):
    """(spec, MetricsState) for B worlds and N rings at tick dt (s); default spec: 5 pm lock threshold, 1 pm
    hysteresis, BER windows of 1 ms."""
    spec = spec or MetricsSpec(lock_threshold_pm=5.0, hysteresis_pm=1.0, ber_sample_period_s=1e-3)
    st = MetricsState.assembly_score_buffers(spec, B, N, dt, fwhm_max_m=330e-12, fsr_max_m=10.3e-9, code_lo=0, code_hi=65535,
                            histogram=hist)
    return spec, st


def _feed_traces(st, det, k0=0, **kw):
    """Run packing_accumulate_world_scores over (T, B, N) traces, starting at tick k0. det: detuning (m). Keyword arguments give the
    other per-tick inputs (zero by default). Returns the inputs used, as keywords for validation_scores_from_full_trace."""
    T, B, N = det.shape
    z = np.zeros((T, B, N))
    order = kw.get("order", np.zeros((T, B, N), np.int64))
    wrong = kw.get("wrong", np.zeros((T, B, N), bool))
    rel = kw.get("reloma", z)
    orc = kw.get("oracle", z)
    oru = kw.get("oracle_unr", z)
    ph = kw.get("p_heater_w", z)
    pa = kw.get("p_abs_w", z)
    reg = kw.get("reg", np.zeros((T, B, N), np.int64))
    pop = kw.get("popped", np.zeros((T, B, N), bool))
    ber = kw.get("ber", z)
    bits = kw.get("bits", z)
    ref = kw.get("lock_ref", z)
    st.packing_clear_scores(k0, kw.get("reg0", np.zeros((B, N), np.int64)))
    for t in range(T):
        for b in range(B):
            packing_accumulate_world_scores(np.int64(k0 + t), np.int64(1), st.mpf, st.mpi, det[t, b], ref[t, b], order[t, b],
                             wrong[t, b], rel[t, b], orc[t, b], oru[t, b], ph[t, b], pa[t, b], reg[t, b], pop[t, b],
                             ber[t, b], bits[t, b], st.af[b], st.ai[b], st.hist[b], st.runhist[b])
    return dict(order=order, wrong=wrong, reloma=rel, oracle=orc, oracle_unr=oru, p_heater_w=ph, p_abs_w=pa,
                reg=reg, popped=pop, ber=ber, bits=bits)


@njit(cache=True)
def _drive_scalar_trace(det, f, mpf, mpi, zi, zb, z, af, ai, hist, runhist, tv, rec_i, acc, cnt, idx, trace):
    """Feed a scalar detuning trace through the accumulators and the records, one tick at a time."""
    d = np.zeros(1)
    for k in range(det.shape[0]):
        d[0] = det[k]
        packing_accumulate_world_scores(k, 1, mpf, mpi, d, z, zi, zb, z, z, z, z, z, zi, zb, z, z, af, ai, hist, runhist)
        tv[f, 0] = det[k]
        packing_record_step(1, tv, rec_i, acc, cnt, idx, trace)


def _assert_metrics_equal(acc, ref, keys):
    """Assert that the metrics ``keys`` of acc (accumulators) and ref (full-trace reference) agree."""
    for k in keys:
        a, r = acc[k], ref[k]
        if isinstance(r, dict):
            for kk in r:
                np.testing.assert_allclose(a[kk], r[kk], rtol=1e-12, atol=0, err_msg=f"{k}[{kk}]")
        else:
            np.testing.assert_allclose(np.asarray(a, float), np.asarray(r, float), rtol=1e-10, atol=1e-300,
                                       equal_nan=True, err_msg=k)


# the metrics compared between the accumulators and the full-trace reference in the synthetic tests
COMPARED_METRICS = ("max_abs_detuning_pm", "mean_detuning_pm", "rms_detuning_pm", "max_abs_lock_error_pm",
                    "rms_lock_error_pm", "time_above_s", "excursion_count", "time_unlocked_s", "excursion_max_s",
                    "first_lock_s", "time_to_lock_s", "locked_final", "fsr_hop_events", "order_changes",
                    "wrong_line_s", "wrong_line_events", "wrong_line_final", "mean_reloma", "oma_penalty_db",
                    "oma_penalty_unrestricted_db", "mean_p_abs_w", "expected_errors", "bits", "ber_mean",
                    "ber_windows", "ber_windows_over_limit", "max_window_ber", "heater_energy_j",
                    "heater_sat_s", "heater_low_rail_s", "code_min_used", "code_max_used", "heater_range_used_codes",
                    "peak_slew_codes_per_s")


def test_accumulators_equal_trace_metrics_synthetic():
    """Every lock-state path (acquisition, excursions with hysteresis, relock on another order, ending unlocked),
    wrong-line entries, rails, slews: the streaming accumulators equal the full-trace reference exactly."""
    rng = np.random.default_rng(3)
    T, B, N = 4000, 2, 3
    spec, st = _metrics_state(B, N)
    t = np.arange(T)[:, None, None]
    det = 1e-12 * (40.0 * np.exp(-t / 300.0) * np.cos(t / 25.0 + np.arange(N))
                   + 4.5 * np.sin(t / 97.0 + 1.3 * np.arange(B)[:, None]) + rng.normal(0.0, 1.2, (T, B, N)))
    det[2500:2600, 0, 1] = 30e-12                      # a long excursion
    det[3990:, 1, 2] = 50e-12                          # ends unlocked
    order = np.where(t > 3000, 1, 0) * np.ones((T, B, N), np.int64)
    wrong = (np.sin(t / 50.0) > 0.95) & (np.arange(N) == 0)
    wrong = np.broadcast_to(wrong, (T, B, N)).copy()
    reg = np.clip((30000 + 20000 * np.sin(t / 400.0) * np.ones((T, B, N))).astype(np.int64), 0, 65535)
    reg[100:150] = 65535
    reg[200:220] = 0
    popped = np.broadcast_to((t % 10) == 0, (T, B, N)).copy()
    rel = rng.uniform(0.05, 0.3, (T, B, N))
    orc = rel * 1.2
    oru = rel * 1.3
    ph = rng.uniform(0.0, 0.03, (T, B, N))
    pa = rng.uniform(0.0, 2e-3, (T, B, N))
    ber = 10.0 ** rng.uniform(-14, -8, (T, B, N))
    bits = np.full((T, B, N), 50.0)
    reg0 = np.full((B, N), 1000, np.int64)
    kw = _feed_traces(st, det, k0=7, order=order, wrong=wrong, reloma=rel, oracle=orc, oracle_unr=oru, p_heater_w=ph,
                      p_abs_w=pa, reg=reg, popped=popped, ber=ber, bits=bits, reg0=reg0)
    acc = packing_run_scores(st)
    ref = validation_scores_from_full_trace(spec, 1e-6, det_m=det, code_lo=0, code_hi=65535, reg0=reg0, k0=7, **kw)
    _assert_metrics_equal(acc, ref, COMPARED_METRICS)
    assert np.all(acc["excursion_count"] >= 1)
    assert acc["locked_final"][1, 2] == False         # noqa: E712
    assert np.isnan(acc["time_to_lock_s"][1, 2])
    assert np.any(acc["fsr_hop_events"] > 0)
    assert np.all(acc["order_changes"] == 1)          # the order steps once, at t = 3001, locked or not
    # the histogram holds every tick once
    assert np.all(st.hist.sum(axis=2) == T)


def test_lock_reference_moves_the_lock_metrics():
    """Lock error about a reference (MetricsSpec.lock_reference 'target' or 'oracle'): a ring held 150 pm red of its
    line (a side-of-fringe or OMA lock) never "locks" about the line, but locks about its operating point; the
    streaming accumulators equal the full-trace reference with a time-varying reference too."""
    rng = np.random.default_rng(5)
    T, B, N = 3000, 1, 2
    t = np.arange(T)[:, None, None]
    ref = np.where(t < 1500, 150e-12, 140e-12) * np.ones((T, B, N))     # an operating point that moves once
    det = ref + 1e-12 * (30.0 * np.exp(-t / 200.0) + rng.normal(0.0, 1.0, (T, B, N)))
    det[2200:2210, 0, 1] += 12e-12                                      # one excursion of ring 1
    spec_line, st_line = _metrics_state(B, N)
    _feed_traces(st_line, det)
    m_line = packing_run_scores(st_line)
    assert not m_line["ever_locked"].any()
    spec, st = _metrics_state(B, N, MetricsSpec(lock_threshold_pm=5.0, hysteresis_pm=1.0, ber_sample_period_s=1e-3,
                                                lock_reference="target", lock_target_pm=150.0))
    assert np.allclose(st.ref, 150e-12)
    kw = _feed_traces(st, det, lock_ref=ref)
    acc = packing_run_scores(st)
    assert acc["ever_locked"].all() and acc["locked_final"].all()
    assert int(acc["excursion_count"][0, 1]) >= 1
    np.testing.assert_allclose(acc["max_abs_detuning_pm"], m_line["max_abs_detuning_pm"])
    ref_m = validation_scores_from_full_trace(spec, 1e-6, det_m=det, code_lo=0, code_hi=65535, reg0=np.zeros((B, N), np.int64),
                               lock_ref_m=ref, **kw)
    _assert_metrics_equal(acc, ref_m, COMPARED_METRICS)
    with pytest.raises(ValueError):
        MetricsSpec(lock_reference="target")
    with pytest.raises(ValueError):
        MetricsSpec(lock_reference="oracle", oracle=False)


def test_spike_survives_decimation():
    """A 5 us spike in a 1 s run decimated to 1 ms gives excursion_count == 1; the 1 ms mean hides it,
    the min/max envelope keeps it."""
    T = 1_000_000
    spec, st = _metrics_state(1, 1, MetricsSpec(lock_threshold_pm=5.0, hysteresis_pm=1.0, ber_sample_period_s=2.0),
                              hist=False)
    det = np.full(T, 1.0e-12)
    det[500_000:500_005] = 20e-12                       # 5 us at 20 pm
    z = np.zeros(1)
    zi = np.zeros(1, np.int64)
    zb = np.zeros(1, bool)
    st.packing_clear_scores(0, np.zeros((1, 1), np.int64))
    rs = RecordSet.assembly_record_buffers([RecordSpec("detuning_m", 1000, "mean")] + assembly_record_envelope("detuning_m", 1000), 1, 1, T)
    tv = np.zeros((len(TR), 1))
    _drive_scalar_trace(det, np.int64(TR["detuning_m"]), st.mpf, st.mpi, zi, zb, z, st.af[0], st.ai[0], st.hist[0],
                        st.runhist[0], tv, rs.rec_i, rs.acc[0], rs.cnt[0], rs.idx[0], rs.trace[0])
    m = packing_run_scores(st)
    assert int(m["excursion_count"][0, 0]) == 1
    assert m["excursion_max_s"][0, 0] == pytest.approx(5e-6, abs=1e-12)
    tr = rs.packing_completed_windows(1e-6)
    mean = tr["detuning_m@1000:mean"]["value"][:, 0, 0]
    mx = tr["detuning_m@1000:max"]["value"][:, 0, 0]
    assert mean.size == 1000
    assert np.all(mean < 5e-12)                         # the decimated mean never crosses the 5 pm threshold
    assert mx.max() == pytest.approx(20e-12)            # the envelope keeps the spike
    assert int(np.argmax(mx)) == 500


def test_record_reducers_and_multitick_steps():
    """mean / min / max / last over windows, and a multi-tick step of h ticks counts h times (exact multi-tick
    stepping)."""
    rs = RecordSet.assembly_record_buffers([("t_ring_k", 4, "mean"), ("t_ring_k", 4, "min"), ("t_ring_k", 4, "max"),
                          ("t_ring_k", 4, "last")], 1, 2, 16)
    tv = np.zeros((len(TR), 2))
    vals = np.arange(16, dtype=float)
    k = 0
    for h in (1, 1, 2, 4, 1, 1, 2, 4):            # 16 ticks in steps that never straddle a window
        tv[TR["t_ring_k"]] = vals[k]
        packing_record_step(np.int64(h), tv, rs.rec_i, rs.acc[0], rs.cnt[0], rs.idx[0], rs.trace[0])
        k += h
    tr = rs.packing_completed_windows(1e-6)
    mean = tr["t_ring_k@4:mean"]["value"][:, 0, 0]
    np.testing.assert_allclose(mean, [(0 + 1 + 2 * 2) / 4, 4.0, (8 + 9 + 2 * 10) / 4, 12.0])
    np.testing.assert_array_equal(tr["t_ring_k@4:min"]["value"][:, 0, 0], [0, 4, 8, 12])
    np.testing.assert_array_equal(tr["t_ring_k@4:max"]["value"][:, 0, 0], [2, 4, 10, 12])
    np.testing.assert_array_equal(tr["t_ring_k@4:last"]["value"][:, 0, 0], [2, 4, 10, 12])
    np.testing.assert_allclose(tr["t_ring_k@4:mean"]["t_s"], [4e-6, 8e-6, 12e-6, 16e-6])
    with pytest.raises(ValueError):
        RecordSpec("not_a_field")
    with pytest.raises(ValueError):
        RecordSet.assembly_record_buffers([("t_ring_k", 4, "mean"), ("t_ring_k", 4, "mean")], 1, 1, 8)


def test_ber_windows_and_time_above():
    spec = MetricsSpec(lock_threshold_pm=5.0, hysteresis_pm=1.0, ber_sample_period_s=10e-6, ber_limit=1e-9,
                       time_above_pm=(5.0, 20.0))
    _, st = _metrics_state(1, 1, spec)
    T = 100
    det = np.zeros((T, 1, 1))
    det[10:15] = 30e-12
    ber = np.full((T, 1, 1), 1e-12)
    ber[40:50] = 1e-6                                   # one bad 10-tick window
    _feed_traces(st, det, ber=ber, bits=np.full((T, 1, 1), 50.0))
    m = packing_run_scores(st)
    assert int(m["ber_windows"][0, 0]) == 10
    assert int(m["ber_windows_over_limit"][0, 0]) == 1
    assert m["max_window_ber"][0, 0] == pytest.approx(1e-6)
    assert m["time_above_s"]["5pm"][0, 0] == pytest.approx(5e-6)
    assert m["time_above_s"]["20pm"][0, 0] == pytest.approx(5e-6)
    assert st.ai[0, 0, AI_ABOVE0 + 1] == 5


def test_metrics_spec_validation_and_config():
    with pytest.raises(ValueError):
        MetricsSpec(reloma_definition="oma_db")
    with pytest.raises(ValueError):
        MetricsSpec(allowed_assignments="sometimes")
    with pytest.raises(ValueError):
        MetricsSpec(lock_threshold_pm=1.0, hysteresis_pm=2.0)
    from mrm import params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter")
    ms = MetricsSpec.assembly_scoring_settings(cfg)
    assert ms.lock_threshold_pm == 5.0 and ms.hysteresis_pm == 1.0 and ms.ber_sample_period_s == 2.0


@pytest.fixture(scope="module")
def plant_run():
    """A 10 ms lightmatter_2026_eight_ring_transmitter plant run (B = 2) with a per-tick record of every metric input."""
    from mrm import params
    from mrm.control.api import ControllerSpec
    from mrm.plant.plant import Plant
    from mrm.scenarios import registry as scenario_registry
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter", overrides=["sim.reset_ramp_s=1e-3"])
        pp = params.assembly_device_worlds(cfg, 2, seeds=11)
    sc = scenario_registry.assembly_scenario_from_config(cfg)
    spec = ControllerSpec.assembly_from_config(cfg, n_batch=2, nominal=cfg, scenario_drives=sc.helper_owned_actuators,
                                      scenario_offsets=sc.helper_offset_actuators)
    n = 10_000
    fields = ["detuning_m", "order", "reloma", "oracle_reloma", "p_heater_w", "p_abs_w", "heater_code", "ber"]
    plant = Plant(pp, sc, spec, record=[(f, 1, "last") for f in fields], record_ticks=n,
                  metrics=MetricsSpec.assembly_scoring_settings(cfg, oracle_period_ticks=1))
    # a heater staircase so that the code range, slew, energy and lock states all move
    codes = np.zeros((2, 8), np.int64)
    for i in range(10):
        codes[:] = 2000 * i
        plant.physics_advance_with_commands({"tx.heater": codes}, n // 10)
    return plant, n


def test_accumulators_equal_trace_metrics_plant(plant_run):
    """The accumulators of a 10 ms plant run equal the metrics computed from its full trace."""
    plant, n = plant_run
    tr = plant.io_recorded_traces()

    def recorded(f):
        return tr[f"{f}@1:last"]["value"]
    det = recorded("detuning_m")
    assert det.shape == (n, 2, 8)
    reg = recorded("heater_code").astype(np.int64)
    # latches: the staircase commands latch at 1000 i (+ controller latency 0)
    popped = np.zeros_like(reg, bool)
    popped[np.arange(0, n, n // 10)] = True
    acc = plant.helper_summarize_metrics()
    st = plant.metrics_state
    bits_zero = np.zeros_like(det)
    ber = recorded("ber")
    ref = validation_scores_from_full_trace(st.spec, plant.dt, det_m=det, order=recorded("order").astype(np.int64),
                             wrong=np.zeros_like(det, bool), reloma=recorded("reloma"),
                             oracle=recorded("oracle_reloma"), oracle_unr=recorded("oracle_reloma"),
                             p_heater_w=recorded("p_heater_w"), p_abs_w=recorded("p_abs_w"), reg=reg, popped=popped,
                             ber=ber, bits=bits_zero, code_lo=int(plant.P.he_lo), code_hi=int(plant.P.he_hi),
                             reg0=np.zeros((2, 8), np.int64), k0=0)
    _assert_metrics_equal(acc, ref, ("max_abs_detuning_pm", "mean_detuning_pm", "rms_detuning_pm", "time_above_s",
                                     "excursion_count", "time_unlocked_s", "excursion_max_s", "first_lock_s",
                                     "time_to_lock_s", "locked_final", "fsr_hop_events", "order_changes", "mean_reloma",
                                     "oma_penalty_db", "mean_p_abs_w", "heater_energy_j", "heater_sat_s",
                                     "heater_low_rail_s", "code_min_used", "code_max_used", "peak_slew_codes_per_s"))
    assert np.all(acc["code_max_used"] == 18000)
    assert np.all(acc["peak_slew_codes_per_s"] == pytest.approx(2000 / (1000 * plant.dt)))
    assert np.all(acc["heater_energy_j"] > 0)
    assert np.all(np.isfinite(acc["oma_penalty_db"]))


def test_missing_reading_invalidates_window_extrema_in_either_order():
    """The first and last sample of a window have the same effect on whether its extrema are known."""
    n_ticks = 4
    specs = [RecordSpec("t_ring_k", n_ticks, kind) for kind in ("mean", "min", "max", "last")]
    tv = np.zeros((len(TR), 1))
    for samples in ((np.nan, 2, 3, 4), (1, 2, np.nan, 4)):
        state = RecordSet.assembly_record_buffers(specs, 1, 1, n_ticks)
        for sample in samples:
            tv[TR["t_ring_k"]] = sample
            packing_record_step(1, tv, state.rec_i, state.acc[0], state.cnt[0], state.idx[0], state.trace[0])
        outputs = state.packing_completed_windows(1e-6)
        assert all(np.isnan(outputs[f"t_ring_k@4:{kind}"]["value"].item()) for kind in ("mean", "min", "max"))
        assert outputs["t_ring_k@4:last"]["value"].item() == 4


def test_record_memory_budget_counts_incomplete_windows_before_allocation():
    """Even with no complete trace sample, every requested channel needs per-ring accumulator storage."""
    specs = [RecordSpec("t_ring_k", 100, kind) for kind in ("min", "max", "mean")]
    with pytest.raises(MemoryError, match="record buffers"):
        RecordSet.assembly_record_buffers(specs, 1, 100_000_000, 0)

def test_histogram_matches_its_saved_edges_and_their_neighbors():
    """A bin is identified by the same interval in the online count and the exported detuning histogram."""
    from mrm.sim.scoring.accumulate import helper_detuning_bin
    spec = MetricsSpec(fine_bin_pm=1, coarse_bin_pm=4)
    st = MetricsState.assembly_score_buffers(spec, 1, 1, 1e-6, fwhm_max_m=2e-12, fsr_max_m=32e-12, code_lo=0, code_hi=7)
    edges = st.hist_edges_m
    for edge in edges[1:-1]:
        for reading in (np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf)):
            expected = int(np.searchsorted(edges, reading, side="right") - 1)
            assert helper_detuning_bin(reading, st.mpf, st.mpi) == expected
    assert helper_detuning_bin(-np.inf, st.mpf, st.mpi) == 0
    assert helper_detuning_bin(np.inf, st.mpf, st.mpi) == len(edges) - 2


def test_no_traffic_and_incomplete_windows_have_no_measured_peak_ber():
    """Empty time windows cannot establish zero BER. A partial window still contributes to the whole-run mean."""
    spec = MetricsSpec(ber_sample_period_s=2e-6, ber_limit=0.1)
    for bits, ber, number, expected_peak in [
        ([10], [0.4], 0, np.nan),
        ([0, 0], [np.nan, np.nan], 1, np.nan),
        ([0, 0, 10, 10, 50], [np.nan, np.nan, 0, 0.2, 0.3], 2, 0.1),
        ([0, 0, 10, 10], [np.nan, np.nan, 0, 0], 2, 0.0),
        ([10, 10, 10, 10], [0, np.nan, 0, 0.1], 2, np.nan),
        ([10, 10, 10, 10], [0, 0.1, np.nan, 0], 2, np.nan),
    ]:
        _, st = _metrics_state(1, 1, spec)
        d = np.zeros((len(bits), 1, 1))
        inputs = _feed_traces(st, d, bits=np.array(bits, float)[:, None, None], ber=np.array(ber)[:, None, None])
        observed = packing_run_scores(st)
        check = validation_scores_from_full_trace(spec, 1e-6, det_m=d, reg0=0, code_lo=0, code_hi=7, **inputs)
        _assert_metrics_equal(observed, check, ["ber_windows", "ber_windows_over_limit", "max_window_ber", "expected_errors", "ber_mean"])
        assert observed["ber_windows"].item() == number
        np.testing.assert_allclose(observed["max_window_ber"].item(), expected_peak, equal_nan=True)


def test_scoring_grid_and_reference_are_validated_at_the_source():
    """A requested fractional clock interval or missing reference cannot define the claimed measurement."""
    spec = MetricsSpec.assembly_scoring_settings({"metrics": {"lock_threshold_pm": {"value": 4.5}, "hysteresis_pm": 1}})
    assert spec.lock_threshold_pm == 4.5
    settings = MetricsSpec.assembly_scoring_settings({"metrics.ber_limit": 0.01, "metrics.histogram": False})
    assert settings.ber_limit == 0.01 and settings.histogram is False
    _, state = _metrics_state(1, 1, MetricsSpec(time_above_pm=(1.0000001, 1.0000002)))
    assert set(packing_run_scores(state)["time_above_s"]) == {"1.0000001pm", "1.0000002pm"}
    for width in (2.5e-6, 0.1e-6):
        with pytest.raises(ValueError, match="whole number|ticks"):
            _metrics_state(1, 1, MetricsSpec(ber_sample_period_s=width))
    with pytest.raises(ValueError, match="finite"):
        MetricsSpec(lock_reference="target", lock_target_pm=np.nan).packing_reference_detuning(1, 1)
    with pytest.raises(ValueError, match="finite"):
        MetricsSpec(lock_threshold_pm=np.inf)
