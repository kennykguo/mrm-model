# Resolve optical monitor hardware, gains and noise from the realized device.
from __future__ import annotations

from numpy.typing import ArrayLike
from mrm.units import K_B
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from mrm.units import Q_E
from dataclasses import dataclass
import math
import numpy as np
from mrm.core.timing import validation_rate_period_ticks
from mrm.core.timing import validation_duration_ticks
import warnings
from mrm.plant.sensors.constants import (
    ADC_REF_MONITOR_PD, ADC_REF_PACKAGE_BASE, ADC_REF_SITES, ADC_REF_T_K_DEFAULT, AFE_INTEGRATE_DUMP,
    AFE_RC, AFE_TYPES, NPR, NPW, PAT2_T_INT_S, PR_ADC_UNIT, PR_BG, PR_GAIN_ERR, PR_IBASE, PR_INL_BOW,
    PR_OFFSET, PR_RESP, PW_A_TICK, PW_DARK_EA, PW_DARK_I0, PW_DARK_T0, PW_DNL, PW_DT, PW_GAIN_SCALE,
    PW_LSB, PW_MU, PW_S_TIA, PW_TEMPCO, PW_T_REF, REF_TAP_SLOT_BASE, _DEFAULT_DARK_EA_EV, _DEFAULT_T0_K,
    _FLICKER_F_MIN_HZ, _FLICKER_PER_DECADE,
)
from mrm.plant.sensors.flicker_spectrum import (
    packing_flicker_coefficient_tables, physics_front_end_flicker_coefficients,
)
from mrm.plant.sensors.settings import (
    packing_ring_parameter_array, packing_world_parameter_array, physics_device_converter_bow,
)


# Realized monitor-channel hardware for B worlds and N rings, SI.
# build with `build` or `from_plant_params`.
# nothing is sampled here - realize owns the uncertainty draws.
# the exceptions are the INL bow and the DNL thresholds, which are functions of the device seed.
@dataclass
class MonitorHw:

    B: int
    N: int
    dt_s: float                  # plant tick, s
    afe_type: int                # AFE_RC or AFE_INTEGRATE_DUMP
    window_ticks: int            # integrate_dump window W, ticks (0 for rc)
    period_ticks: int            # ADC sample period P per ring, ticks
    adc_bits: int                # ADC resolution, bits
    code_max: int                # 2^adc_bits - 1
    shot_on: int                 # 1 - shot noise on (fidelity.shot_noise)
    stuck_flagged: int           # 1 - a stuck converter marks its samples invalid
    phase: np.ndarray            # (N,) int64 sample phases in ticks (adc_mux)
    latency_ticks: np.ndarray    # (B,) int64 ADC latency, ticks
    pga_gains: np.ndarray        # (G,) float64 (empty = gain 1)
    pr: np.ndarray               # (B, N, NPR) packed per-ring parameters (PR_*)
    pw: np.ndarray               # (B, NPW) packed per-world parameters (PW_*)
    fl_coef: np.ndarray          # (B, J, N_FLICKER_COEF) flicker coefficients (columns _FL_*)
    slot_base: int = 0           # counter-RNG slot offset of this bank
    stream: str = "adc_monitor"  # noise stream of the TIA/flicker draws - DNL/INL use stream + '_dnl' / '_inl'
    afe_tau_s: float = 0.0       # rc AFE time constant, s (0 for integrate_dump)
    device_seeds: np.ndarray | None = None  # (B,) int64 device seeds (DNL thresholds) - set by from_plant_params
    adc_ref_site: int = ADC_REF_PACKAGE_BASE  # ADC_REF_* - where the ADC reference sits (ring.monitor.adc_ref_site)
    channels_per_adc: int = 1    # adc_mux - rings per converter (ring n on converter n // C)

    # ADC LSB at PGA gain 1, A per code, (B,).
    # axes - B = simulated worlds.
    @property
    def physics_current_per_code(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
    ) -> (
        NDArray[np.float64]  # return = delta_I (A/code) - input current per code at unity gain - type float64 ndarray, shape (B,)
    ):
        return self.pw[:, PW_LSB].copy()


    # return the ADC reference temperature in K, shaped (B, N).
    # monitor_pd uses t_pd_k and defaults to the dark-current reference temperature.
    # package_base uses t_base_k and defaults to the ADC trim temperature, which gives no reference-drift error.
    # a 1-D base temperature is always per world.
    # the engine uses this same site rule each tick.
    # package temperature includes thermal.t_base_k + thermal.xpu_rise_k.
    # converter self-heating is not modeled.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_converter_reference_temperature(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> (
        NDArray[np.float64]  # return = T_ADC (K) - physical reference temperature used by each converter - type float64 ndarray, shape (B,N)
    ):
        B, N = self.B, self.N
        # select the physical site whose temperature moves the voltage reference.
        if self.adc_ref_site == ADC_REF_MONITOR_PD:
            # a local converter needs the monitor diode temperature to calculate its reference drift.
            if t_pd_k is None:
                return np.ascontiguousarray(np.broadcast_to(self.pw[:, PW_DARK_T0][:, None], (B, N))).copy()
            # expose one local reference temperature per ring and world.
            return packing_ring_parameter_array(t_pd_k, B, N, "t_pd_k")
        # a package-referenced converter needs the shared base temperature.
        if t_base_k is None:
            return np.ascontiguousarray(np.broadcast_to(self.pw[:, PW_T_REF][:, None], (B, N))).copy()
        # t is the supplied base temperature in kelvin.
        t = np.asarray(t_base_k, dtype=np.float64)
        if t.ndim == 1:                                  # a 1-D base temperature is per world, never per ring
            t = t.reshape(-1, 1)
        return packing_ring_parameter_array(t, B, N, "t_base_k")


    # build from SI values.
    # Arrays broadcast - per ring (B, N) for responsivity, background_fraction, baseline_a, adc_offset_codes, adc_gain_error_frac, adc_inl_bow_lsb - per world (B,) for the rest.
    # a 1-D array of length N is per ring (pass a per-world array as (B, 1)).
    # defaults are fallbacks for tests - presets own the real values.
    # the 2 us integration window is a printed PAT-2 example.
    # the 250 kHz ADC rate is inferred from integration plus up to 2 us de-integration.
    # the 2 us ADC latency assumes one de-integration interval.
    # the 16-bit ADC width is inferred from RX monitor codes and remains disputed.
    # see docs/research/01_LIGHTMATTER_PUBLIC.md and archive/docs/handoff/core_control_api.md.
    # dark current defaults to zero, with inferred E_a=0.37 eV and reference temperature 25 C.
    # converter errors default to zero, and the default has no PGA.
    # afe_type - 'integrate_dump' (the default - window integration_window_s, whole ticks, <= the ADC period) or 'rc' (afe_tau_s).
    # adc_rate_hz is the sample rate PER RING - the ADC period must be whole ticks.
    # adc_mux - with channels_per_adc = C, ring n is served by converter n // C.
    # 'round_robin' staggers ring n by floor((n mod C) P / C) ticks.
    # one integrating converter (the PAT-2 dual-slope ADC, whose integrator is the converter) serves its C rings in turn, so their integrate-and-dump windows must not overlap - C W <= P (checked).
    # the conversion (de-integration) time is not modelled - it is carried by adc_latency_s.
    # a shared dual-slope converter also needs C (W + T_deint) <= P, which the preset's adc_rate_hz must respect.
    # 'bank' samples every ring at phase 0 (simultaneous sample-and-hold - a front end per ring ahead of the shared quantizer - assumed meaning).
    # Under both orders the C rings share the quantizer's DNL thresholds and INL bow (adc_inl_bow_lsb must be equal for them - checked).
    # the per-ring adc_offset_codes and adc_gain_error_frac belong to the front end and stay per ring.
    # adc_ref_site ('package_base' default, or 'monitor_pd' - ADC_REF_SITES) - where the reference whose tempco adc_ref_tempco_per_k acts sits (`adc_temperature`) - monitor_pd needs channels_per_adc = 1 (one converter per ring, at its PD).
    # adc_full_scale_a - input current at code 2^bits - 1 (PGA 1).
    # dark_activation_ev - E_a in eV (0.35-0.38 eV, materials notes section 10).
    # adc_dnl_lsb - peak |DNL| (clipped to 1).
    # input_noise_a_per_rt_hz - one-sided input-referred white current noise density - flicker_corner_hz its 1/f corner.
    # shot_noise = fidelity.shot_noise.
    # stuck_flagged - a stuck converter marks its samples invalid (monitor_valid False, as the channel doc says) - False models a silent stuck fault.
    # axes - A = gain settings, B = simulated worlds, N = rings or lanes.
    @classmethod
    def assembly_monitor_hardware(
        cls: type[MonitorHw],  # cls = record (1) - sensor hardware record type - type type[MonitorHw]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - plant tick duration - type float scalar
        *,
        responsivity_a_per_w: ArrayLike,  # responsivity_a_per_w = R_PD (A/W) - signal current per incident optical watt - type array-like, broadcast to (B,N)
        adc_full_scale_a: ArrayLike,  # adc_full_scale_a = I_FS (A) - full-scale input current at unity gain - type array-like, broadcast to (B,)
        gain_scale: ArrayLike = 1.0,  # gain_scale = g (1) - device-wide monitor gain factor - type array-like, broadcast to (B,)
        dark_i0_a: ArrayLike = 0.0,  # dark_i0_a = I_0 (A) - dark current at the reference temperature - type array-like, broadcast to (B,)
        dark_t0_k: ArrayLike = _DEFAULT_T0_K,  # dark_t0_k = T_0 (K) - dark-current reference temperature - type array-like, broadcast to (B,)
        dark_activation_ev: ArrayLike = _DEFAULT_DARK_EA_EV,  # dark_activation_ev = E_a (eV) - photodiode dark-current activation energy - type array-like, broadcast to (B,)
        background_fraction: ArrayLike = 0.0,  # background_fraction = eta_bg (1) - fraction of background light collected - type array-like, broadcast to (B,N)
        baseline_a: ArrayLike = 0.0,  # baseline_a = I_base (A) - analog current subtracted before the gain stage - type array-like, broadcast to (B,N)
        afe_type: str | int = "integrate_dump",  # afe_type = front_end (1) - analog converter front-end mode - type str | int
        integration_window_s: float = PAT2_T_INT_S,  # integration_window_s = T_int (s) - integration window duration - type float scalar
        afe_tau_s: float | None = None,  # afe_tau_s = tau (s) - first-order analog front-end time constant - type float scalar or None
        adc_rate_hz: float = 250e3,  # adc_rate_hz = f_s (Hz) - conversion sample rate - type float scalar
        adc_latency_s: ArrayLike = 2e-6,  # adc_latency_s = d (s) - delay from sampling to digital release - type array-like, broadcast to (B,)
        adc_bits: int = 16,  # adc_bits = b (bits) - converter code width - type int scalar
        adc_offset_codes: ArrayLike = 0.0,  # adc_offset_codes = c_off (codes) - additive ADC offset - type array-like, broadcast to (B,N)
        adc_gain_error_frac: ArrayLike = 0.0,  # adc_gain_error_frac = epsilon_g (1) - fractional converter gain error - type array-like, broadcast to (B,N)
        adc_inl_bow_lsb: ArrayLike = 0.0,  # adc_inl_bow_lsb = b_INL (LSB) - converter integral nonlinearity at midscale - type array-like, broadcast to (B,N)
        adc_dnl_lsb: ArrayLike = 0.0,  # adc_dnl_lsb = delta_DNL (LSB) - converter threshold spread - type array-like, broadcast to (B,)
        input_noise_a_per_rt_hz: ArrayLike = 0.0,  # input_noise_a_per_rt_hz = i_n (A/sqrt(Hz)) - input-referred white current noise amplitude density - type array-like, broadcast to (B,)
        flicker_corner_hz: ArrayLike = 0.0,  # flicker_corner_hz = f_c (Hz) - frequency at which flicker and white noise densities agree - type array-like, broadcast to (B,)
        flicker_f_min_hz: float = _FLICKER_F_MIN_HZ,  # flicker_f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar
        flicker_f_max_hz: float | None = None,  # flicker_f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
        flicker_per_decade: int = _FLICKER_PER_DECADE,  # flicker_per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
        adc_ref_tempco_per_k: ArrayLike = 0.0,  # adc_ref_tempco_per_k = alpha_ref (1/K) - converter reference temperature coefficient - type array-like, broadcast to (B,)
        adc_ref_t_k: ArrayLike = ADC_REF_T_K_DEFAULT,  # adc_ref_t_k = T_ref (K) - reference trim temperature - type array-like, broadcast to (B,)
        pga_gains: ArrayLike = (),  # pga_gains = G (1) - available programmable analog gains - type array-like, broadcast to (A,)
        channels_per_adc: int = 1,  # channels_per_adc = n_mux (channels) - number of rings sharing one converter - type int scalar
        mux_order: str = "round_robin",  # mux_order = order (1) - parallel bank or round-robin conversion order - type str scalar
        shot_noise: bool = True,  # shot_noise = enable_shot (1) - include detector shot noise - type bool scalar
        stuck_flagged: bool = True,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type bool scalar
        slot_base: int = 0,  # slot_base = j_rng (1) - counter offset separating random draws - type int scalar
        stream: str = "adc_monitor",  # stream = stream (1) - named random stream - type str scalar
        adc_ref_site: str | int = "package_base",  # adc_ref_site = site (1) - physical site of the converter voltage reference - type str | int
    ) -> (
        MonitorHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type MonitorHw
    ):
        dt = float(dt_s)
        # map the hardware selection to the compiled front-end transfer.
        afe = AFE_TYPES[afe_type] if isinstance(afe_type, str) else int(afe_type)
        # the filter coefficients depend on a known analog front end.
        if afe not in (AFE_RC, AFE_INTEGRATE_DUMP):
            raise ValueError(f"afe_type must be one of {tuple(AFE_TYPES)}")
        period = validation_rate_period_ticks(adc_rate_hz, dt, "ring.monitor.adc_rate_hz")
        # the integrating converter collects a finite window before each conversion edge.
        if afe == AFE_INTEGRATE_DUMP:
            # the integrating path needs its physical acquisition duration.
            if integration_window_s is None:
                raise ValueError("afe_type integrate_dump needs ring.monitor.integration_window_s")
            window = validation_duration_ticks(integration_window_s, dt, "ring.monitor.integration_window_s",
                                      allow_zero=False)
            # overlapping successive acquisition windows would count a tick twice.
            if window > period:
                raise ValueError(f"integration window ({window} ticks) exceeds the ADC period ({period} ticks): one "
                                 "integrate-and-dump channel cannot overlap its windows")
            tau = 0.0
            a_tick, mu = 1.0, 0.0
        else:
            # a decaying RC front end needs a positive response time.
            if afe_tau_s is None or not afe_tau_s > 0.0:
                raise ValueError("afe_type rc needs ring.monitor.afe_tau_s > 0")
            tau = float(afe_tau_s)
            window = 0
            # the exponential is the fraction of the analog state retained after one tick.
            a_tick, mu = math.exp(-dt / tau), 1.0 / tau
        lat = packing_world_parameter_array(adc_latency_s, B, "adc_latency_s")
        # schedule delivery after a whole number of simulation ticks in each world.
        lat_ticks = np.array([validation_duration_ticks(float(x), dt, "ring.monitor.adc_latency_s") for x in lat],
                             dtype=np.int64)
        bits = int(adc_bits)
        # the converter code and queue packing support at most 32 unsigned data bits.
        if not 1 <= bits <= 32:
            raise ValueError("adc_bits must be in 1..32")
        # the largest unsigned code is one below the number of quantization levels.
        code_max = (1 << bits) - 1
        fs = packing_world_parameter_array(adc_full_scale_a, B, "adc_full_scale_a")
        # converting current into codes requires a positive finite full scale.
        if not np.all(np.isfinite(fs) & (fs > 0)):
            raise ValueError("adc_full_scale_a must be finite and > 0")
        # expand differential nonlinearity to one setting per device.
        dnl = packing_world_parameter_array(adc_dnl_lsb, B, "adc_dnl_lsb")
        # threshold spread is a magnitude and must be nonnegative.
        if np.any(dnl < 0):
            raise ValueError("adc_dnl_lsb must be >= 0")
        # larger threshold shifts can change the order of neighboring codes.
        if np.any(dnl > 1.0):
            warnings.warn("adc_dnl_lsb > 1 LSB clipped to 1 (thresholds must stay monotone)", stacklevel=2)
            # cap the spread at one LSB to keep converter thresholds ordered.
            dnl = np.minimum(dnl, 1.0)
        cpa = int(channels_per_adc)
        # each multiplexer group must serve at least one channel.
        if cpa < 1:
            raise ValueError("channels_per_adc must be >= 1")
        # round-robin shares the sample period across channels of one ADC.
        if mux_order == "round_robin":
            # stagger the conversion phase by the position within the multiplexer group.
            phase = np.array([((n % cpa) * period) // cpa for n in range(N)], dtype=np.int64)
            # warn when one converter cannot fit its channels' integration windows within the period.
            if afe == AFE_INTEGRATE_DUMP and cpa > 1 and cpa * window > period:
                raise ValueError(
                    f"adc_mux round_robin: {cpa} rings share one integrating converter, so their {window}-tick "
                    f"integration windows need {cpa} x {window} = {cpa * window} ticks per ADC period, which is only "
                    f"{period} ticks (overlapping windows of one integrator; shorten "
                    "ring.monitor.integration_window_s, lower ring.monitor.adc_rate_hz or use adc_mux.order bank)")
        # bank mode samples all rings on the same phase.
        elif mux_order == "bank":
            phase = np.zeros(N, dtype=np.int64)
        else:
            # an unknown schedule does not define a sampling phase for the converter.
            raise ValueError("mux_order must be 'round_robin' or 'bank'")
        # locate the physical temperature used to scale the converter reference.
        site = ADC_REF_SITES.get(adc_ref_site, -1) if isinstance(adc_ref_site, str) else int(adc_ref_site)
        # the selected reference site must supply a modeled temperature.
        if site not in ADC_REF_SITES.values():
            raise ValueError(f"adc_ref_site must be one of {tuple(ADC_REF_SITES)}")
        # a per-ring diode temperature cannot represent one shared converter beside several rings.
        if site == ADC_REF_MONITOR_PD and cpa > 1:
            raise ValueError("adc_ref_site monitor_pd puts each ring's converter at its own PD, but "
                             f"channels_per_adc = {cpa} rings share one converter")
        # integer division assigns rings to their physical converter.
        unit = np.arange(N) // cpa
        pr = np.zeros((B, N, NPR))
        pr[:, :, PR_RESP] = packing_ring_parameter_array(responsivity_a_per_w, B, N, "responsivity_a_per_w")
        # store per-ring optical collection and analog calibration in the ring parameter columns.
        pr[:, :, PR_BG] = packing_ring_parameter_array(background_fraction, B, N, "background_fraction")
        pr[:, :, PR_IBASE] = packing_ring_parameter_array(baseline_a, B, N, "baseline_a")
        pr[:, :, PR_GAIN_ERR] = packing_ring_parameter_array(adc_gain_error_frac, B, N, "adc_gain_error_frac")
        pr[:, :, PR_OFFSET] = packing_ring_parameter_array(adc_offset_codes, B, N, "adc_offset_codes")
        pr[:, :, PR_INL_BOW] = packing_ring_parameter_array(adc_inl_bow_lsb, B, N, "adc_inl_bow_lsb")
        pr[:, :, PR_ADC_UNIT] = unit[None, :]
        # rings on a shared converter must use its common static transfer error.
        if cpa > 1:
            bow = pr[:, :, PR_INL_BOW]
            # different bow values inside a group conflict with the single converter model.
            if np.any(bow != bow[:, (unit * cpa)]):
                raise ValueError("adc_inl_bow_lsb: the rings that share one converter (adc_mux, ring n on converter "
                                 "n // channels_per_adc) share its INL bow (physics_device_converter_bow(..., channels_per_adc))")
        noise = packing_world_parameter_array(input_noise_a_per_rt_hz, B, "input_noise_a_per_rt_hz")
        pw = np.zeros((B, NPW))
        pw[:, PW_GAIN_SCALE] = packing_world_parameter_array(gain_scale, B, "gain_scale")
        pw[:, PW_DARK_I0] = packing_world_parameter_array(dark_i0_a, B, "dark_i0_a")
        pw[:, PW_DARK_T0] = packing_world_parameter_array(dark_t0_k, B, "dark_t0_k")
        # multiply the activation energy in electronvolts by elementary charge to store joules.
        pw[:, PW_DARK_EA] = packing_world_parameter_array(dark_activation_ev, B, "dark_activation_ev") * Q_E
        pw[:, PW_S_TIA] = noise ** 2
        pw[:, PW_LSB] = fs / code_max
        pw[:, PW_TEMPCO] = packing_world_parameter_array(adc_ref_tempco_per_k, B, "adc_ref_tempco_per_k")
        pw[:, PW_T_REF] = packing_world_parameter_array(adc_ref_t_k, B, "adc_ref_t_k")
        pw[:, PW_DNL] = dnl
        # retain the one-tick RC decay and continuous rate used to propagate signal and noise.
        pw[:, PW_A_TICK] = a_tick
        pw[:, PW_MU] = mu
        pw[:, PW_DT] = dt
        fc_hz = packing_world_parameter_array(flicker_corner_hz, B, "flicker_corner_hz")
        coefs = [physics_front_end_flicker_coefficients(float(noise[b] ** 2), float(fc_hz[b]), afe_type=afe,
                                      period_s=period * dt, window_s=window * dt, tau_s=tau,
                                      f_min_hz=flicker_f_min_hz, f_max_hz=flicker_f_max_hz,
                                      per_decade=flicker_per_decade) for b in range(B)]
        gains = np.asarray(pga_gains, dtype=np.float64).reshape(-1)
        # a selected gain must scale the current by a finite positive factor.
        if gains.size and not np.all(np.isfinite(gains) & (gains > 0)):
            raise ValueError("pga_gains must be finite and > 0")
        return cls(B=int(B), N=int(N), dt_s=dt, afe_type=afe, window_ticks=int(window), period_ticks=int(period),
                   adc_bits=bits, code_max=code_max, shot_on=int(bool(shot_noise)),
                   stuck_flagged=int(bool(stuck_flagged)), phase=phase, latency_ticks=lat_ticks, pga_gains=gains,
                   pr=pr, pw=pw, fl_coef=packing_flicker_coefficient_tables(coefs), slot_base=int(slot_base), stream=str(stream),
                   afe_tau_s=tau, adc_ref_site=int(site), channels_per_adc=cpa)


    # build from `mrm.params.realize` output (`PlantParams` - fields of mrm/params/realization/properties.py).
    # Uses pp.monitor, pp.timing (dt, ADC period, window, monitor latency ticks after the latency scale), pp.flags.shot_noise and pp.seeds['device'] (INL bow draw from ring.monitor.adc_inl_lsb - DNL thresholds via hw.device_seeds).
    # an absent ring.monitor.dark_activation_ev takes 0.37 eV (inferred, materials notes docs/research/02_MATERIALS.md section 10 - realize defaults it the same way).
    # baseline_a, mux_order, stuck_flagged and flicker_f_min_hz default to the MonitorParams fields (ring.monitor.baseline_ua, adc_mux.order, stuck_flagged, flicker_band_min_hz) - a keyword argument overrides them.
    # the ADC reference site is ring.monitor.adc_ref_site (MonitorParams.adc_ref_site).
    # reject ring.monitor.reference_tap.present with NotImplementedError.
    # PlantParams does not build the reference tap or tx.monitor_ref.* channels.
    # the optics also does not remove the tap's coupling_frac share from bus power.
    # the Python building blocks (`reference_tap`, SensingBank(ref_tap=...)) remain for hand-built studies.
    # axes - B = simulated worlds, N = rings or lanes.
    @classmethod
    def assembly_monitor_from_plant(
        cls: type[MonitorHw],  # cls = record (1) - sensor hardware record type - type type[MonitorHw]
        pp: PlantParams,  # pp = device (mixed units) - realized plant hardware and timing - type PlantParams
        *,
        baseline_a: ArrayLike | None = None,  # baseline_a = I_base (A) - analog current subtracted before the gain stage - type array-like, broadcast to (B,N) or None
        mux_order: str | None = None,  # mux_order = order (1) - parallel bank or round-robin conversion order - type str scalar or None
        stuck_flagged: bool | None = None,  # stuck_flagged = flag_stuck (1) - mark repeated stuck-converter samples as invalid - type bool scalar or None
        flicker_f_min_hz: float | None = None,  # flicker_f_min_hz = f_min (Hz) - lower flicker band limit - type float scalar or None
        flicker_f_max_hz: float | None = None,  # flicker_f_max_hz = f_max (Hz) - upper flicker band limit - type float scalar or None
        flicker_per_decade: int = _FLICKER_PER_DECADE,  # flicker_per_decade = n_dec (1) - number of flicker poles per decade - type int scalar
        adc_ref_t_k: ArrayLike = ADC_REF_T_K_DEFAULT,  # adc_ref_t_k = T_ref (K) - reference trim temperature - type array-like, broadcast to (B,)
    ) -> (
        MonitorHw  # return = hardware (mixed units) - configured sensor transfer, timing and noise model - type MonitorHw
    ):
        m, t = pp.monitor, pp.timing
        # the engine has no reference-tap channels or bus-power split, so automatic construction would misrepresent the hardware.
        if bool(getattr(m, "ref_tap_present", False)):
            raise NotImplementedError(
                "ring.monitor.reference_tap.present is true, but the reference tap is not built from PlantParams: the "
                "engine has no tx.monitor_ref.* channels and the optics do not take its coupling_frac share of the "
                "bus power (docs/reference/HOW-A-RUN-WORKS.md, 'Features not built yet'). Remove the key; for a hand-built study use "
                "MonitorHw.assembly_monitor_hardware(...).assembly_reference_tap() with SensingBank(ref_tap=...)")
        B, N = int(pp.batch), int(pp.n_rings)
        dt = float(t.dt_s)
        # use the realized analog baseline when no override was supplied.
        if baseline_a is None:
            bl = getattr(m, "baseline_a", None)
            # (B, 1) - one baseline per world.
            # a flat (B,) array would read as per ring when B == N (build's 1-D rule)
            baseline_a = 0.0 if bl is None else np.asarray(bl, dtype=float).reshape(-1, 1)
        # preserve the configured channel multiplexing order when no override was supplied.
        if mux_order is None:
            mux_order = str(getattr(m, "mux_order", "round_robin"))
        # use the device fault reporting policy when the caller leaves it unspecified.
        if stuck_flagged is None:
            stuck_flagged = bool(getattr(m, "stuck_flagged", True))
        # use the model's low-frequency cutoff when no explicit flicker band was requested.
        if flicker_f_min_hz is None:
            flicker_f_min_hz = float(getattr(m, "flicker_band_min_hz", _FLICKER_F_MIN_HZ))
        inl = np.asarray(m.adc_inl_lsb, dtype=float).reshape(-1)
        cpa = int(m.channels_per_adc)
        # share static INL error among rings on the same physical converter.
        bow = physics_device_converter_bow(pp.seeds["device"], N, inl, channels_per_adc=cpa) if np.any(inl > 0) else 0.0
        afe = int(m.afe_type)
        # convert stored joules to the builder's electronvolt convention.
        ea_ev = m.dark_activation_j.reshape(-1) / Q_E
        if "ring.monitor.dark_activation_ev" not in (getattr(pp, "values", None) or {}):
            # an E_a of 0 would make the dark current temperature-independent, but the law is Arrhenius - an absent key takes the inferred default (materials notes section 10), the same value realize uses
            ea_ev = np.full(B, _DEFAULT_DARK_EA_EV)
        # combine the optical, analog and digital settings on the common plant clock.
        hw = cls.assembly_monitor_hardware(
            B, N, dt, responsivity_a_per_w=m.responsivity_a_per_w, adc_full_scale_a=m.adc_full_scale_a.reshape(-1),
            gain_scale=m.gain_scale.reshape(-1), dark_i0_a=m.dark_i0_a.reshape(-1),
            dark_t0_k=np.nan_to_num(m.dark_t0_k.reshape(-1), nan=_DEFAULT_T0_K),
            dark_activation_ev=ea_ev, background_fraction=m.background_fraction,
            baseline_a=baseline_a, afe_type=afe,
            integration_window_s=(t.integration_window_ticks * dt if afe == AFE_INTEGRATE_DUMP else None),
            afe_tau_s=(m.afe_tau_s if afe == AFE_RC else None), adc_rate_hz=1.0 / (m.adc_period_ticks * dt),
            adc_latency_s=np.asarray(t.monitor_latency_ticks).reshape(-1) * dt, adc_bits=m.adc_bits,
            adc_offset_codes=m.adc_offset_codes, adc_gain_error_frac=m.adc_gain_error_frac, adc_inl_bow_lsb=bow,
            adc_dnl_lsb=m.adc_dnl_lsb.reshape(-1), input_noise_a_per_rt_hz=m.input_noise_a_per_rt_hz.reshape(-1),
            flicker_corner_hz=m.flicker_corner_hz.reshape(-1), flicker_f_min_hz=flicker_f_min_hz,
            flicker_f_max_hz=flicker_f_max_hz, flicker_per_decade=flicker_per_decade,
            adc_ref_tempco_per_k=m.adc_ref_tempco_per_k.reshape(-1), adc_ref_t_k=adc_ref_t_k,
            pga_gains=m.pga_gains, channels_per_adc=cpa, mux_order=mux_order,
            shot_noise=bool(pp.flags.shot_noise), stuck_flagged=stuck_flagged,
            adc_ref_site=str(getattr(m, "adc_ref_site", "package_base")))
        hw.device_seeds = packing_world_parameter_array(pp.seeds["device"], B, "pp.seeds['device']", np.int64)
        return hw


    # a reference-tap channel built from this monitor channel.
    # it keeps this channel's AFE and ADC, but has its own responsivity, dark current, full scale and analog baseline (default none - the drop channel's baseline is set for the drop current, not for the tap), its own noise stream and the slot offset REF_TAP_SLOT_BASE.
    # Its optical input is the tap coupling times the bus power (the caller computes it - no background term).
    # axes - B = simulated worlds, N = rings or lanes.
    def assembly_reference_tap(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        *,
        responsivity_a_per_w: ArrayLike | None = None,  # responsivity_a_per_w = R_PD (A/W) - signal current per incident optical watt - type array-like, broadcast to (B,N) or None
        dark_i0_a: ArrayLike | None = None,  # dark_i0_a = I_0 (A) - dark current at the reference temperature - type array-like, broadcast to (B,) or None
        adc_full_scale_a: ArrayLike | None = None,  # adc_full_scale_a = I_FS (A) - full-scale input current at unity gain - type array-like, broadcast to (B,) or None
        baseline_a: ArrayLike = 0.0,  # baseline_a = I_base (A) - analog current subtracted before the gain stage - type array-like, broadcast to (B,N)
        stream: str = "adc_monitor_ref",  # stream = stream (1) - named random stream - type str scalar
    ) -> (
        MonitorHw  # return = reference (mixed units) - separate reference monitor using the configured sample timing - type MonitorHw
    ):
        pr = self.pr.copy()
        pw = self.pw.copy()
        # the reference tap can use a different photodiode responsivity from the ring monitor.
        if responsivity_a_per_w is not None:
            pr[:, :, PR_RESP] = packing_ring_parameter_array(responsivity_a_per_w, self.B, self.N, "responsivity_a_per_w")
        pr[:, :, PR_BG] = 0.0
        pr[:, :, PR_IBASE] = packing_ring_parameter_array(baseline_a, self.B, self.N, "baseline_a")
        # replace the dark-current calibration when a separate reference diode is specified.
        if dark_i0_a is not None:
            pw[:, PW_DARK_I0] = packing_world_parameter_array(dark_i0_a, self.B, "dark_i0_a")
        # changing full scale changes the current represented by one converter code.
        if adc_full_scale_a is not None:
            # divide full-scale current by the largest code to obtain amperes per code.
            pw[:, PW_LSB] = packing_world_parameter_array(adc_full_scale_a, self.B, "adc_full_scale_a") / self.code_max
        # reuse the sample timing and distinguish the reference tap's random stream.
        return MonitorHw(B=self.B, N=self.N, dt_s=self.dt_s, afe_type=self.afe_type, window_ticks=self.window_ticks,
                         period_ticks=self.period_ticks, adc_bits=self.adc_bits, code_max=self.code_max,
                         shot_on=self.shot_on, stuck_flagged=self.stuck_flagged, phase=self.phase.copy(),
                         latency_ticks=self.latency_ticks.copy(), pga_gains=self.pga_gains.copy(), pr=pr, pw=pw,
                         fl_coef=self.fl_coef.copy(), slot_base=self.slot_base + REF_TAP_SLOT_BASE, stream=stream,
                         afe_tau_s=self.afe_tau_s,
                         device_seeds=None if self.device_seeds is None else self.device_seeds.copy(),
                         adc_ref_site=self.adc_ref_site, channels_per_adc=self.channels_per_adc)


    # return unquantized ADC codes for input photodiode current i_a in A.
    # broadcast to (B, N).
    # include baseline subtraction, PGA gain, reference drift, gain error, and offset.
    # exclude noise, INL, DNL, and clipping.
    # t_adc_k defaults to the ADC trim temperature.
    # calibration replicas and tests use this static transfer.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_ideal_monitor_code(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        i_a: ArrayLike,  # i_a = I (A) - current at the analog monitor input - type array-like, broadcast to (B,N)
        pga_select: ArrayLike = 0,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N)
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
    ) -> (
        NDArray[np.float64]  # return = c_ideal (codes) - continuous converter output before quantization - type float64 ndarray, shape (B,N)
    ):
        current_a = packing_ring_parameter_array(i_a, self.B, self.N, "i_a")
        pga_gain = 1.0
        # apply the selected programmable gain when the front end has gain settings.
        if self.pga_gains.size:
            # clip requested gain indices to the supported settings.
            pga_gain = self.pga_gains[np.clip(np.asarray(pga_select), 0, self.pga_gains.size - 1)]
        # use the trim temperature when no reference temperature was supplied.
        reference_temp_k = (
            self.pw[:, PW_T_REF][:, None] if t_adc_k is None else packing_ring_parameter_array(t_adc_k, self.B, self.N, "t_adc_k")
        )
        # reference drift rescales the analogue voltage represented by each code.
        reference_gain_factor = (
            1.0 + self.pw[:, PW_TEMPCO][:, None] * (reference_temp_k - self.pw[:, PW_T_REF][:, None])
        )
        # convert current above baseline to ideal codes with gain, reference correction and channel offset.
        return ((current_a - self.pr[:, :, PR_IBASE]) * pga_gain / self.pw[:, PW_LSB][:, None]
                * (1.0 + self.pr[:, :, PR_GAIN_ERR])
                / reference_gain_factor + self.pr[:, :, PR_OFFSET])


    # Small-signal monitor gain, ADC codes per W of optical power at the PD, (B, N) - gain_scale R g (1 + gain_err) / (LSB (1 + tc (T_adc - T_ref))).
    # Times 1e-6 it is `monitor_codes_per_uw_at_drop`, the lumped monitor gain that calibration can identify (before the drop-port transfer, which the optics owns).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_optical_to_code_gain(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        pga_select: ArrayLike = 0,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N)
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
    ) -> (
        NDArray[np.float64]  # return = dc/dP (codes/W) - local signal gain from input optical power to ADC output - type float64 ndarray, shape (B,N)
    ):
        one = self.physics_ideal_monitor_code(1.0, pga_select, t_adc_k) - self.physics_ideal_monitor_code(0.0, pga_select, t_adc_k)   # codes per A
        # multiply codes per ampere by responsivity and optical gain scale to obtain codes per watt.
        return one * self.pw[:, PW_GAIN_SCALE][:, None] * self.pr[:, :, PR_RESP]


    # return (signal_current_a, physics_photodiode_dark_current), each shaped (B, N).
    # signal current includes responsivity, monitor gain, and stray bus light.
    # dark current depends on PD temperature.
    # optical powers use W, and t_pd_k uses K.
    # its default is the dark-current reference temperature.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_signal_and_dark_currents(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        p_pd_w: ArrayLike,  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
    ) -> tuple[
        NDArray[np.float64],  # return[0] = I_signal (A) - photo-generated current including collected background - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[1] = I_dark (A) - thermally generated background current - type float64 ndarray, shape (B,N)
    ]:
        drop_power_w = packing_ring_parameter_array(p_pd_w, self.B, self.N, "p_pd_w")
        background_power_w = packing_ring_parameter_array(p_bg_w, self.B, self.N, "p_bg_w")
        # use the dark-current reference temperature when no diode temperature was supplied.
        pd_temp_k = (
            np.broadcast_to(self.pw[:, PW_DARK_T0][:, None], (self.B, self.N))
            if t_pd_k is None
            else packing_ring_parameter_array(t_pd_k, self.B, self.N, "t_pd_k")
        )
        # responsivity converts incident optical power and collected background to signal current.
        signal_current_a = (
            self.pw[:, PW_GAIN_SCALE][:, None]
            * self.pr[:, :, PR_RESP]
            * (drop_power_w + self.pr[:, :, PR_BG] * background_power_w)
        )
        reference_current_a = self.pw[:, PW_DARK_I0][:, None]
        reference_temp_k = self.pw[:, PW_DARK_T0][:, None]
        # the Arrhenius exponent compares the actual and reference inverse temperatures.
        activation_j = self.pw[:, PW_DARK_EA][:, None]
        # handle invalid array entries independently of valid temperature entries.
        with np.errstate(divide="ignore", invalid="ignore"):
            # apply the dark-current law only where reference current and absolute temperatures are positive.
            photodiode_dark_current_a = np.where(
                reference_current_a > 0,
                reference_current_a * np.exp(-(activation_j / K_B) * (1.0 / pd_temp_k - 1.0 / reference_temp_k)),
                0.0,
            )
        return (
            signal_current_a,
            photodiode_dark_current_a,
        )


    # return one sample's white-noise RMS current in A, shaped (B, N).
    # include TIA noise and optional shot noise.
    # variance is S/(2*window_s) for integrate-and-dump and S/(4*tau_s) for RC.
    # S is the one-sided current-noise PSD in A^2/Hz.
    # this reference is independent of tick size.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_white_current_noise(
        self: MonitorHw,  # self = bank (mixed units) - monitor hardware calibration and timing - type MonitorHw
        i_sig_a: ArrayLike,  # i_sig_a = I_sig (A) - signal photocurrent - type array-like, broadcast to (B,N)
        i_dark_a: ArrayLike = 0.0,  # i_dark_a = I_dark (A) - diode background current in the dark - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.float64]  # return = sigma_I (A) - RMS white noise over the analog front-end bandwidth - type float64 ndarray, shape (B,N)
    ):
        # charge carriers from both signal and dark current contribute shot noise.
        total_current_a = packing_ring_parameter_array(i_sig_a, self.B, self.N, "i_sig_a") + packing_ring_parameter_array(i_dark_a, self.B, self.N, "i_dark_a")
        # independent current noise sources add as spectral densities before bandwidth weighting.
        white_psd_a2_per_hz = (
            self.pw[:, PW_S_TIA][:, None] + (2.0 * Q_E * np.abs(total_current_a) if self.shot_on else 0.0)
        )
        # a boxcar of duration T has one-sided equivalent noise bandwidth 1/(2T).
        if self.afe_type == AFE_INTEGRATE_DUMP:
            # take the square root after multiplying the density by the acquisition bandwidth.
            return np.sqrt(white_psd_a2_per_hz / (2.0 * self.window_ticks * self.dt_s))
        # a first-order RC filter has one-sided equivalent noise bandwidth 1/(4 tau).
        return np.sqrt(white_psd_a2_per_hz / (4.0 * self.afe_tau_s))
