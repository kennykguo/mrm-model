// "Scenario": what the run tests. A plain paragraph (written by generate.py from the run's own numbers), the facts
// of the run, every disturbance input over time with the events and (when zoomed in) the controller steps, a
// timing diagram of one controller step, the events and every scenario input signal with its value.

import { deviceLabel } from "./run-labels.js";
import { experimentText, experimentFile, experimentTitle, experimentPurpose, label } from "./run-labels.js";
import { assetPath } from "./data.js";
import { renderExperimentResults } from "./experiment-results.js";
import { relayoutPlot, token } from './theme.js';
import { TimeStack, esc, cat, colOf, fmt, sgn, K0 } from './ui.js';
import { fmtNum } from './traces.js';

// plain names of the plant's scenario inputs (mrm.scenarios.generators.SIGNALS)
const SIG = {
  'thermal.t_base_k': ['Die base temperature', 'The package / TEC temperature under the die (ambient or soak).'],
  'thermal.xpu_rise_k': ['Die warming from a processor', 'A temperature rise of the whole die when a neighbouring processor changes power.'],
  'thermal.aggressor_w': ['Nearby heater power', 'Power into a separate heat source on the die, placed near ring 0 to disturb it.'],
  'laser.dfreq_hz': ['Laser frequency offset', 'Change of each line frequency (drift, sweep).'],
  'laser.power_delta_db': ['Laser power change', 'Change of each line power at the laser.'],
  'laser.line_enable': ['Laser line on/off', 'Power factor of each line, 0 = off, 1 = on.'],
  'optical.input_loss_delta_db': ['Chip input loss change', 'Change of the laser-to-chip loss (a fibre re-mate).'],
  'data.ones_density': ['Ones density', 'Fraction of ones in the data of each ring.'],
  'data.transition_density': ['Transition density', 'Transitions per bit of each ring (junction and driver heat).'],
  'data.swing_scale': ['Data swing factor', 'Factor on the driver swing; 0 stops the modulation.'],
  'data.driver_enable': ['Data traffic (driver on)', 'The driver of each ring sends data (1) or not (0).'],
  'tx.bias_offset_v': ['Bias offset', 'Added junction bias (ripple, droop).'],
  'tx.bias_v': ['Junction bias set point', 'The bias of each ring junction.'],
  'fault.adc_drop': ['Fault: ADC drops samples', 'The monitor ADC loses its samples.'],
  'fault.adc_stuck': ['Fault: ADC stuck', 'The monitor ADC repeats one code.'],
  'fault.adc_saturate': ['Fault: ADC saturates', 'The monitor ADC reads full scale.'],
  'fault.dac_glitch_codes': ['Fault: DAC glitch', 'Codes added to the heater DAC output.'],
  'fault.controller_reset': ['Fault: controller reset', 'The controller restarts from its initial state.'],
};
const LEVEL = { die: 'die', line: 'per line', ring: 'per ring', aggressor: 'per site' };

function series(sig, nF) {
  // [frame][column] from an inputs entry (frame means, or one constant value)
  if (sig.mean) return sig.mean;
  return Array.from({ length: nF }, () => sig.constant);
}

function valueText(sig) {
  const unit = sig.unit === 'frac' ? '' : sig.unit;
  const show = (v) => {
    if (sig.name === 'thermal.t_base_k') return `${(v - K0).toFixed(2)} °C`;
    if (sig.name === 'laser.dfreq_hz') return `${fmtNum(v * 1e-6)} MHz`;
    return `${fmtNum(v)}${unit ? ` ${unit}` : ''}`;
  };
  if (sig.constant) {
    const u = [...new Set(sig.constant.map((v) => v))];
    if (u.length === 1) return `${show(u[0])}${sig.constant.length > 1 ? ' (all)' : ''}`;
    if (sig.columns) return sig.columns.map((c, i) => `${c} ${show(sig.constant[i])}`).join(' · ');
    return sig.constant.map(show).join(', ');
  }
  return `${show(sig.range[0])} to ${show(sig.range[1])}`;
}

export class ScenarioView {
  constructor(root, { onSeek }) {
    this.root = root;
    this.para = root.querySelector('[data-role=para]');
    this.facts = root.querySelector('[data-role=facts]');
    this.response = new TimeStack(root.querySelector('#cardResponse .plotwrap'), { onSeek });
    this.zoomNote = root.querySelector('[data-role=zoom]');
    this.stack = new TimeStack(root.querySelector('#cardInputs .plotwrap'), { onSeek, height: 96 });
    this.timing = root.querySelector('[data-role=timing]');
    this.timingNote = root.querySelector('[data-role=timingNote]');
    this.events = root.querySelector('[data-role=events]');
    this.signals = root.querySelector('[data-role=signals]');
    this.allSignals = root.querySelector('#all-signals');
    this.allSignals.onchange = () => this.renderSignals();
    this.inputChoice = root.querySelector('[data-role=input-choice]');
    this.inputStat = root.querySelector('[data-role=input-stat]');
    this.inputChoice.onchange = this.inputStat.onchange = () => {
      this.renderPlot();
      if (this.frame != null) this.stack.setTime(this.S.tMs[this.frame]);
    };
    this.onSeek = onSeek;
    this.events.addEventListener('click', (e) => {
      const button = e.target.closest('button[data-t]');
      if (button) onSeek(Number(button.dataset.t));
    });
    this.zoomBound = false;
  }

  render(S, ring = 0) {
    this.S = S;
    renderExperimentResults(S, ring);
    this.ring = ring;
    const sm = S.scn.summary;
    const ins = Object.fromEntries((S.scn.inputs ? S.scn.inputs.signals : []).map((s) => [s.name, s]));
    const selected = this.inputChoice.value;
    this.inputChoice.replaceChildren(new Option('Overview', ''), ...Object.values(ins).map(s =>
      new Option(SIG[s.name]?.[0] || s.name, s.name)));
    this.inputChoice.value = ins[selected] ? selected : '';
    this.ins = ins;
    const recorded = experimentText(S.scn.plain_description || S.m.description);
    const purpose = S.run?.key ? experimentPurpose(S.run.name) : '';
    // The written purpose leads; the recording's own short note follows when it adds something.
    this.para.textContent = purpose || recorded;
    const lr = S.scn.lock_reference;
    this.root.querySelector('[data-role=run-title]').textContent = S.run?.key ? experimentTitle(S.run.name, S.run.key) : experimentText(S.m.title);
    const perRing = sm.per_ring || {};
    const worst = (values, pick) => (values || []).filter(Number.isFinite).reduce((m, v) => (m == null ? v : pick(m, v)), null);
    const berWorst = worst(perRing.ber_mean, Math.max);
    const berLimit = sm.ber_limit;
    const peak = sm.max_abs_lock_error_pm;
    const state = (ok) => (ok == null ? 'none' : ok ? 'good' : 'bad');
    const nominal = S.scn.population?.sampled_banks ? 'Nominal bank: ' : '';
    // Each tile pairs a result with the value a healthy run shows, so a new reader has something to compare against.
    const tiles = [
      { label: nominal ? nominal + 'rings locked at the end' : 'Rings locked at the end', value: sm.unlocked_rings == null ? '–' : `${S.nR - sm.unlocked_rings} of ${S.nR}`,
        kind: state(sm.unlocked_rings == null ? null : sm.unlocked_rings === 0), want: `Good: all ${S.nR}` },
      { label: 'Rings on a wrong laser line', value: sm.wrong_line_rings == null ? '–' : String(sm.wrong_line_rings),
        kind: state(sm.wrong_line_rings == null ? null : sm.wrong_line_rings === 0), want: 'Good: 0' },
      { label: 'Largest lock error while scored', value: fmt(peak, 'pm'),
        kind: state(Number.isFinite(peak) ? peak <= S.thr : null),
        want: `Good: within ±${fmt(S.thr)} pm` + (peak > S.thr ? ` · this is ${fmtNum(peak / S.thr)}× the band` : '') },
    ];
    if (berWorst != null && berLimit > 0) tiles.push({ label: 'Worst ring mean bit error rate', value: berWorst < 1e-300 ? '< 1e-300' : berWorst.toExponential(1),
      kind: state(berWorst <= berLimit), want: `Good: at most ${berLimit.toExponential(0)}` });
    const population = S.scn.population;
    if (population?.sampled_banks) tiles.push({ label: 'Sampled banks with every ring locked', value: `${population.all_rings_locked} of ${population.sampled_banks}`,
      kind: state(population.all_rings_locked === population.sampled_banks), want: `Good: all ${population.sampled_banks}` });
    const chip = { good: 'In range', bad: 'Out of range', none: 'No reference' };
    this.root.querySelector('[data-role=outcome]').innerHTML = tiles.map((t) =>
      `<div class="verdict-tile ${t.kind}"><dt>${esc(t.label)}</dt><dd>${esc(t.value)}</dd>` +
      `<span class="chip ${t.kind}">${chip[t.kind]}</span><small>${esc(t.want)}</small></div>`).join('');
    const criteria = S.scn.criteria || [];
    const passed = criteria.filter((c) => c.pass).length;
    const inRange = tiles.filter((t) => t.kind === 'good').length;
    const judged = tiles.filter((t) => t.kind !== 'none').length;
    const headline = this.root.querySelector('[data-role=headline]');
    const allGood = criteria.length ? passed === criteria.length : inRange === judged;
    headline.className = 'headline ' + (allGood ? 'good' : 'bad');
    headline.textContent = criteria.length
      ? `${passed === criteria.length ? 'Passed' : 'Did not pass'}: ${passed} of ${criteria.length} targets met` + (population?.sampled_banks ? ' across the sampled banks.' : '.')
      : `${allGood ? 'Meets' : 'Misses'} the standard checks: ${inRange} of ${judged} in range. This run set no targets of its own, so it is judged on the checks below.`;
    this.root.querySelector('[data-role=guide]').innerHTML = [
      ['Bank', `The ${S.nR} rings that share one bus waveguide. Ring 0 meets the light first.`],
      ['Line', 'One laser wavelength. Each ring is assigned one line and should modulate only that one.'],
      ['Locked', 'The heater is holding the ring’s resonance at its working point beside its laser line.'],
      ['Lock error', `How far the ring resonance sits from where it should be. Inside ±${fmt(S.thr)} pm the ring counts as locked. This is what the controller is trying to hold near zero.`],
      ['Bit error rate (BER)', berLimit > 0 ? `Fraction of bits predicted wrong. At or below ${berLimit.toExponential(0)} is good; 0.5 means the link carries no data.` : 'Fraction of bits predicted wrong. Lower is better; 0.5 means the link carries no data.'],
      ['OMA', 'Optical power difference between a one and a zero. Higher is better; it must stay above the dashed floor.'],
      ['Wrong line', 'A ring that settled on a neighbour’s laser wavelength. Any count above 0 is a failure, even if the lock error looks small.'],
      ['Grey area on a plot', 'Start-up time before scoring begins. Excursions there do not count.'],
      ['Scored', 'The part of the run after the grey area. Every result on this page is measured there.'],
      ['Frame', `One step of the time slider: the average over ${fmt(S.scn.frame_s * 1e3)} ms of simulated time.`],
      ['Green and red areas', 'Green is inside the target. Red is outside. A good run keeps its trace in the green after the grey area ends.'],
    ].map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('');
    const reference = lr.kind === 'oracle' ? 'the simulated optical optimum' : lr.kind === 'line' ? 'the assigned laser line' : "each ring’s reference operating point";
    const facts = [
      ['Experiment setup', experimentFile(S.scn.experiment_file)],
      ['Overrides applied', S.scn.overrides?.join(' · ') || 'None'],
      ['Bank', `${S.nR} rings · ${deviceLabel(S.scn.preset)} · design values, with no manufacturing variation`],
      ['Controller', sm.controller ? `${label(sm.controller)} (${sm.controller} in the code)` : label('Open loop')],
      ['Starting state', sm.start === 'warm' ? 'Settled at the operating point' : sm.start === 'cold' ? 'Heaters at minimum, lasers starting up' : sm.start],
      ['Recording', `${fmt(sm.duration_s * 1e3)} ms in ${S.nF} frames. Spectra and heat maps are saved at ${S.keys.length} of those frames.`],
      ['Scoring starts', fmt((sm.score_from_s || 0) * 1e3, 'ms')],
      ['Lock reference', `±${fmt(sm.lock_threshold_pm)} pm around ${reference}. Relock threshold ±${fmt(sm.lock_threshold_pm - sm.hysteresis_pm)} pm.`],
      ['Driven inputs', Object.values(ins).filter((signal) => signal.active).map((signal) => (SIG[signal.name] || [signal.name])[0]).join(', ') || 'None'],
    ];
    if (S.scn.initial) facts.push(['Heater codes at reset', S.scn.initial.heater_codes.join(', ')]);
    const update = S.scn.first_update;
    if (update) facts.push(['First controller update', `${fmt(update.t_s * 1e6, 'µs')} · commands ${update.command_codes.join(', ')} read back at ${fmt(update.read_at_s * 1e6, 'µs')}`]);
    const splitting = S.meta.rings.backscatter_splitting_ghz?.[ring];
    if (splitting != null) {
      const detail = splitting === 0 ? 'The run assumes one resonance. The preset has no splitting measurement for this device.'
        : 'The physical input sets the separation between the two resonances.';
      facts.push([`Ring ${ring} mode splitting`, `${fmt(splitting, 'GHz')}. ${detail}`]);
    }
    this.facts.innerHTML = facts.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('');
    this.root.querySelector('[data-role=source]').href = assetPath(S.meta, S.m.files.scenario);
    this.root.querySelector('[data-role=ring-heading]').textContent = `Ring ${ring} during the run`;
    const oma = S.meta.bus_oma_target_uw?.[ring];
    const ber = sm.ber_limit;
    const berDisplayFloor = ber > 0 ? ber / 1000 : 0;
    const ratio = Boolean(S.scn.rings.reloma_ratio);
    const scoredFrom = (sm.score_from_s || 0) * 1e3;
    const scoredFrames = S.tMs.map((t, f) => f).filter((f) => S.tMs[f] >= scoredFrom);
    const omaValues = colOf(S.scn.rings.oma_uw, ring);
    const omaLow = worst(scoredFrames.map((f) => omaValues[f]), Math.min);
    const ringPeak = perRing.max_abs_lock_error_pm?.[ring];
    const ringBer = perRing.ber_mean?.[ring];
    const verdict = (ok, good, bad) => (ok == null ? null : { kind: ok ? 'good' : 'bad', text: ok ? good : bad });
    // Plotly stretches an automatic axis to cover shapes, so each zoned plot gets a range from its data and limits.
    const fit = (values, limits) => {
      const all = [...values.filter(Number.isFinite), ...limits];
      const lo = Math.min(...all), hi = Math.max(...all), pad = 0.12 * (hi - lo || 1);
      return [lo - pad, hi + pad];
    };
    const lockRange = fit(colOf(S.err, ring), [-2 * S.thr, 2 * S.thr]);
    const omaRange = Number.isFinite(oma) ? fit(omaValues, [0, 1.5 * oma]) : null;
    const berValues = colOf(S.scn.rings.ber, ring).filter(Number.isFinite);
    const berTop = Math.min(1, 30 * Math.max(ber || 0, ...berValues));
    const berRange = berDisplayFloor > 0 ? [Math.log10(berDisplayFloor) - 0.3, Math.log10(berTop)] : null;
    const lockPanel = {
      title: 'Lock error (pm)', question: 'Did the controller hold the ring on target?',
      description: `Distance in wavelength from ${reference}. Zero is perfect. Positive values are toward longer wavelengths. The green band is the ±${fmt(S.thr)} pm lock band.`,
      verdict: verdict(Number.isFinite(ringPeak) ? ringPeak <= S.thr : null,
        `Stayed inside the band while scored (peak ${fmt(ringPeak)} pm).`, `Left the band while scored (peak ${fmt(ringPeak)} pm).`),
      traces: [{ name: `Ring ${ring}`, y: colOf(S.err, ring), color: cat(ring), unit: 'pm' }],
      range: lockRange,
      zones: [{ kind: 'good', y0: -S.thr, y1: S.thr }, { kind: 'bad', y0: S.thr, y1: lockRange[1] }, { kind: 'bad', y0: lockRange[0], y1: -S.thr }],
      hlines: [{ y: S.thr, limit: true, label: `+${fmt(S.thr)} pm limit` }, { y: -S.thr, limit: true, yanchor: 'top', label: `−${fmt(S.thr)} pm limit` }],
    };
    const output = [
      { title: 'Predicted bit error rate', question: 'Would the data still get through?',
        description: 'Lower is better. Each point is the mean predicted error probability in one frame.' + (berDisplayFloor > 0 ? ' Values below ' + berDisplayFloor.toExponential(0) + ' share the bottom of the plot. Hover for the recorded value.' : ''), log: berDisplayFloor > 0,
        verdict: ber > 0 ? verdict(Number.isFinite(ringBer) ? ringBer <= ber : null,
          `Scored mean ${ringBer?.toExponential(1)} is at or below the ${ber.toExponential(0)} limit.`, `Scored mean ${ringBer?.toExponential(1)} is above the ${ber.toExponential(0)} limit.`) : null,
        field: 'ber', unit: '', ...(berRange ? { range: berRange } : {}),
        zones: ber > 0 ? [{ kind: 'good', y0: berDisplayFloor / 2, y1: ber }, { kind: 'bad', y0: ber, y1: berTop }] : [],
        hlines: ber > 0 ? [{ y: ber, limit: true, label: `BER limit ${ber.toExponential(0)}` }] : [] },
      { title: 'Bus output OMA (µW)', question: 'Is there enough optical signal?', description: Number.isFinite(oma)
          ? `Higher means more separation between a one and a zero. For a steady signal, this receiver needs about ${fmt(oma)} µW at the bus to meet the BER limit. The trace averages each frame.`
          : 'Higher means more separation between a one and a zero. Check predicted BER to judge the link.',
        verdict: Number.isFinite(oma) ? verdict(omaLow == null ? null : omaLow >= oma,
          `Stayed above the floor while scored (lowest ${fmt(omaLow)} µW).`, `Dropped below the floor while scored (lowest ${fmt(omaLow)} µW).`) : null,
        field: 'oma_uw', unit: 'µW', ...(omaRange ? { range: omaRange } : {}),
        zones: Number.isFinite(oma) ? [{ kind: 'good', y0: oma, y1: omaRange[1] }, { kind: 'bad', y0: omaRange[0], y1: oma }] : [],
        hlines: Number.isFinite(oma) ? [{ y: oma, limit: true, label: `Floor ≈ ${fmt(oma)} µW` }] : [] },
      { title: 'Relative optical modulation' + (ratio ? ' (fraction)' : ' (dB)'), question: 'How much contrast does the ring itself give?',
        description: ratio ? 'Higher means more ring contrast. At zero the optical one and zero coincide. There is no fixed limit here. Good: it stays at the dashed line, its value when scoring starts.'
          : 'Higher means more ring contrast. There is no fixed limit here. Good: it stays at the dashed line, its value when scoring starts.',
        field: ratio ? 'reloma_ratio' : 'reloma_db', unit: ratio ? '' : 'dB',
        steady: true, hlines: ratio ? [{ y: 0, label: '0: no contrast' }] : [] },
    ].map(({field, unit, ...panel}) => {
      const values = colOf(S.scn.rings[field], ring);
      const trace = {name: 'Ring ' + ring, y: values, unit, color: cat(ring)};
      if (panel.log) {
        trace.y = values.map(value => value == null ? null : Math.max(berDisplayFloor, value));
        trace.hoverValues = values;
      }
      // With no fixed limit, the value when scoring starts is the reference for the rest of the run.
      const start = panel.steady ? values[scoredFrames[0]] : null;
      if (Number.isFinite(start)) panel.hlines = [...panel.hlines, { y: start, label: `Value when scoring starts: ${fmt(start)}${unit ? ' ' + unit : ''}` }];
      return {...panel, traces: [trace]};
    });
    this.response.render(S, [lockPanel, ...output], { ring });
    this.renderPlot();
    this.renderTiming();
    this.renderEvents();
    this.renderSignals();
  }

  renderPlot() {
    const S = this.S;
    const ins = this.ins;
    const nF = S.nF;
    const panels = [];
    const ag = ins['thermal.aggressor_w'];
    if (ag) {
      const v = series(ag, nF);
      const d = S.meta.geometry.distances.ring_to_site_um;
      panels.push({ title: 'nearby heater (W)', question: "When does a nearby heat source disturb the rings?", description: "Each trace is power dissipated in a separate heater near ring 0. A rise injects heat nearby; the ring temperature responds later through the thermal paths.", traces: ag.columns.map((c, j) => ({ y: v.map((row) => row[j]), name: `${c === 'aggressor' ? 'aggressor site' : 'stress site'} (${fmtNum(Math.min(...d[c]))} µm from R${d[c].indexOf(Math.min(...d[c]))})`, unit: 'W', color: cat(j === 0 ? 7 : 4), legend: true })) });
    }
    const tb = ins['thermal.t_base_k'];
    const xr = ins['thermal.xpu_rise_k'];
    const tbase = tb ? series(tb, nF).map((row) => row[0] - K0) : S.scn.drives.t_base_k.map((v) => v - K0);
    const tr = [{ y: tbase, name: 'die base temperature', unit: '°C', color: token('--series-2'), legend: true }];
    if (xr && xr.active) tr.push({ y: series(xr, nF).map((row) => row[0]), name: 'processor heat rise (K)', unit: 'K', color: cat(3), legend: true });
    panels.push({ title: 'base (°C)', question: "Does the thermal background change?", description: "The base trace sets the thermal background. If shown, processor heat is an additional temperature rise in K, not an absolute temperature.", traces: tr });
    const L = S.meta.n_lines;
    if (S.dev) {
      let pmax = 0;
      for (const row of S.dev.laser.p_chip_mw) for (const v of row) if (v > pmax) pmax = v;
      panels.push({ title: 'laser into chip (mW)', question: "Does the amount of incoming light change?", description: "One trace per laser line, after chip coupling and before the rings. Power changes affect both the monitor reading and optical self-heating; cold starts also show the turn-on ramp.", range: [0, pmax * 1.15], traces: Array.from({ length: L }, (_, l) => ({ y: colOf(S.dev.laser.p_chip_mw, l), name: `L${l}`, group: `L${l}`, unit: 'mW', color: cat(l), legend: true, width: 1.2 })) });
      panels.push({ title: 'laser f − grid (MHz)', question: "Does the laser frequency move?", description: "Each line’s offset from its nominal grid frequency. Zero means no frequency shift: a power change can still move the ring resonance through heating.", traces: Array.from({ length: L }, (_, l) => ({ y: colOf(S.dev.laser.f_dev_mhz, l), name: `L${l}`, group: `L${l}`, unit: 'MHz', color: cat(l), legend: false, width: 1.2 })) });
    }
    const de = ins['data.driver_enable'];
    const od = ins['data.ones_density'];
    const dt = [];
    if (de) dt.push({ y: series(de, nF).map((row) => row.reduce((a, b) => a + (b >= 0.5 ? 1 : 0), 0)), name: 'rings sending data', unit: 'rings', shape: 'hv', color: cat(2), legend: true, fmt: '.0f' });
    panels.push({ title: 'traffic (rings on)', question: "How many rings are sending data?", description: "The count of enabled data drivers. A step changes which rings carry traffic and dissipate driver heat.", traces: dt, range: [-0.5, S.nR + 0.5] });
    if (od) panels.push({ title: 'ones density', question: "Does the balance of zeros and ones change?", description: "One trace per ring shows its fraction of ones; 0.5 means equal proportions of zeros and ones. The selected ring is thicker; identical inputs overlap.", traces: Array.from({ length: S.nR }, (_, r) => ({ y: series(od, nF).map((row) => row[r]), name: `R${r} ones density`, color: cat(r), group: `R${r}`, width: r === this.ring ? 2.6 : 1.1, legend: true, fmt: '.3f' })), range: [-0.05, 1.05] });
    const faults = Object.values(ins).filter((s) => s.name.startsWith('fault.'));
    panels.push({ title: 'faults (rings)', question: "When are faults applied, and how widespread are they?", description: "One trace per fault type counts the affected rings. Zero means that fault is absent; the height is a ring count, not fault severity.", range: [-0.5, S.nR + 0.5], traces: faults.map((s, i) => ({ y: series(s, nF).map((row) => row.reduce((a, b) => a + (b !== 0 ? 1 : 0), 0)), name: (SIG[s.name] || [s.name])[0].replace('Fault: ', 'fault: '), shape: 'hv', fmt: '.0f', color: cat(i + 3), legend: true, width: 1.2 })) });
    const bv = ins['tx.bias_v'];
    if (bv) {
      const off = ins['tx.bias_offset_v'];
      const ov = off ? series(off, nF) : null;
      panels.push({ title: 'bias set point (V)', question: "Does the requested junction bias change?", description: "Each ring’s requested junction bias plus its scenario offset. Colors identify rings; the selected ring is thicker. This sets the data operating point, separately from heater power and individual bit voltage levels.", traces: Array.from({ length: S.nR }, (_, r) => ({ y: series(bv, nF).map((row, f) => row[r] + (ov ? ov[f][r] : 0)), name: `R${r} bias set point + offset`, group: `R${r}`, unit: 'V', color: cat(r), width: r === this.ring ? 2.6 : 1.1, legend: true, fmt: '.4f' })) });
    }
    // In the overview, an input that never changes is listed in one line instead of drawn as a flat plot.
    const steady = [];
    const flat = (tr) => {
      const y = tr.y.filter(Number.isFinite);
      return !y.length || Math.max(...y) - Math.min(...y) <= 1e-4 * Math.max(1e-6, Math.abs(y[0]));
    };
    const changing = panels.filter((p) => {
      if (!p.traces.every(flat)) return true;
      const [, name, unit] = p.title.match(/^(.*?)(?: \((.*)\))?$/);
      const levels = [...new Set(p.traces.map((tr) => tr.y.find(Number.isFinite)).filter((v) => v != null).map((v) => String(+v.toPrecision(4))))];
      if (levels.length) steady.push(`${name} ${levels.length === 1 ? levels[0] : levels.join(' / ')}${unit && !unit.includes('ring') ? ' ' + unit : ''}`);
      return false;
    });
    const signal = ins[this.inputChoice.value];
    const stat = this.inputStat.value;
    const hasRange = Boolean(signal?.min && signal?.max);
    this.root.querySelector('[data-role=input-stat-label]').hidden = !hasRange;
    if (signal) {
      const rows = hasRange ? signal[stat] : series(signal, nF);
      const targets = signal.columns || rows[0].map((_, i) =>
        signal.level === 'ring' ? 'Ring ' + i : signal.level === 'line' ? 'Laser line ' + i : 'Whole bank');
      const [title, description] = SIG[signal.name] || [signal.name, ''];
      panels.splice(0, panels.length, { title, description, traces: targets.map((name, i) => ({
        name, y: colOf(rows, i), unit: signal.unit, color: cat(i), legend: targets.length > 1,
      })) });
    }
    const overview = !signal;
    const shown = overview ? changing : panels;
    const note = this.root.querySelector('[data-role=steady]');
    note.hidden = !overview || !steady.length;
    note.textContent = (shown.length ? 'Held steady, so not plotted: ' : 'Nothing is changed during this run. Every input holds steady: ') + steady.join(' · ') + '.';
    this.stack.wrap.hidden = !shown.length;
    this.zoomNote.textContent = '';
    if (!shown.length) return;
    panels.splice(0, panels.length, ...shown);
    this.stack.render(S, panels, { legend: true, ring: null });
    this.baseShapes = this.stack.layout.shapes.map((x) => ({ ...x }));
    this.panelsN = panels.length;
    if (!this.zoomBound) {
      this.zoomBound = true;
      this.stack.gd.on('plotly_relayout', (ev) => this.onZoom(ev));
    }
    this.zoomNote.textContent = '';
  }

  // controller steps as thin lines when the time window is below 1.5 ms
  onZoom(ev) {
    const S = this.S;
    const t = S.meta.devices.timing;
    if (!t || this.inZoom) return;
    const fl = this.stack.gd._fullLayout;
    if (!fl || !fl.xaxis) return;
    const [a, b] = fl.xaxis.range;
    const per = t.controller_period_ticks * t.dt_s * 1e3;
    const ph = t.controller_phase_ticks * t.dt_s * 1e3;
    const shapes = this.baseShapes.map((x) => ({ ...x }));
    if (b - a < 1.5) {
      for (let k = Math.ceil((a - ph) / per); ph + k * per <= b; k++) {
        const x = ph + k * per;
        this.stack.domains.forEach(([y0, y1]) => shapes.push({ type: 'line', xref: 'x', x0: x, x1: x, yref: 'paper', y0, y1, line: { width: 0.6, color: token('--axis') }, layer: 'below' }));
      }
      this.zoomNote.textContent = `Thin lines: controller steps, every ${fmtNum(per * 1e3)} µs (${Math.round((b - a) / per)} in this window).`;
    } else {
      this.zoomNote.textContent = ev && ev['xaxis.autorange'] ? '' : `Window ${fmtNum(b - a)} ms: zoom below 1.5 ms to see the controller steps.`;
    }
    this.inZoom = true;
    relayoutPlot(this.stack.gd, { shapes }).finally(() => { this.inZoom = false; });
  }

  renderTiming() {
    const S = this.S;
    const t = S.meta.devices.timing;
    if (!t) { this.timing.innerHTML = '<p class="sub">meta.json has no timing (regenerate the data).</p>'; return; }
    const us = t.dt_s * 1e6;
    const P = t.controller_period_ticks;
    const span = 3 * P;
    const W = 640;
    const H = 178;
    const x0 = 132;
    const X = (k) => x0 + ((W - x0 - 12) * k) / span;
    const rows = ['ADC integrates', 'ADC code ready', 'Controller step', 'Heater DAC output'];
    const y = (i) => 26 + i * 34;
    const ink = token('--text-primary');
    const ink2 = token('--text-secondary');
    const grid = token('--grid');
    const c1 = token('--series-1');
    const c2 = token('--series-2');
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Timing of three controller steps">`;
    for (let k = 0; k <= span; k += 2) svg += `<line x1="${X(k)}" x2="${X(k)}" y1="12" y2="${H - 22}" stroke="${grid}" stroke-width="1"/>`;
    for (let k = 0; k <= span; k += 10) svg += `<text x="${X(k)}" y="${H - 6}" font-size="11" fill="${ink2}" text-anchor="middle">${k * us} µs</text>`;
    rows.forEach((r, i) => { svg += `<text x="4" y="${y(i) + 4}" font-size="12" fill="${ink}">${r}</text>`; });
    const ph = t.adc_phase_ticks[0] || 0;
    for (let s = ph; s <= span; s += t.adc_period_ticks) {
      if (s - t.adc_window_ticks >= 0) svg += `<rect x="${X(s - t.adc_window_ticks)}" y="${y(0) - 7}" width="${X(s) - X(s - t.adc_window_ticks)}" height="14" rx="2" fill="${c1}" opacity="0.55"/>`;
      const ready = s + t.adc_latency_ticks;
      if (ready <= span && s > 0) svg += `<circle cx="${X(ready)}" cy="${y(1)}" r="4" fill="${c1}"/>`;
    }
    for (let k = t.controller_phase_ticks; k <= span; k += P) {
      svg += `<path d="M${X(k)},${y(2) - 9} L${X(k)},${y(2) + 9}" stroke="${ink}" stroke-width="2.5"/>`;
      const d = k + (t.controller_latency_ticks || 0) + t.dac_latency_ticks;
      if (d <= span) svg += `<path d="M${X(d)},${y(3) - 8} l5,8 l-5,8 l-5,-8 z" fill="${c2}"/>`;
    }
    svg += '</svg>';
    this.timing.innerHTML = svg;
    const per = (n) => `${n * us} µs`;
    this.timingNote.textContent = `Ticks of ${us} µs. The ADC integrates the PD current for ${per(t.adc_window_ticks)} (bars), one sample every ${per(t.adc_period_ticks)}; each code is ready ${per(t.adc_latency_ticks)} after its sample (dots). ` +
      `The controller steps every ${per(P)} (${(P / t.adc_period_ticks).toFixed(1)} ADC samples per step) with ${per(t.controller_latency_ticks || 0)} latency; the heater DAC output changes ${per(t.dac_latency_ticks)} after the step (diamonds). All 8 rings sample at the same times.`;
  }

  renderEvents() {
    const S = this.S;
    const evs = [...S.scn.events];
    let h = '<thead><tr><th scope="col">Time (ms)</th><th scope="col">Event</th></tr></thead><tbody>';
    for (const e of evs) {
      const t = e.t_s * 1e3;
      h += `<tr><td><button class="event-time" type="button" data-t="${t}" aria-label="Replay ${esc(e.label)} at ${t.toFixed(3)} milliseconds">${t.toFixed(3)}</button></td><td>${esc(e.label)}${e.value != null ? ` (${fmtNum(e.value)} ${esc(e.unit || '')})` : ''}</td></tr>`;
    }
    this.events.innerHTML = `${h}</tbody>`;
  }

  renderSignals() {
    const sigs = this.S.scn.inputs ? this.S.scn.inputs.signals : [];
    let h = '<thead><tr><th scope="col">Input</th><th scope="col">What it is</th><th scope="col">Applies</th><th scope="col">In this run</th><th scope="col">Value</th></tr></thead><tbody>';
    for (const s of sigs.filter(s => this.allSignals.checked || s.active)) {
      const [name, what] = SIG[s.name] || [s.name, ''];
      const varies = !s.constant;
      h += `<tr title="${esc(s.name)}: ${esc(s.doc)}"><th scope="row">${esc(name)}</th><td>${esc(what)}</td><td>${esc(LEVEL[s.level] || s.level)}</td>` +
        `<td>${s.active ? (varies ? '<b>driven, changes</b>' : '<b>driven, constant</b>') : 'not driven'}</td><td>${esc(valueText(s))}</td></tr>`;
    }
    if (!sigs.some(s => s.active) && !this.allSignals.checked) h += '<tr><td colspan="5">All inputs hold steady.</td></tr>';
    this.signals.innerHTML = `${h}</tbody>`;
  }

  setFrame(frame) {
    this.frame = frame;
    const { scn, err, tMs } = this.S;
    const ring = this.ring;
    const temperature = scn.rings.t_ring_k[frame][ring];
    const error = err[frame][ring];
    const time = tMs[frame];
    this.root.querySelector('[data-role=live-inputs]').textContent = scn.inputs.signals.filter(s => s.active).map(s => {
      const values = s.constant || s.mean[frame];
      const target = s.level === 'ring' ? ring : s.level === 'line' ? this.S.meta.lasers.ring_to_line[ring] : 0;
      const signalName = SIG[s.name]?.[0] || s.name;
      if (s.columns) return signalName + ' · ' + s.columns.map((name, i) => name + ' ' + fmt(values[i], s.unit)).join(', ');
      return signalName + ' ' + fmt(values[target] ?? values[0], s.unit);
    }).join(' · ') || 'All inputs hold steady';
    this.root.querySelector('[data-role=sampled-monitor]').textContent = fmt(scn.rings.monitor_code?.[frame]?.[ring], 'codes', 0);
    this.root.querySelector('[data-role=applied-heater]').textContent = fmt(scn.rings.heater_code?.[frame]?.[ring], 'codes', 0);
    this.root.querySelector('[data-role=frame-note]').textContent =
      `Frame averages ending at ${fmt(time, 'ms', 3)} · ${time < (scn.summary.score_from_s || 0) * 1e3 ? 'before scoring' : 'scoring active at frame end'}`;
    this.root.querySelector('[data-role=temperature]').textContent = fmt(temperature == null ? null : temperature - K0, '°C', 2);
    this.root.querySelector('[data-role=heater]').textContent = fmt(scn.rings.p_heater_mw[frame][ring], 'mW', 3);
    this.root.querySelector('[data-role=error]').textContent = error == null ? '–' : `${sgn(error)} pm`;
    this.stack.setTime(time);
    this.response.setTime(time);
  }
}
