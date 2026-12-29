import { add, button, details, facts, readings, reveal, select } from './saved-values.js';
import { label, number, experimentTitle, experimentPurpose, deviceLabel } from './run-labels.js';
import { chart } from './saved-chart.js';

const isSurvey = (d) => ['quasi_static', 'locked_steady_state'].includes(d.kind);
const parts = [
  ['ring', 'Ring', /^(t_ring_k|lam_res_m|detuning|reloma|oracle_reloma|p_abs_w|er_db|il_db|order|line_on)/],
  ['heater', 'Heater', /^(heater_code|p_heater_w|t_heater_k)/],
  ['pd', 'Photodiode and ADC', /^(monitor_code|i_monitor_a|t_pd_k|p_drop_w)/],
  ['laser', 'Laser and bus', /^(declared_line|line_on|p_in_w|oma_w)/],
  ['ctrl', 'Controller', /^(controller\/|monitor_code|heater_code)/],
  ['data', 'Data path', /^(ber@|bias_v|reloma|oma_w|er_db|il_db)/],
];
function headline(r, d) {
  const badges = add(r, 'dl', null, 'run-outcome');
  const pairs = [
    ['Bank locks at the end', d.assigned[d.world] == null ? null : d.assigned[d.world] + '/' + d.rings],
    ['Mean optical contrast', d.scores.mean_reloma],
    ['Mean predicted BER', d.scores.ber_mean],
  ];
  for (const [name, value] of pairs) {
    const item = add(badges, 'div');
    add(item, 'dt', name);
    add(item, 'dd', number(value));
  }
}
function program(r, p, a) {
  const d = p.data;
  add(r, 'h3', 'What was programmed');
  if (p.events.length) {
    const events = add(r, 'div', null, 'saved-controls');
    for (const e of p.events) button(events, number(e.t_s * 1000) + ' ms · ' + e.label, () => a.seek(e.t_s));
  } else {
    add(r, 'p', d.scenario ? label(d.scenario) : 'No disturbance timeline was saved.');
    if (!d.program && d.scenario)
      add(r, 'small', 'Exact event times could not be verified from this recording.');
  }
  reveal(r, 'Scenario settings', d.setup);
  if (d.program?.windows.length)
    reveal(
      r,
      'Programmed waveforms',
      Object.fromEntries(
        d.program.windows.map((w, i) => [
          i + 1 + ' · ' + label(w.signal),
          {
            Target: w.site || (w.elements?.length ? w.elements : w.level),
            Waveform: label(w.kind),
            'Start (s)': w.start,
            'End (s)': w.end,
            Amplitude: w.amplitude,
            Unit: w.unit,
            ...(w.period && { 'Period (s)': w.period }),
          },
        ]),
      ),
    );
  reveal(r, 'Heating targets', d.program?.targets);
  reveal(r, 'Heater calibration', d.calibration);
  reveal(r, 'Settings changed from the experiment file', d.overrides);
  reveal(r, 'Device alternatives', d.alternatives);
}
function criteria(r, d) {
  if (!d.summary?.criteria?.length) return;
  const checks = details(
    r,
    d.passed === true
      ? 'Experiment checks passed'
      : d.passed === false
        ? 'Experiment checks failed'
        : 'Experiment checks',
  );
  for (const c of d.summary.criteria) {
    const entry = c.per_case?.[d.case],
      pass = entry ? entry.pass : c.pass;
    const row = details(
      checks,
      (pass === true ? 'Passed' : pass === false ? 'Failed' : 'Unscored') +
        ' · ' +
        label(c.metric || c.id) +
        ' ' +
        (c.op || '') +
        ' ' +
        number(c.value),
    );
    facts(row, {
      Scope: entry ? 'Selected case' : 'Whole experiment',
      ...(entry && { Values: entry.values }),
      Rule: c.reduce,
      Source: c.source,
    });
  }
}
function setup(r, p, a) {
  const d = p.data;
  facts(r, {
    'Starting condition': d.start ? label(d.start) : null,
    Device: deviceLabel(d.device),
    'Banks simulated': d.batch,
    'Rings per bank': d.rings || null,
    Controller: d.controller ? label(d.controller) : null,
  });
  if (d.batch > 1 && d.assigned.length) {
    const banks = details(r, 'Final locks by bank');
    for (const [w, n] of d.assigned.entries())
      button(banks, 'Bank ' + w + ' · ' + (n == null ? 'Not scored' : n + '/' + d.rings + ' locked'), () =>
        a.choose(p, { world: w }),
      );
  }
  reveal(r, 'Device variation and seeds', { ...d.population, ...(d.seeds && { Seeds: d.seeds }) });
  reveal(r, 'Device values in this bank', d.worldInputs);
  reveal(r, 'Settings for this group of banks', d.caseInfo);
  reveal(r, 'Controller settings', { ...d.controls, 'Starting heater code for this ring': d.initialCode });
}
function source(r, d) {
  reveal(r, 'Recording details', {
    'Run folder': d.id,
    'Model revision': d.revision,
    'Recorded signals': d.channels,
  });
  reveal(r, 'Warnings saved with this case', d.caseNotes);
}
function survey(r, p, a) {
  const d = p.data,
    g = d.grid;
  add(r, 'p', 'This run checks steady operating points across temperature and bias.');
  if (!g) {
    add(r, 'p', 'The saved scores are available under Statistics.');
    return;
  }
  const controls = add(r, 'div', null, 'saved-controls');
  for (const [key, name, arr, idx] of [
    ['ambient', 'Temperature (°C)', g.ambient, g.a],
    ['bias', 'Junction bias (V)', g.bias, g.b],
  ])
    select(
      controls,
      name,
      arr.map((v, i) => [i, number(v)]),
      idx,
      (v) => a.choose(p, { [key]: v }),
    );
  facts(r, readings(g.readings, d.dt));
  reveal(r, 'Whole bank at this point', readings(g.bank, d.dt));
}
function keep(obj, predicate) {
  return Object.fromEntries(Object.entries(obj || {}).filter(([k]) => predicate(k)));
}
export function renderSection(r, p, view, a) {
  const d = p.data,
    ch = d.channels;
  add(r, 'h1', experimentTitle(d.name, d.id));
  if (experimentPurpose(d.name)) add(r, 'p', experimentPurpose(d.name));
  add(
    r,
    'p',
    [
      label(d.kind),
      d.controller ? label(d.controller) : null,
      d.case && d.case !== 'main' ? 'Group: ' + label(d.case) : null,
      'Bank ' + d.world,
      d.rings ? 'Ring ' + d.ring : null,
    ]
      .filter(Boolean)
      .join(' · '),
    'sub',
  );
  if (p.secondary) a.secondaryControls(r, p);
  for (const w of d.warnings) add(r, 'p', w, 'status');
  if (view === 'scenario') {
    if (isSurvey(d)) {
      survey(r, p, a);
      criteria(r, d);
      source(r, d);
      return;
    }
    headline(r, d);
    setup(r, p, a);
    program(r, p, a);
    if (ch.length) chart(r, p, ch, 'reloma', a);
    else add(r, 'p', 'This run saved scores without a time trace.');
    criteria(r, d);
    source(r, d);
  } else if (view === 'parts') {
    if (isSurvey(d)) return survey(r, p, a);
    const choices = parts.filter(([, , match]) => ch.some((k) => match.test(k)));
    if (!choices.length) {
      add(r, 'p', 'No component trace was recorded.');
      return;
    }
    let part = choices.find(([id]) => id === a.part()) || choices[0];
    const controls = add(r, 'div', null, 'segs');
    for (const [id, name] of choices) {
      const b = button(controls, name, () => a.setPart(id));
      b.setAttribute('aria-pressed', String(part[0] === id));
    }
    const signals = ch.filter((k) => part[2].test(k));
    chart(
      r,
      p,
      signals,
      {
        ring: 'reloma',
        heater: 'heater_code',
        pd: 'monitor_code',
        ctrl: 'monitor_code',
        data: 'ber',
        laser: 'p_in_w',
      }[part[0]],
      a,
    );
  } else if (view === 'metrics') {
    if (!isSurvey(d)) {
      headline(r, d);
      const ber = keep(d.scores, (k) => /ber|bits|expected_errors|integrated_errors/.test(k));
      add(r, 'h3', 'Bit errors for this ring');
      facts(r, ber);
      if (d.scores.ber_windows === 0)
        add(r, 'p', 'No complete BER window was recorded. The mean covers the scored interval.');
      if (d.scoreFrom != null && d.duration != null)
        add(
          r,
          'p',
          'Scored from ' + number(d.scoreFrom * 1000) + ' to ' + number(d.duration * 1000) + ' ms.',
        );
      reveal(
        r,
        'Lock and recovery scores',
        keep(d.scores, (k) => /lock|excursion|wrong_line|error_pm/.test(k)),
      );
      reveal(r, 'How lock was scored', d.lock);
      const traces = ch.filter((k) => /^(ber@|reloma@|detuning_m@|line_on@)/.test(k));
      if (traces.length) chart(r, p, traces, 'ber', a);
    }
    criteria(r, d);
    if (isSurvey(d)) facts(r, d.scores);
  } else if (view === 'stats') {
    add(r, 'h2', isSurvey(d) ? 'Scores for this case' : 'Scores for the selected ring and bank');
    const search = add(r, 'input');
    search.type = 'search';
    search.placeholder = 'Find a score';
    search.setAttribute('aria-label', 'Find a score');
    const rows = add(r, 'div');
    const fill = () => {
      rows.replaceChildren();
      facts(
        rows,
        keep(d.scores, (k) => (label(k) + ' ' + k).toLowerCase().includes(search.value.toLowerCase())),
      );
    };
    fill();
    search.oninput = fill;
    reveal(r, 'Final readings for this ring', readings(d.final, d.dt));
    const lines = {};
    for (const [key, arr] of Object.entries(d.lines))
      arr.forEach((v, i) => {
        (lines['Laser line ' + i] ||= {})[key] = v;
      });
    reveal(
      r,
      'Final readings by wavelength',
      Object.fromEntries(Object.entries(lines).map(([k, x]) => [k, readings(x, d.dt)])),
    );
    reveal(r, 'Final temperatures by observer (K)', d.temperatures);
    reveal(r, 'Run diagnostics', d.diagnostics);
    reveal(r, 'Whole experiment summary', d.summary);
    source(r, d);
  } else if (view === 'limits') {
    add(r, 'h2', 'Did the heater reach its limits?');
    const rail = keep(d.scores, (k) => /rail|satur|supply|headroom|slew|no_code|code_range/.test(k));
    if (Object.keys(rail).length) facts(r, rail);
    else add(r, 'p', 'No limit scores were recorded.');
    reveal(r, 'Limits in the saved device settings', d.hardware);
    reveal(r, 'Settings changed from the experiment file', d.overrides);
    const codes = ch.filter((k) => k.startsWith('heater_code@'));
    if (codes.length) chart(r, p, codes, 'heater_code', a);
  } else if (view === 'die' || view === 'xtalk') {
    if (isSurvey(d)) return survey(r, p, a);
    const thermal = ch.filter((k) => /^(t_ring_k|t_heater_k|t_pd_k|t_base_k|detuning_m|p_heater_w)@/.test(k));
    const keys = view === 'die' ? ch : thermal;
    add(r, 'h2', view === 'die' ? 'What is happening across the bank?' : 'How do neighboring rings respond?');
    if (view === 'xtalk')
      add(
        r,
        'p',
        'These traces show the combined response. This run did not save a separate contribution from each heat source.',
      );
    chart(r, p, keys, 't_ring_k', a, { bank: true, scene: view === 'die' });
  }
}
