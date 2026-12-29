import { deviceLabel } from "./run-labels.js";
import { assetPath } from './data.js';
import { label, number } from './run-labels.js';

function element(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function table(parent, headings, rows) {
  const wrap = element(parent, 'div', '');
  wrap.className = 'tablewrap';
  const table = element(wrap, 'table', '');
  table.className = 'summary plain';
  const head = table.createTHead().insertRow();
  for (const heading of headings) element(head, 'th', heading);
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      // A cell is plain text, or {text, cls} when it carries a pass/fail chip.
      const cell = element(tr, 'td', value?.text ?? value);
      if (value?.cls) cell.innerHTML = `<span class="chip ${value.cls}">${cell.textContent}</span>`;
    }
  }
}

export function renderExperimentResults(S) {
  const scn = S.scn;
  const population = scn.population;
  const banks = document.getElementById('bank-results');
  const rules = document.getElementById('score-rules');
  const mode = document.querySelector('[data-role="experiment-mode"]');
  mode.hidden = rules.hidden = !population;
  banks.hidden = !population?.sampled_banks;
  if (!population) return;
  const bankBody = banks.querySelector('div'), scoreBody = rules.querySelector('div');
  bankBody.replaceChildren();
  scoreBody.replaceChildren();
  const count = population.sampled_banks;
  mode.textContent = count
    ? `This experiment was run on ${count} sampled banks, each with randomly drawn manufacturing differences. The plots and the time slider replay one more bank built to the design values (the nominal bank); the pass/fail targets judge the ${count} sampled banks, so the two can disagree. Sampled banks keep their scores but not their traces, so they cannot be replayed here.`
    : `One bank was simulated: a ${deviceLabel(scn.preset)} built to its design values.`;
  if (count) {
    const fabrication = scn.sampling.fabrication === 'sample' ? 'drawn for each bank' : 'held fixed';
    const uncertainty = scn.sampling.uncertainty === 'sample' ? 'drawn for each bank' : 'set to the preset values';
    element(bankBody, 'p', `Fabrication differences were ${fabrication}. Uncertain model parameters were ${uncertainty}. The nominal bank is scored separately.`);
    element(bankBody, 'p', `${population.all_rings_locked} of ${count} sampled banks finished with every ring locked to its assigned line.`);
    const distribution = Object.entries(population.quantiles);
    const outcome = element(bankBody, 'details', '');
    element(outcome, 'summary', 'Scores across sampled banks');
    table(outcome, ['Score', 'Lowest', 'Median', 'Highest', 'Banks with a value'], distribution.map(([key, q]) =>
      [label(key), number(q.min), number(q.p50), number(q.max), q.n_finite + ' / ' + count]));
    const draws = element(bankBody, 'details', '');
    element(draws, 'summary', 'Inputs that differed between sampled banks');
    if (!population.varied.length) element(draws, 'p', 'No difference was observed across these draws.');
    else table(draws, ['Input', 'Observed values'], population.varied.map(p => [label(p.name),
      p.choices ? p.choices.join(', ') : number(p.minimum) + ' to ' + number(p.maximum) + (p.unit ? ' ' + p.unit : '')]));
  }
  const ms = x => number(1000 * x) + ' ms';
  element(scoreBody, 'p', `Scoring runs from ${ms(scn.summary.score_from_s || 0)} to ${ms(scn.summary.duration_s)}. ${count ? 'The targets below judge the sampled banks, not the bank in the plots.' : 'The targets below judge the bank in the plots.'}`);
  if (!scn.criteria.length) element(scoreBody, 'p', 'This experiment set no targets of its own. The verdict at the top uses the standard checks: every ring locked at the end, no ring on a wrong laser line, lock error inside the band, and bit error rate at or below the limit. To set targets, add an acceptance section to the experiment’s YAML file.');
  else table(scoreBody, ['What was judged', 'Rings', 'Target', 'Measured (worst)', 'Result', 'Where the target comes from'], scn.criteria.map(c => [
    label(c.metric), (c.rings ? c.rings.join(', ') : 'All') + ' · ' + label(c.reduce),
    ({band: 'Between', band_either_sign: 'Either sign, between', '<=': 'At most', '<': 'Below',
      '>=': 'At least', '>': 'Above', '==': 'Exactly', '!=': 'Any value except'}[c.op] || c.op)
      + ' ' + [].concat(c.value).map(number).join(' and '), [].concat(c.worst).map(number).join(' to '),
    { text: c.pass ? 'Pass' : 'Fail', cls: c.pass ? 'good' : 'bad' }, c.source || 'Experiment definition']));
  const files = element(scoreBody, 'details', '');
  element(files, 'summary', 'Recording and source data');
  element(files, 'p', `Simulator code version ${S.meta.git_commit?.slice(0, 8) || 'unknown'}${S.meta.tracked_files_modified ? ' with local edits' : ''} · experiment file format ${S.meta.setup_version} · recording file format ${S.meta.export_version}`);
  const links = element(files, 'ul', '');
  for (const [title, file] of Object.entries({'Bank inputs and provenance': 'manifest.json', 'All per-ring scores': 'metrics.json',
      'Geometry and hardware': 'meta.json', 'Ring traces and scenario': S.m.files.scenario, 'Optical spectra': S.m.files.spectra,
      'Temperature maps': S.m.files.thermal, 'Component traces and crosstalk': S.m.files.devices, 'Statistics': S.m.files.stats})) {
    const link = element(element(links, 'li', ''), 'a', title);
    link.href = assetPath(S.meta, file);
    link.target = '_blank';
    link.rel = 'noopener';
  }
}
