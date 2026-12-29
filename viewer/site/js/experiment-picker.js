import { label, experimentTitle, experimentPurpose } from './run-labels.js';

export async function runData(path, query) {
  const res = await fetch(path + (query ? '?' + new URLSearchParams(query) : ''), { cache: 'no-store' });
  if (!res.headers.get('content-type')?.includes('application/json'))
    throw Error('Start the local viewer with npm --prefix webviz run dev to open saved experiments.');
  const data = await res.json();
  if (!res.ok) throw Error(data.error || 'Could not read this run.');
  return data;
}

export function installExperimentPicker() {
  const $ = (id) => document.getElementById(id);
  const select = $('scenario'),
    dialog = $('run-finder');
  const params = () => new URLSearchParams(location.hash.slice(1));
  const current = params().get('run');
  let rows = [],
    loading = true,
    failure = '',
    compare = null,
    request = 0;
  const choice = (id, view) => {
    const q = new URLSearchParams({ v: view || params().get('v') || 'scenario' });
    if (id.startsWith('run:')) q.set('run', id.slice(4));
    else q.set('s', id);
    location.hash = q.toString();
  };
  // Each data source owns its in-flight requests and the playback clock for its lifetime.
  window.addEventListener('hashchange', (e) => {
    if (params().get('run') !== current) {
      e.stopImmediatePropagation();
      location.reload();
    }
  });
  select.addEventListener('change', (e) => {
    if (current || select.value.startsWith('run:')) {
      e.stopImmediatePropagation();
      choice(select.value);
    }
  });
  const name = (r) => experimentTitle(r.name || r.id, r.id);
  const who = (r) => r.controllers.map(label).join(', ') || label(r.kind);
  const when = (r) => r.date ? new Date(r.date).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : '';
  // A run that set its own targets reports pass or fail. Any other run is marked by whether every ring ended locked.
  const verdict = (r) => {
    if (r.passed === true) return ['good', 'Passed its targets'];
    if (r.passed === false) return ['bad', 'Missed its targets'];
    if (r.status === 'failed') return ['bad', 'Run did not finish'];
    const [, got, of, what] = /^(\d+)\/(\d+) (.*)$/.exec(r.outcome || '') || [];
    if (!of) return ['none', 'No lock result recorded'];
    return [got === of ? 'good' : 'bad', `${got} of ${of} ${what}`];
  };
  const mark = (r) => ({ good: '✓', bad: '✗', none: '–' })[verdict(r)[0]];
  const title = (r) => [name(r), who(r), when(r)].filter(Boolean).join(' · ');
  // Rows arrive newest first, so the first row of each experiment and controller is its latest run.
  function shown(all) {
    const seen = new Set();
    return rows.filter((r) => {
      const key = [name(r), who(r), r.kind].join('|'), repeat = seen.has(key);
      if (r.version !== 'Earlier model') seen.add(key);
      return all || r.id === current || (!repeat && r.version !== 'Earlier model');
    });
  }
  const grouped = (list) => {
    const groups = new Map();
    for (const r of list) groups.set(name(r), [...(groups.get(name(r)) || []), r]);
    return groups;
  };
  function populate() {
    const selected = current ? 'run:' + current : '';
    select.replaceChildren();
    for (const [heading, list] of grouped(shown($('older-runs').checked))) {
      const group = document.createElement('optgroup');
      group.label = heading;
      for (const r of list) group.append(new Option(`${mark(r)} ${who(r)} · ${verdict(r)[1]} · ${when(r)}`, 'run:' + r.id));
      select.append(group);
    }
    if (current && ![...select.options].some((o) => o.value === selected))
      select.prepend(new Option('Selected saved run', selected));
    select.value = selected;
    const row = rows.find((r) => r.id === current);
    $('run-context').textContent = row ? name(row) : '';
  }
  function matches() {
    if (!dialog.open) return;
    const term = $('run-search').value.toLowerCase().trim();
    const entries = shown($('older-runs').checked).filter(
      (r) =>
        (!compare || r.id !== current) &&
        [title(r), verdict(r)[1], r.name, r.kind, r.id, ...r.scenarios, ...r.controllers, ...r.starts]
          .join(' ')
          .toLowerCase()
          .includes(term),
    );
    const list = $('run-results');
    list.replaceChildren();
    const groups = grouped(entries);
    $('run-count').textContent = loading ? 'Reading saved runs…' : failure ||
      `${groups.size} experiments · ${entries.length} runs` + ($('older-runs').checked ? '' : ' (the latest run of each experiment and controller)');
    for (const [heading, items] of groups) {
      const h = document.createElement('h3'), why = document.createElement('p');
      h.textContent = heading;
      why.textContent = experimentPurpose(items[0].name);
      list.append(h, ...(why.textContent ? [why] : []));
      for (const r of items) {
        const b = document.createElement('button'),
          details = document.createElement('small'),
          [kind, text] = verdict(r);
        b.type = 'button';
        b.innerHTML = `<span class="chip ${kind}"></span><span></span>`;
        b.children[0].textContent = text;
        b.children[1].textContent = who(r);
        details.textContent = [label(r.kind), label(r.starts[0]), when(r), r.version === 'Earlier model' ? 'recorded with an earlier model' : ''].filter(Boolean).join(' · ');
        b.append(details);
        list.append(b);
        b.onclick = () => {
          dialog.close();
          if (compare) compare(r.id);
          else choice('run:' + r.id);
        };
      }
    }
  }
  function open(onCompare = null) {
    compare = onCompare;
    $('finder-heading').textContent = compare ? 'Compare with another run' : 'Choose an experiment';
    $('run-search').value = '';
    dialog.showModal();
    matches();
    $('run-search').focus();
  }
  async function refresh() {
    const token = ++request;
    loading = true;
    failure = '';
    matches();
    try {
      const result = await runData('/api/runs');
      if (token !== request) return;
      rows = result;
      // An explicit link always opens its recording. A fresh visit opens the newest complete rich experiment.
      const latest = rows.find((r) => r.export_version === 'v2' && r.status !== 'refused');
      if (!current && !params().get('s')) {
        const first = latest || rows.find((r) => r.version !== 'Earlier model');
        // A first visit lands on the newest recording; the finder then shows what else exists.
        if (first) { choice('run:' + first.id); return; }
      }
      populate();
    } catch (err) {
      if (token === request) failure = err.message;
    }
    if (token === request) {
      loading = false;
      matches();
    }
  }
  $('find-run').onclick = () => open();
  $('reload-runs').onclick = refresh;
  $('run-search').oninput = matches;
  $('older-runs').onchange = () => {
    populate();
    matches();
  };
  const ready = refresh();
  return { saved: current, compare: open, open, ready };
}
