import { label } from './run-labels.js';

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
  const title = (r) =>
    [
      label(r.name || r.id),
      r.controllers.map(label).join(', '),
      r.date ? new Date(r.date).toLocaleString() : '',
    ]
      .filter(Boolean)
      .join(' · ');
  function populate() {
    const selected = current ? 'run:' + current : '';
    const included = rows.filter(
      (r) => r.version !== 'Earlier model' || $('older-runs').checked || r.id === current,
    );
    select.replaceChildren(...included.map((r) => new Option(title(r), 'run:' + r.id)));
    if (current && ![...select.options].some((o) => o.value === selected))
      select.prepend(new Option('Selected saved run', selected));
    select.value = selected;
  }
  function matches() {
    if (!dialog.open) return;
    const term = $('run-search').value.toLowerCase().trim();
    const entries = rows.filter(
      (r) =>
        ($('older-runs').checked || r.version !== 'Earlier model') &&
        (!compare || r.id !== current) &&
        [title(r), r.name, r.kind, r.id, ...r.scenarios, ...r.controllers, ...r.starts]
          .join(' ')
          .toLowerCase()
          .includes(term),
    );
    const list = $('run-results');
    list.replaceChildren();
    $('run-count').textContent = loading ? 'Reading saved runs…' : failure || entries.length + ' saved runs';
    for (const r of entries) {
      const b = document.createElement('button'),
        details = document.createElement('small');
      b.type = 'button';
      b.textContent = title(r);
      details.textContent = [label(r.kind), r.outcome, r.version].filter(Boolean).join(' · ');
      b.append(details);
      list.append(b);
      b.onclick = () => {
        dialog.close();
        if (compare) compare(r.id);
        else choice('run:' + r.id);
      };
    }
  }
  function open(onCompare = null) {
    compare = onCompare;
    $('finder-heading').textContent = compare ? 'Compare with another run' : 'Find a run';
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
