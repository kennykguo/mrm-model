import { runData } from './experiment-picker.js';
import { deviceLabel, label, number } from './run-labels.js';
import { byId, add, button, select, indexes, eventsFor } from './saved-values.js';
import { renderSection } from './saved-sections.js';
import { onThemeChange } from './theme.js';

export async function startSavedReplay(picker) {
  document.body.classList.add('saved-experiment');
  const q = () => new URLSearchParams(location.hash.slice(1));
  const nav = [...byId('nav').querySelectorAll('a[data-v]')];
  const views = [...document.querySelectorAll('.view[data-view]')];
  let panels = [],
    view = 'scenario',
    part = 'ring',
    all = false,
    time = 0,
    playing = false,
    frame,
    prev = 0,
    generation = 0;
  const slider = byId('scrub'),
    status = byId('status'),
    choices = byId('run-choices');
  slider.step = 'any';
  choices.hidden = false;
  function store(fields) {
    const params = q();
    for (const [key, value] of Object.entries(fields)) {
      if (value == null) params.delete(key);
      else params.set(key, value);
    }
    history.replaceState(null, '', '#' + params.toString());
  }
  function navigate(name) {
    view = nav.some((a) => a.dataset.v === name) ? name : 'scenario';
    store({ v: view });
    render();
  }
  function clearCharts(p) {
    for (const chart of p.charts) chart.dispose();
    p.charts = [];
  }
  function duration() {
    return Math.max(0, ...panels.map((p) => Number(p.data?.duration) || 0));
  }
  function clock(t) {
    time = Math.max(0, Math.min(duration(), Number(t) || 0));
    slider.value = time;
    byId('time').textContent = 't = ' + number(time * 1000) + ' ms / ' + number(duration() * 1000) + ' ms';
    slider.setAttribute('aria-valuetext', number(time * 1000) + ' milliseconds');
    for (const p of panels) for (const plot of p.charts) plot.paint(time);
  }
  function play(on) {
    cancelAnimationFrame(frame);
    playing = !!on && duration() > 0;
    byId('play').textContent = playing ? 'Pause' : 'Play';
    byId('play').setAttribute('aria-label', byId('play').textContent);
    if (!playing) {
      store({ t: time });
      return;
    }
    if (time >= duration()) clock(0);
    prev = performance.now();
    const animate = (now) => {
      const elapsed = Math.min(0.25, (now - prev) / 1000);
      prev = now;
      clock(time + ((elapsed * duration()) / 12) * Number(byId('speed').value));
      if (time >= duration()) play(false);
      else frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);
  }
  function seek(t) {
    play(false);
    clock(t);
    store({ t: time });
  }
  function setCompare(id) {
    const params = q();
    if (id) params.set('with', id);
    else params.delete('with');
    for (const k of ['case2', 'w2', 'r2', 'ambient2', 'bias2']) params.delete(k);
    location.hash = params.toString();
  }
  function setOptions(p, patch) {
    play(false);
    const options = { ...p.options, ...patch };
    if ('case' in patch) Object.assign(options, { world: 0, ring: 0, ambient: 0, bias: 0 });
    const suffix = p.secondary ? '2' : '';
    for (const [k, v] of Object.entries(options))
      store({ [({ world: 'w', ring: 'r' }[k] || k) + suffix]: v });
    return load(p, options);
  }
  function controls(root, p, secondary = false) {
    const d = p.data;
    if (d.cases.length > 1)
      select(
        root,
        'Group',
        d.cases.map((c) => [c, label(c)]),
        d.case,
        (v) => setOptions(p, { case: v }),
      );
    if (d.batch > 1) select(root, 'Sampled bank', indexes(d.batch), d.world, (v) => setOptions(p, { world: v }));
    if (secondary && d.rings > 1)
      select(root, 'Ring', indexes(d.rings), d.ring, (v) => setOptions(p, { ring: v }));
  }
  const actions = {
    time: () => time,
    duration,
    seek,
    part: () => part,
    setPart: (id) => {
      part = id;
      store({ p: id });
      render();
    },
    all: () => all,
    choose: setOptions,
    ring: (p, r) => setOptions(p, { ring: r }),
    secondaryControls: (r, p) => controls(add(r, 'div', null, 'saved-controls'), p, true),
  };
  function header() {
    const first = panels[0]?.data,
      rings = byId('rings');
    rings.replaceChildren();
    choices.replaceChildren();
    if (first) {
      controls(choices, panels[0]);
      for (let i = 0; i < first.rings; i++) {
        const b = button(rings, 'R' + i, () => setOptions(panels[0], { ring: i }));
        b.setAttribute('aria-pressed', String(i === first.ring));
        b.setAttribute('aria-label', 'Select ring ' + i);
      }
      if (first.rings > 1 && first.channels.length) {
        const b = button(rings, 'All ' + first.rings, () => {
          all = !all;
          store({ a: all ? 1 : 0 });
          render();
        });
        b.setAttribute('aria-pressed', String(all));
        b.setAttribute('aria-label', 'Show all rings together');
      }
      byId('run-caption').textContent = [deviceLabel(first.device), label(first.controller || first.kind)]
        .filter(Boolean)
        .join(' · ');
    } else byId('run-caption').textContent = 'Saved experiment';
    button(choices, panels.length === 2 ? 'Remove comparison' : 'Compare runs', () =>
      panels.length === 2 ? setCompare(null) : picker.compare(setCompare),
    );
    const end = duration(),
      timed = panels.some((p) => p.data?.channels.length) && end > 0;
    slider.max = end;
    document.querySelector('.scrub-row').hidden = !timed;
    document.querySelector('.playback-controls').hidden = !timed;
    document.querySelector('.ring-control').hidden = !first?.rings;
    byId('rate').textContent =
      number(((end * 1000) / 12) * Number(byId('speed').value)) + ' ms of model time per second';
    const ticks = byId('events');
    ticks.replaceChildren();
    for (const e of panels[0]?.events || []) {
      if (!end) break;
      const b = button(ticks, '', () => seek(e.t_s));
      b.style.left = (100 * e.t_s) / end + '%';
      b.title = number(e.t_s * 1000) + ' ms · ' + e.label;
    }
  }
  function render() {
    header();
    for (const p of panels) clearCharts(p);
    for (const section of views) {
      section.hidden = section.dataset.view !== view;
      let grid = section.querySelector('.saved-columns');
      if (!grid) grid = add(section, 'div', null, 'saved-columns');
      else grid.replaceChildren();
      if (section.hidden) continue;
      for (const p of panels) {
        const card = add(grid, 'section', null, 'card record-card');
        if (p.error) add(card, 'p', p.error, 'status error');
        else if (!p.data) add(card, 'p', 'Reading saved experiment…', 'sub');
        else renderSection(card, p, view, actions);
      }
    }
    for (const link of nav) {
      const params = q();
      params.set('v', link.dataset.v);
      link.href = '#' + params;
      if (link.dataset.v === view) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    if (panels.some((p) => p.data)) clock(time);
  }
  async function load(p, options) {
    const ticket = ++p.request,
      gen = generation;
    p.options = options;
    p.data = null;
    p.error = null;
    p.events = [];
    render();
    try {
      const d = await runData('/api/run', { id: p.id, ...options });
      if (gen !== generation || ticket !== p.request) return;
      p.data = d;
      p.options = {
        case: d.case,
        world: d.world,
        ring: d.ring,
        ...(d.grid && { ambient: d.grid.a, bias: d.grid.b }),
      };
      p.events = eventsFor(d);
    } catch (e) {
      if (gen !== generation || ticket !== p.request) return;
      p.error = e.message;
    }
    render();
  }
  function route() {
    cancelAnimationFrame(frame);
    playing = false;
    byId('play').textContent = 'Play';
    byId('play').setAttribute('aria-label', 'Play');
    generation++;
    panels.forEach(clearCharts);
    const params = q();
    view = nav.find((a) => a.dataset.v === params.get('v'))?.dataset.v || 'scenario';
    part = params.get('p') || 'ring';
    time = Math.max(0, Number(params.get('t')) || 0);
    all = params.get('a') === '1';
    panels = [params.get('run'), params.get('with')]
      .filter(Boolean)
      .map((id, i) => ({ id, secondary: i === 1, charts: [], events: [], request: 0 }));
    for (const [i, p] of panels.entries()) {
      const suffix = i ? '2' : '',
        options = {};
      for (const [name, key] of [
        ['case', 'case'],
        ['world', 'w'],
        ['ring', 'r'],
        ['ambient', 'ambient'],
        ['bias', 'bias'],
      ])
        if (params.has(key + suffix)) options[name] = params.get(key + suffix);
      load(p, options);
    }
  }
  status.textContent = '';
  byId('nav').addEventListener('click', (e) => {
    const link = e.target.closest('a[data-v]');
    if (!link || e.metaKey || e.ctrlKey) return;
    e.preventDefault();
    navigate(link.dataset.v);
  });
  byId('play').onclick = () => play(!playing);
  byId('speed').onchange = header;
  slider.oninput = () => seek(slider.value);
  document.addEventListener('keydown', (e) => {
    if (e.target.closest('input, select, button, summary, a, dialog') || !duration()) return;
    if (e.key === ' ') {
      e.preventDefault();
      play(!playing);
    } else if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
      e.preventDefault();
      seek(time + (e.key === 'ArrowRight' ? 1 : -1) * duration() * (e.shiftKey ? 0.01 : 0.001));
    }
  });
  window.addEventListener('hashchange', route);
  onThemeChange(render);
  route();
}
