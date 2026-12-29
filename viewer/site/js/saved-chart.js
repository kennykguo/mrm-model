import { TimeStack, cat } from './ui.js';
import { Scale } from './scales.js';
import { getJSON } from './data.js';
import { runData } from './experiment-picker.js';
import { signal, number } from './run-labels.js';
import { add, select, preferred, origin } from './saved-values.js';

const cache = new Map();
function samples(p, key) {
  const query = { id: p.id, case: p.data.case, world: p.data.world, series: key, scope: 'bank' };
  const id = JSON.stringify(query);
  if (!cache.has(id)) {
    if (cache.size >= 16) cache.delete(cache.keys().next().value);
    cache.set(
      id,
      runData('/api/run', query).catch((e) => {
        cache.delete(id);
        throw e;
      }),
    );
  }
  return cache.get(id);
}
function sampleIndex(times, now) {
  let lo = 0,
    hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= now + 1e-12) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}
function sampleText(key, value, s) {
  if (value == null) return 'Not recorded';
  if (key === 'controller/state') {
    const mode = ['Initializing', 'Acquiring', 'Tracking', 'Holding', 'Reacquiring', 'Fault'][value];
    if (mode) return mode;
  }
  return number(value * s.scale) + (s.unit ? ' ' + s.unit : '');
}
let die;
async function bankScene(host, p, actions) {
  if (!/lightmatter_2026_eight_ring_transmitter/i.test(p.data.device || '') || p.data.rings !== 8) return null;
  try {
    const [{ Scene3D }, meta] = await Promise.all([import('./scene3d.js'), getJSON('data/meta.json')]);
    if (!host.isConnected || meta.n_rings !== p.data.rings) return null;
    if (!die) {
      const stage = document.createElement('div');
      stage.className = 'stage';
      host.append(stage);
      die = { stage, select: null };
      die.scene = new Scene3D(stage, meta, { onPick: (r) => die.select?.(r), onHover: () => {} });
    } else host.append(die.stage);
    die.select = (r) => actions.ring(p, r);
    die.scene.setRing(p.data.ring);
    die.scene.resize();
    add(
      host,
      'p',
      'LIGHTMATTER_2026 reference layout. Ring colors show this bank’s saved readings. The surface is schematic.',
      'foot',
    );
    return die.scene;
  } catch {
    if (die && !die.scene) die = null;
    if (host.isConnected)
      add(host, 'p', 'The 3-D drawing is unavailable. The ring readings are listed below.', 'foot');
    return null;
  }
}

export function chart(
  root,
  p,
  keys,
  first,
  actions,
  { bank = false, scene = false, title = 'Recorded signal' } = {},
) {
  if (!keys.length) {
    add(root, 'p', 'This run has no recording for this panel.', 'sub');
    return;
  }
  const box = add(root, 'div', null, 'lane');
  let k = keys.includes(p.signal) ? p.signal : preferred(keys, first);
  const chooser = select(
    box,
    title,
    keys.map((k) => {
      const s = signal(k, p.data.dt);
      return [k, s.title + ' · ' + s.window];
    }),
    k,
    (next) => {
      p.signal = next;
      load(next);
    },
  );
  const role = add(box, 'p', null, 'sub'),
    drawing = scene ? add(box, 'div') : null;
  const wrap = add(box, 'div', null, 'plotwrap');
  const read = add(box, 'output', null, 'readout');
  const bankRow = add(box, 'div', null, 'saved-bank-values');
  let stack,
    series,
    s,
    activeScene,
    scale,
    ratioEnd = 0,
    fallbackCursor;
  const all = bank || actions.all();
  const rings = all ? Array.from({ length: p.data.rings }, (_, i) => i) : [p.data.ring];
  const ringButtons = all
    ? rings.map((r) => {
        const b = add(bankRow, 'button', 'R' + r, 'ghost');
        b.onclick = () => actions.ring(p, r);
        return b;
      })
    : [];
  function paint(time) {
    if (!series) return;
    const idx = sampleIndex(series.t, time);
    const row = idx < 0 || (p.data.duration != null && time > p.data.duration + 1e-12) ? null : series.y[idx];
    const values = row || Array(p.data.rings).fill(null);
    const ring = p.data.ring;
    read.textContent = row
      ? 'Ring ' +
        ring +
        ' · ' +
        sampleText(k, values[ring], s) +
        ' · sample at ' +
        number(series.t[idx] * 1000) +
        ' ms'
      : 'No sample at this time';
    ringButtons.forEach((b, r) => {
      b.textContent = 'R' + r + ' · ' + sampleText(k, values[r], s);
    });
    stack?.setTime(time * 1000);
    if (fallbackCursor) {
      const x = ratioEnd ? (600 * time) / ratioEnd : 0;
      fallbackCursor.setAttribute('x1', x);
      fallbackCursor.setAttribute('x2', x);
    }
    activeScene?.setRecordedReadings(values, scale);
  }
  const handle = {
    paint,
    dispose() {
      stack?.observer.disconnect();
      if (stack?.gd && window.Plotly) window.Plotly.purge(stack.gd);
    },
  };
  p.charts.push(handle);
  function offlinePlot(series, low, high, duration) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const element = (tag, attrs) => {
      const el = document.createElementNS(svg.namespaceURI, tag);
      for (const [a, v] of Object.entries(attrs)) el.setAttribute(a, v);
      svg.append(el);
      return el;
    };
    svg.setAttribute('viewBox', '0 0 600 125');
    svg.setAttribute('class', 'plot');
    svg.setAttribute('preserveAspectRatio', 'none');
    wrap.append(svg);
    ratioEnd = duration;
    for (const ring of rings) {
      let path = '',
        pen = false;
      for (let i = 0; i < series.t.length; i++) {
        const v = series.y[i][ring];
        if (v == null) {
          pen = false;
          continue;
        }
        const y = high === low ? 62 : 119 - (112 * (v - low)) / (high - low);
        path += (pen ? 'L' : 'M') + ((600 * series.t[i]) / duration).toFixed(1) + ',' + y.toFixed(1);
        pen = true;
      }
      element('path', {
        d: path,
        fill: 'none',
        stroke: cat(ring),
        'stroke-width': 1.6,
        'vector-effect': 'non-scaling-stroke',
      });
    }
    fallbackCursor = element('line', { y1: 0, y2: 125, stroke: 'currentColor' });
    svg.onclick = (e) => {
      const r = svg.getBoundingClientRect();
      actions.seek((duration * (e.clientX - r.left)) / r.width);
    };
  }
  async function load(key) {
    k = key;
    s = signal(key, p.data.dt);
    const version = Symbol();
    handle.token = version;
    role.textContent = origin(key) + ' · ' + s.window;
    read.textContent = 'Reading signal…';
    series = null;
    activeScene = null;
    fallbackCursor = null;
    handle.dispose();
    stack = null;
    wrap.replaceChildren();
    drawing?.replaceChildren();
    try {
      const result = await samples(p, key);
      if (handle.token !== version || !box.isConnected) return;
      series = result;
      const duration = Math.max(actions.duration(), series.t.at(-1) || 0);
      let lo = Infinity,
        hi = -Infinity;
      for (const row of series.y)
        for (const r of rings)
          if (row[r] != null) {
            lo = Math.min(lo, row[r]);
            hi = Math.max(hi, row[r]);
          }
      scale = new Scale('inferno', lo, hi > lo ? hi : lo + 1, s.unit, s.title);
      if (window.Plotly && duration > 0) {
        stack = new TimeStack(wrap, { onSeek: (ms) => actions.seek(ms / 1000) });
        stack.render(
          {
            tMs: series.t.map((t) => t * 1000),
            m: { duration_s: duration },
            scn: { events: p.events, summary: { score_from_s: p.data.scoreFrom } },
          },
          [
            {
              title: s.title,
              traces: rings.map((r) => ({
                name: 'Ring ' + r,
                color: cat(r),
                y: series.y.map((row) => (row[r] == null ? null : row[r] * s.scale)),
                shape: key.startsWith('controller/') || key.endsWith(':last') ? 'hv' : 'linear',
                unit: s.unit,
                mode: series.t.length === 1 ? 'markers' : 'lines',
              })),
            },
          ],
          { legend: all, ring: p.data.ring },
        );
      } else if (duration > 0) offlinePlot(series, lo, hi, duration);
      paint(actions.time());
      if (drawing && !p.secondary && box.isConnected) {
        const result = await bankScene(drawing, p, actions);
        if (handle.token === version && box.isConnected) {
          activeScene = result;
          paint(actions.time());
        }
      }
    } catch (err) {
      if (handle.token === version && box.isConnected) read.textContent = err.message;
    }
  }
  load(chooser.value);
}
