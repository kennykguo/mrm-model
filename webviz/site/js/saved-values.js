import { label, number, signal } from './run-labels.js';

export const byId = (id) => document.getElementById(id);
export function add(root, tag, text, cls) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  root.append(el);
  return el;
}
export function details(root, title) {
  const box = add(root, 'details');
  add(box, 'summary', title);
  return box;
}
export function facts(root, data) {
  const dl = add(root, 'dl');
  for (const [key, value] of Object.entries(data || {})) {
    add(dl, 'dt', label(key));
    const dd = add(dl, 'dd');
    if (Array.isArray(value) && value.every((v) => v === null || typeof v !== 'object'))
      dd.textContent = value.map(number).join(', ');
    else if (value && typeof value === 'object') facts(dd, value);
    else dd.textContent = number(value);
  }
}
export function reveal(root, title, data) {
  if (!data || !Object.keys(data).length) return;
  const box = details(root, title);
  box.ontoggle = () => {
    if (box.open && box.children.length === 1) facts(box, data);
  };
}
export function select(root, title, options, value, change) {
  const l = add(root, 'label', title + ' ', 'ctl'),
    sel = add(l, 'select');
  sel.setAttribute('aria-label', title);
  for (const [k, text] of options) sel.add(new Option(text, k));
  sel.value = value;
  sel.onchange = () => change(sel.value);
  return sel;
}
export function button(root, text, action) {
  const b = add(root, 'button', text, 'ghost');
  b.type = 'button';
  b.onclick = action;
  return b;
}
export const indexes = (n) => Array.from({ length: n }, (_, i) => [i, String(i)]);
export function preferred(keys, first) {
  return (
    keys.find((k) => k.startsWith(first + '@') && /:(mean|last)$/.test(k)) ||
    keys.find((k) => k.startsWith(first + '@')) ||
    keys[0]
  );
}
export function origin(key) {
  if (key.startsWith('monitor_code@')) return 'What the controller could observe';
  if (key.startsWith('controller/')) return 'Controller state';
  if (key.startsWith('heater_code@')) return 'Applied heater command';
  return 'What the simulator knew internally';
}
export function readings(data, dt) {
  return Object.fromEntries(
    Object.entries(data || {}).map(([key, v]) => {
      const s = signal(key, dt);
      return [
        key === 'heater_code' && data.code_ok != null ? 'Required heater code' : s.title,
        typeof v === 'number' ? v * s.scale : v,
      ];
    }),
  );
}
export function eventsFor(d) {
  const events = [];
  for (const w of d.program?.windows || []) {
    const target =
      w.site ||
      (w.elements?.length
        ? label(w.level) + ' ' + w.elements.join(', ')
        : { ring: 'All rings', line: 'All laser lines', die: 'Whole bank' }[w.level] || label(w.level));
    let start = label(w.signal) + ' starts',
      end = label(w.signal) + ' window ends';
    if (d.scenario === 'squelch' && w.signal === 'data.swing_scale' && typeof w.amplitude === 'number') {
      start = 'Drive swing falls to ' + number((1 + w.amplitude) * 100) + '%';
      end = 'Drive swing returns';
    } else if (d.scenario === 'fibre_loss_step' && w.signal === 'optical.input_loss_delta_db') {
      start = 'Input loss changes by ' + number(w.amplitude) + ' dB';
    }
    for (const [t, text] of [
      [w.start, start],
      [w.end, end],
    ]) {
      if (Number.isFinite(t) && t >= 0 && t <= d.duration)
        events.push({ t_s: t, label: target + ' · ' + text });
    }
  }
  return events.sort((a, b) => a.t_s - b.t_s);
}
