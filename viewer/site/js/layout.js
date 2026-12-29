// Chip layout view: the bank as a flat mask layout, the way a layout editor shows it. Black canvas, dot grid,
// every layer a hard outline with its own stipple fill. Shapes come from js/layout-shapes.js at true size;
// outlines are never thinner than one screen pixel, so a 0.4 µm waveguide still shows when zoomed out.
// Drag to pan, wheel to zoom, click a ring to select it. The download writes the shown layers with js/gds.js.
import { buildLayout } from './layout-shapes.js';
import { writeGds } from './gds.js';

const TILE = 8;          // stipple tile, screen pixels
const GROUPS = [
  ['model', 'From the model', 'Positions and sizes come from the simulation’s own numbers. Each entry says which of them are assumed.'],
  ['illustrative', 'Illustrative connections (not in the model)', 'How a chip like this connects to the outside, drawn with dashed outlines. It follows the published description of the chip platform and is not Lightmatter’s layout. None of it affects the simulation.'],
];

function stippleTile(colour, fill, px) {
  const c = document.createElement('canvas');
  c.width = c.height = TILE * px;
  const x = c.getContext('2d');
  x.scale(px, px);
  x.strokeStyle = x.fillStyle = colour;
  x.lineWidth = 1;
  const stroke = (pairs) => { x.beginPath(); for (const [a, b, d, e] of pairs) { x.moveTo(a, b); x.lineTo(d, e); } x.stroke(); };
  const forward = [[-1, TILE + 1, TILE + 1, -1], [-1, 1, 1, -1], [TILE - 1, TILE + 1, TILE + 1, TILE - 1]];
  const back = [[-1, -1, TILE + 1, TILE + 1], [-1, TILE - 1, 1, TILE + 1], [TILE - 1, -1, TILE + 1, 1]];
  if (fill === 'solid') { x.globalAlpha = 0.55; x.fillRect(0, 0, TILE, TILE); }
  else if (fill === 'forward') stroke(forward);
  else if (fill === 'back') stroke(back);
  else if (fill === 'cross') stroke([...forward, ...back]);
  else if (fill === 'dots') { x.fillRect(1, 1, 1.5, 1.5); x.fillRect(5, 5, 1.5, 1.5); }
  return c;
}

const inLoop = (loop, x, y) => {
  let inside = false;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const [xi, yi] = loop[i];
    const [xj, yj] = loop[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};

const nearLoop = (loop, x, y, reach) => {
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const [ax, ay] = loop[j];
    const [bx, by] = loop[i];
    const dx = bx - ax;
    const dy = by - ay;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
    if (Math.hypot(x - ax - t * dx, y - ay - t * dy) <= reach) return true;
  }
  return false;
};

const niceLength = (um) => {
  const p = 10 ** Math.floor(Math.log10(um));
  return [5, 2, 1].map((m) => m * p).find((v) => v <= um) || p;
};

const lengthText = (um) => (um >= 1 ? `${Number(um.toPrecision(3))} µm` : `${Number((um * 1000).toPrecision(3))} nm`);

export class LayoutView {
  constructor(root, meta, { onPick } = {}) {
    this.root = root;
    this.onPick = onPick;
    this.ring = 0;
    this.stage = root.querySelector('.layout-stage');
    this.readout = root.querySelector('.layout-coords');
    this.list = root.querySelector('.layout-layers');
    if (!meta.geometry) {
      this.stage.textContent = 'This run has no chip geometry to draw.';
      return;
    }
    this.layout = buildLayout(meta.geometry);
    for (const layer of this.layout.layers) {
      for (const shape of layer.shapes) {
        const b = [Infinity, Infinity, -Infinity, -Infinity];
        for (const [x, y] of shape.loops[0]) { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); }
        shape.box = b;
      }
    }
    // model layers are drawn last, on top of the illustrative ones
    this.order = [...this.layout.layers.filter((l) => l.group !== 'model'), ...this.layout.layers.filter((l) => l.group === 'model')];
    this.canvas = document.createElement('canvas');
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', 'Chip layout drawing. Drag to move, scroll to zoom, arrow keys to move, plus and minus to zoom.');
    this.stage.prepend(this.canvas);
    this.tip = document.createElement('div');
    this.tip.className = 'tooltip';
    this.tip.hidden = true;
    this.stage.appendChild(this.tip);
    this.view = { x: 0, y: 0, scale: 1 };   // centre (µm) and screen pixels per µm
    this.fitted = false;
    this.px = 0;
    this.buildList();
    this.bind();
    new ResizeObserver(() => this.resize()).observe(this.stage);
  }

  // ---- layer list with show / hide switches
  buildList() {
    this.list.textContent = '';
    this.swatches = [];
    this.marks = [];
    for (const [id, title, blurb] of GROUPS) {
      const layers = this.layout.layers.filter((l) => l.group === id);
      const section = document.createElement('section');
      section.className = `layout-group ${id}`;
      const head = document.createElement('h3');
      head.textContent = title;
      const all = document.createElement('button');
      all.type = 'button';
      all.className = 'ghost';
      const mark = () => { all.textContent = layers.some((l) => l.shown) ? 'Hide all' : 'Show all'; };
      this.marks.push(mark);
      all.addEventListener('click', () => {
        const on = !layers.some((l) => l.shown);
        layers.forEach((l) => { l.shown = on; l.box.checked = on; });
        mark();
        this.draw();
      });
      head.appendChild(all);
      const text = document.createElement('p');
      text.className = 'sub';
      text.textContent = blurb;
      section.append(head, text);
      for (const layer of layers) {
        const row = document.createElement('label');
        row.className = 'layout-layer';
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.checked = layer.shown;
        layer.box = box;
        box.addEventListener('change', () => { layer.shown = box.checked; mark(); this.draw(); });
        const sw = document.createElement('canvas');
        sw.className = 'layout-swatch';
        sw.width = 44; sw.height = 32;
        this.swatches.push([sw, layer]);
        const body = document.createElement('span');
        const name = document.createElement('b');
        name.textContent = layer.name;
        const number = document.createElement('small');
        number.textContent = `GDSII layer ${layer.gds}`;
        const note = document.createElement('span');
        note.className = 'note';
        note.textContent = layer.note;
        body.append(name, number, note);
        row.append(box, sw, body);
        section.appendChild(row);
      }
      mark();
      this.list.appendChild(section);
    }
    for (const [sw, layer] of this.swatches) {
      const x = sw.getContext('2d');
      x.fillStyle = '#000';
      x.fillRect(0, 0, sw.width, sw.height);
      if (layer.fill !== 'none') { x.fillStyle = x.createPattern(stippleTile(layer.colour, layer.fill, 2), 'repeat'); x.fillRect(4, 4, sw.width - 8, sw.height - 8); }
      x.strokeStyle = layer.colour;
      x.lineWidth = 2;
      if (layer.group !== 'model') x.setLineDash([6, 4]);
      x.strokeRect(4, 4, sw.width - 8, sw.height - 8);
    }
  }

  bind() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener('pointerdown', (e) => {
      c.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, moved: false };
      c.classList.add('dragging');
    });
    c.addEventListener('pointermove', (e) => {
      const p = this.pointer(e);
      if (drag) {
        const dx = e.clientX - drag.x;
        const dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        if (drag.moved) {
          this.view.x -= dx / this.view.scale;
          this.view.y += dy / this.view.scale;
          drag.x = e.clientX; drag.y = e.clientY;
          this.moved = true;
          this.tip.hidden = true;
          this.draw();
        }
      } else this.hover(p, e);
      this.coords(p);
    });
    const end = (e) => {
      c.classList.remove('dragging');
      if (drag && !drag.moved && e.type === 'pointerup') {
        const hit = this.hit(this.pointer(e));
        if (hit && hit.ring != null && this.onPick) this.onPick(hit.ring);
      }
      drag = null;
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', () => { this.tip.hidden = true; this.coords(null); });
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.zoomAt(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), this.pointer(e));
      this.coords(this.pointer(e));
    }, { passive: false });
    c.addEventListener('keydown', (e) => {
      const step = 60 / this.view.scale;
      const move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
      if (move) { this.view.x += move[0]; this.view.y += move[1]; this.moved = true; }
      else if (e.key === '+' || e.key === '=') this.zoomAt(1.5);
      else if (e.key === '-') this.zoomAt(1 / 1.5);
      else return;
      e.preventDefault();
      e.stopPropagation();
      this.draw();
    });
    const on = (name, fn) => this.root.querySelector(`[data-layout="${name}"]`)?.addEventListener('click', fn);
    on('fit', () => this.fit());
    on('rings', () => this.fit(this.layout.places.rings));
    on('ring', () => this.fit(this.layout.places.ringBox(this.ring)));
    on('coupler', () => {
      // the fibre end is illustrative: switch those layers on so there is something to see.
      for (const l of this.layout.layers) if (l.group !== 'model') { l.shown = true; if (l.box) l.box.checked = true; }
      this.marks.forEach((mark) => mark());
      this.fit(this.layout.places.coupler);
    });
    on('in', () => this.zoomAt(1.5));
    on('out', () => this.zoomAt(1 / 1.5));
    on('gds', () => this.download());
  }

  // ---- view
  pointer(e) {
    const r = this.canvas.getBoundingClientRect();
    const sx = e.clientX - r.left;
    const sy = e.clientY - r.top;
    return { sx, sy, x: this.view.x + (sx - r.width / 2) / this.view.scale, y: this.view.y - (sy - r.height / 2) / this.view.scale };
  }

  zoomAt(factor, p) {
    const before = this.view.scale;
    const scale = Math.max(0.2, Math.min(4000, before * factor));
    if (p) {
      // keep the point under the cursor where it is
      this.view.x = p.x - ((p.x - this.view.x) * before) / scale;
      this.view.y = p.y - ((p.y - this.view.y) * before) / scale;
    }
    this.view.scale = scale;
    this.moved = true;
    this.draw();
  }

  fit(box) {
    const shown = this.layout.layers.filter((l) => l.shown);
    const b = box || this.layout.bounds(shown.length ? shown : this.layout.layers);
    const w = this.stage.clientWidth;
    const h = this.stage.clientHeight;
    if (!w || !h) return;
    this.view.x = (b[0] + b[2]) / 2;
    this.view.y = (b[1] + b[3]) / 2;
    this.view.scale = Math.min((w - 60) / (b[2] - b[0]), (h - 80) / (b[3] - b[1]));
    this.fitted = true;
    // a whole-layout fit follows the window until the reader moves the view.
    this.moved = !!box;
    this.tip.hidden = true;
    this.draw();
  }

  resize() {
    if (!this.canvas) return;
    const w = this.stage.clientWidth;
    const h = this.stage.clientHeight;
    if (!w || !h) return;   // hidden
    const px = Math.min(2, window.devicePixelRatio || 1);
    if (this.canvas.width !== Math.round(w * px) || this.canvas.height !== Math.round(h * px) || px !== this.px) {
      this.canvas.width = Math.round(w * px);
      this.canvas.height = Math.round(h * px);
      this.canvas.style.width = `${w}px`;
      this.canvas.style.height = `${h}px`;
      if (px !== this.px) this.patterns = null;
      this.px = px;
    }
    if (!this.fitted || !this.moved) this.fit(); else this.draw();
  }

  setRing(r) {
    this.ring = r;
    if (this.canvas) this.draw();
  }

  // ---- drawing
  draw() {
    const c = this.canvas;
    if (!c || !this.px) return;   // not sized yet (the view is hidden)
    const g = c.getContext('2d');
    const px = this.px;
    const { x: cx, y: cy, scale } = this.view;
    const W = c.width;
    const H = c.height;
    const s = scale * px;
    const X = (x) => (x - cx) * s + W / 2;
    const Y = (y) => H / 2 - (y - cy) * s;
    const view = [cx - W / 2 / s, cy - H / 2 / s, cx + W / 2 / s, cy + H / 2 / s];
    if (!this.patterns) {
      this.patterns = new Map(this.layout.layers.filter((l) => l.fill !== 'none').map((l) => [l.id, g.createPattern(stippleTile(l.colour, l.fill, px), 'repeat')]));
    }
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = '#000';
    g.fillRect(0, 0, W, H);

    // dot grid: the smallest of 0.1, 1, 10, 100, 1000 µm that keeps the dots at least 8 pixels apart
    const grid = [0.1, 1, 10, 100, 1000].find((v) => v * scale >= 8) || 1000;
    this.grid = grid;
    g.fillStyle = '#5c626d';
    const dot = Math.max(1, Math.round(px));
    for (let i = Math.ceil(view[0] / grid); i * grid <= view[2]; i++) {
      for (let j = Math.ceil(view[1] / grid); j * grid <= view[3]; j++) g.fillRect(Math.round(X(i * grid)), Math.round(Y(j * grid)), dot, dot);
    }

    g.lineJoin = 'miter';
    for (const layer of this.order) {
      if (!layer.shown) continue;
      g.beginPath();
      for (const shape of layer.shapes) {
        const b = shape.box;
        if (b[2] < view[0] || b[0] > view[2] || b[3] < view[1] || b[1] > view[3]) continue;
        for (const loop of shape.loops) {
          g.moveTo(X(loop[0][0]), Y(loop[0][1]));
          for (let i = 1; i < loop.length; i++) g.lineTo(X(loop[i][0]), Y(loop[i][1]));
          g.closePath();
        }
      }
      if (layer.fill !== 'none') { g.fillStyle = this.patterns.get(layer.id); g.fill('evenodd'); }
      g.strokeStyle = layer.colour;
      g.lineWidth = px;
      g.setLineDash(layer.group === 'model' ? [] : [5 * px, 3 * px]);
      g.stroke();
    }
    g.setLineDash([]);

    // ring names, and a box around the selected ring
    const shownRings = this.layout.layers.some((l) => l.group === 'model' && l.shown);
    g.font = `${12 * px}px ${getComputedStyle(this.stage).fontFamily}`;
    g.textAlign = 'center';
    g.textBaseline = 'bottom';
    const crowded = this.layout.rings.length > 1 && Math.abs(this.layout.rings[1].x - this.layout.rings[0].x) * scale < 30;
    if (shownRings) {
      for (const { ring, x, y, radius } of this.layout.rings) {
        const selected = ring === this.ring;
        const half = radius + Math.max(1.5, 6 / scale);
        if (selected) {
          g.strokeStyle = '#fff';
          g.lineWidth = px;
          g.strokeRect(X(x - half), Y(y + half), 2 * half * s, 2 * half * s);
        }
        if (!selected && crowded) continue;   // names would overlap: keep the selected ring's only
        const text = `R${ring}`;
        const tx = X(x) + (half * s) + 4 * px;
        const ty = Y(y + half) + 13 * px;
        g.textAlign = 'left';
        const wide = g.measureText(text).width;
        g.fillStyle = 'rgba(0,0,0,0.75)';
        g.fillRect(tx - 2 * px, ty - 13 * px, wide + 4 * px, 15 * px);
        g.fillStyle = selected ? '#fff' : '#aab0bb';
        g.fillText(text, tx, ty);
      }
    }
    g.textAlign = 'center';
    for (const label of this.layout.labels) {
      if (!this.layout.layers.find((l) => l.id === label.layer)?.shown) continue;
      g.fillStyle = '#e8e8e8';
      g.fillText(label.text, X(label.x), Y(label.y) - 5 * px);
    }

    // scale bar
    const length = niceLength(140 / scale);
    const bx = 16 * px;
    const by = H - 18 * px;
    g.strokeStyle = g.fillStyle = '#fff';
    g.lineWidth = px;
    g.beginPath();
    g.moveTo(bx, by - 5 * px); g.lineTo(bx, by); g.lineTo(bx + length * s, by); g.lineTo(bx + length * s, by - 5 * px);
    g.stroke();
    g.textAlign = 'left';
    g.fillText(lengthText(length), bx, by - 8 * px);
    if (!this.last) this.coords(null);
  }

  coords(p) {
    this.last = p;
    const grid = `dot grid ${lengthText(this.grid || 10)}`;
    this.readout.textContent = p ? `x ${p.x.toFixed(2)} µm · y ${p.y.toFixed(2)} µm · ${grid}` : `move the pointer over the drawing for coordinates · ${grid}`;
  }

  // the topmost shown shape under the pointer; thin shapes are caught within a few pixels
  hit(p) {
    const reach = 4 / this.view.scale;
    for (let i = this.order.length - 1; i >= 0; i--) {
      const layer = this.order[i];
      if (!layer.shown) continue;
      for (const shape of layer.shapes) {
        const b = shape.box;
        if (p.x < b[0] - reach || p.x > b[2] + reach || p.y < b[1] - reach || p.y > b[3] + reach) continue;
        const inside = layer.fill !== 'none' && shape.loops.reduce((n, loop) => n + inLoop(loop, p.x, p.y), 0) % 2 === 1;
        if (inside || shape.loops.some((loop) => nearLoop(loop, p.x, p.y, reach))) return { layer, ring: shape.ring };
      }
    }
    // the open middle of a ring still selects that ring
    const ring = this.layout.layers.some((l) => l.group === 'model' && l.shown) && this.layout.rings.find((q) => Math.hypot(p.x - q.x, p.y - q.y) <= q.radius);
    return ring ? { layer: null, ring: ring.ring } : null;
  }

  hover(p, e) {
    const hit = this.hit(p);
    this.canvas.classList.toggle('pick', !!hit && hit.ring != null);
    if (!hit || !hit.layer) { this.tip.hidden = true; return; }
    const { layer, ring } = hit;
    this.tip.textContent = '';
    const name = document.createElement('b');
    name.textContent = layer.name + (ring != null ? ` · ring ${ring}` : '');
    const kind = document.createElement('div');
    kind.className = 'k';
    kind.textContent = layer.group === 'model' ? 'From the model' : 'Illustrative (not in the model)';
    const note = document.createElement('div');
    note.textContent = layer.note;
    this.tip.append(name, kind, note);
    if (ring != null) { const pick = document.createElement('div'); pick.className = 'k'; pick.textContent = 'Click to select this ring.'; this.tip.appendChild(pick); }
    this.tip.hidden = false;
    const w = this.tip.offsetWidth;
    const h = this.tip.offsetHeight;
    this.tip.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, e.clientX + 14))}px`;
    this.tip.style.top = `${e.clientY + 18 + h > window.innerHeight ? Math.max(8, e.clientY - h - 12) : e.clientY + 18}px`;
  }

  download() {
    const shown = this.layout.layers.filter((l) => l.shown);
    const status = this.root.querySelector('.layout-saved');
    if (!shown.length) { status.textContent = 'Switch on at least one layer first.'; return; }
    const bytes = writeGds(shown, { cell: this.layout.cell });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }));
    link.download = 'microring-bank-layout.gds';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    const extra = shown.some((l) => l.group !== 'model');
    status.textContent = `Saved microring-bank-layout.gds with the layers that are switched on${extra ? ', including illustrative ones (layer numbers 101 and up)' : ' (model layers only)'}.`;
  }
}
