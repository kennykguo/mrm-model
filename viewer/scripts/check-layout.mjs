// Check the Chip layout shapes and the GDSII writer without a browser: node viewer/scripts/check-layout.mjs [out.gds]
// It builds the layout from site/data/meta.json, writes the GDSII bytes, reads them back with a small parser and
// checks: the file header and units (1 nm grid, coordinates in µm), one top cell, one layer number per layer,
// eight rings with the radius and spacing of meta.json, true waveguide widths, and a taper that is a fine tip at
// the chip edge and widens inward to the bus. With a path argument it also saves the file (to open in KLayout).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildLayout, pathOutline, CIRCLE_POINTS, ILLUSTRATIVE_UM } from '../site/js/layout-shapes.js';
import { writeGds, gdsReal } from '../site/js/gds.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../site');
const geometry = JSON.parse(fs.readFileSync(path.join(root, 'data/meta.json'), 'utf8')).geometry;
const layout = buildLayout(geometry);
const close = (a, b, tolerance, what) => assert(Math.abs(a - b) <= tolerance, `${what}: ${a} is not ${b}`);
const layer = (id) => layout.layers.find((l) => l.id === id);
const R = geometry.ring_radius_um;
const w = geometry.rib_width_um;

// ---- the shapes
assert.deepEqual([...new Set(layout.layers.map((l) => l.group))], ['model', 'illustrative']);
assert.equal(new Set(layout.layers.map((l) => l.gds)).size, layout.layers.length, 'every layer needs its own GDSII number');
assert.equal(new Set(layout.layers.map((l) => l.id)).size, layout.layers.length);
for (const l of layout.layers) {
  assert(l.name && l.note && l.shapes.length, `layer ${l.id} needs a name, a note and shapes`);
  assert.equal(l.group === 'model', l.gds < 100, 'illustrative layers use numbers from 101');
  if (l.group !== 'model') assert(l.note.startsWith('Illustrative, not in the model.'), `${l.id} must say it is illustrative`);
  assert(!/aggressor|\bPD\b|r_ref|\bA1\b/.test(l.name + l.note), `${l.id} uses a cryptic name`);
}
assert.equal(layer('ring').shapes.length, 8);
assert.equal(layout.rings.length, 8);
layer('ring').shapes.forEach((shape, r) => {
  const [cx, cy] = geometry.ring_centers_um[r];
  const radii = shape.loops.map((loop) => loop.map(([x, y]) => Math.hypot(x - cx, y - cy)));
  radii[0].forEach((v) => close(v, R + w / 2, 1e-9, 'outer ring radius'));
  radii[1].forEach((v) => close(v, R - w / 2, 1e-9, 'inner ring radius'));
  assert.equal(shape.ring, r);
  assert.equal(shape.loops[0].length, CIRCLE_POINTS);
});
assert.deepEqual(pathOutline([[0, 0], [10, 0], [10, 10]], 2), [[0, 1], [9, 1], [9, 10], [11, 10], [11, -1], [0, -1]]);
const bus = layer('bus').shapes[0].polygons[0];
close(Math.max(...bus.map((p) => p[1])) - Math.min(...bus.map((p) => p[1])), w, 1e-9, 'bus width');
assert.match(layer('bus').note, /^Drawn, not modelled/);
assert.match(layer('drop').note, /^Drawn, not modelled/);
assert.match(layer('ring').note, /assumed/);
// the taper: a fine tip at the chip edge (the end away from the bus), the bus width where it meets the bus
const [left] = layer('taper').shapes;
const busStart = geometry.bus_waveguide_um[0][0];
const widthAt = (x) => { const ys = left.polygons[0].filter((p) => Math.abs(p[0] - x) < 1e-9).map((p) => p[1]); return Math.max(...ys) - Math.min(...ys); };
close(widthAt(busStart), w, 1e-9, 'taper width at the bus');
close(widthAt(busStart - ILLUSTRATIVE_UM.taperLength), ILLUSTRATIVE_UM.taperTipWidth, 1e-9, 'taper width at the chip edge');
assert(ILLUSTRATIVE_UM.taperTipWidth < w);
// the taper tip, the fibre end and the end of the groove meet at the same place
const grooveEnd = Math.max(...layer('groove').shapes[0].polygons[0].map((p) => p[0]));
const fibreEnd = Math.max(...layer('fibre').shapes[0].polygons[0].map((p) => p[0]));
close(grooveEnd, busStart - ILLUSTRATIVE_UM.taperLength, 1e-9, 'groove end');
close(fibreEnd, grooveEnd, 1e-9, 'fibre end');

// ---- the file
assert.deepEqual([...gdsReal(1e-3)].slice(0, 7), [0x3e, 0x41, 0x89, 0x37, 0x4b, 0xc6, 0xa7]);   // the well-known bytes of 0.001
assert.deepEqual([...gdsReal(-1)], [0xc1, 0x10, 0, 0, 0, 0, 0, 0]);
const bytes = writeGds(layout.layers, { cell: layout.cell, date: new Date(2026, 0, 1) });
const view = new DataView(bytes.buffer);
const real = (at) => {
  let mantissa = 0;
  for (let i = 7; i >= 1; i--) mantissa = (mantissa + bytes[at + i]) / 256;
  return (bytes[at] & 0x80 ? -1 : 1) * mantissa * 16 ** ((bytes[at] & 0x7f) - 64);
};
const records = [];
for (let at = 0; at < bytes.length;) {
  const length = view.getUint16(at);
  assert(length >= 4 && length % 2 === 0, 'record length');
  records.push({ type: bytes[at + 2], at: at + 4, length: length - 4 });
  at += length;
}
const types = records.map((r) => r.type);
assert.deepEqual(types.slice(0, 6), [0x00, 0x01, 0x02, 0x03, 0x05, 0x06]);   // header, library, name, units, cell, name
assert.deepEqual(types.slice(-2), [0x07, 0x04]);                              // end of cell, end of library
assert.equal(view.getInt16(records[0].at), 600);
close(real(records[3].at), 1e-3, 1e-18, 'user units per database unit');
close(real(records[3].at + 8), 1e-9, 1e-24, 'database unit in metres');
assert.equal(types.filter((t) => t === 0x05).length, 1, 'one cell');
assert.equal(String.fromCharCode(...bytes.slice(records[5].at, records[5].at + records[5].length)).replace(/\0+$/, ''), layout.cell);
const found = new Map();   // layer number -> polygons in nm
let current = null;
for (const r of records) {
  if (r.type === 0x0d) current = view.getInt16(r.at);
  if (r.type === 0x10) {
    const points = [];
    for (let i = 0; i < r.length; i += 8) points.push([view.getInt32(r.at + i), view.getInt32(r.at + i + 4)]);
    assert.deepEqual(points[0], points[points.length - 1], 'a polygon must close');
    assert(points.length <= 200, 'keep polygons small enough for every reader');
    found.set(current, [...(found.get(current) || []), points]);
  }
}
assert.deepEqual([...found.keys()].sort((a, b) => a - b), layout.layers.map((l) => l.gds).sort((a, b) => a - b));
const ringPolygons = found.get(layer('ring').gds);
assert.equal(ringPolygons.length, 16, 'eight rings, each an upper and a lower half');
const centresNm = [];
for (let r = 0; r < 8; r++) {
  const points = ringPolygons.slice(2 * r, 2 * r + 2).flat();
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  centresNm.push((Math.min(...xs) + Math.max(...xs)) / 2);
  close((Math.max(...xs) - Math.min(...xs)) / 2, (R + w / 2) * 1000, 1, 'ring outer radius in the file (nm)');
  close((Math.max(...ys) - Math.min(...ys)) / 2, (R + w / 2) * 1000, 1, 'ring outer radius in the file (nm)');
}
geometry.distances.ring_pitch_um.forEach((pitch, i) => close(centresNm[i + 1] - centresNm[i], pitch * 1000, 1, 'ring spacing in the file (nm)'));
const modelOnly = writeGds(layout.layers.filter((l) => l.group === 'model'), { cell: layout.cell });
assert(modelOnly.length < bytes.length);

if (process.argv[2]) fs.writeFileSync(process.argv[2], bytes);
console.log(`PASS: chip layout shapes match meta.json (8 rings, radius ${R} µm, spacing ${geometry.distances.ring_pitch_um[0]} µm, waveguide ${w} µm), the taper narrows toward the chip edge, and the GDSII file has a valid header, 1 nm / 1 µm units, one cell and one layer number per layer.`);
