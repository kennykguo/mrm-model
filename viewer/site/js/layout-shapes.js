// The chip layout as plain polygons, built from meta.json's geometry. No page access here, so node can test it
// (viewer/scripts/check-layout.mjs) and both the Chip layout view (js/layout.js) and the GDSII writer (js/gds.js)
// use the same shapes. Units: micrometres, x along the bus, y across it, ring 0 at the origin.
//
// Two groups of layers:
//   model         shapes whose position and size come from meta.json (the simulation's own numbers)
//   illustrative  how such a chip connects to the outside; drawn for orientation, not part of the simulation
//
// A shape is { polygons, loops, ring }:
//   polygons  simple closed outlines without holes (what the GDSII file stores; a ring shape is two half rings)
//   loops     the outlines to draw on screen (a ring shape is an outer and an inner circle, filled between them)
//   ring      the ring number the shape belongs to, or null

export const CIRCLE_POINTS = 180;   // points per full circle: the flat sides are within 1.1 nm of a 7 µm circle

// Sizes of the illustrative connections. They are chosen for a readable picture except where a standard is named.
export const ILLUSTRATIVE_UM = {
  taperLength: 50,          // length of the taper between the fibre end and the bus
  taperTipWidth: 0.15,      // width of the taper at the chip edge
  fibreDiameter: 125,       // outer glass diameter of a standard single-mode fibre
  fibreCoreDiameter: 9,     // light-carrying centre of a standard single-mode fibre (about 9 µm)
  grooveLength: 150,        // length of the groove drawn on the chip
  grooveWidth: 130,         // width of the groove at the chip surface
  fibreOverhang: 60,        // length of fibre drawn beyond the chip edge
  chipMargin: 20,           // chip edge beyond the bond pads
  padSize: 40,              // bond pad side
  padOffset: 90,            // ring centre to the near edge of its bond pads
  wireWidth: 2,             // heater wire width
  wireOffset: 14,           // ring centre to the heater wires that run to the pads
  photodiodeWidth: 3,       // photodiode body across the drop waveguide
  photodiodeLength: 8,      // photodiode body along the drop waveguide
};

const circle = (cx, cy, r, n = CIRCLE_POINTS) =>
  Array.from({ length: n }, (_, i) => [cx + r * Math.cos((2 * Math.PI * i) / n), cy + r * Math.sin((2 * Math.PI * i) / n)]);

const disc = (cx, cy, r, ring = null) => {
  const loop = circle(cx, cy, r);
  return { polygons: [loop], loops: [loop], ring };
};

// A flat ring between two radii. The file format has no holes, so it is stored as an upper and a lower half.
const annulus = (cx, cy, inner, outer, ring = null) => {
  const half = CIRCLE_POINTS / 2;
  const arc = (r, from, to) => {
    const out = [];
    const step = from < to ? 1 : -1;
    for (let i = from; i !== to + step; i += step) out.push([cx + r * Math.cos((Math.PI * i) / half), cy + r * Math.sin((Math.PI * i) / half)]);
    return out;
  };
  return {
    polygons: [[...arc(outer, 0, half), ...arc(inner, half, 0)], [...arc(outer, half, 2 * half), ...arc(inner, 2 * half, half)]],
    loops: [circle(cx, cy, outer), circle(cx, cy, inner)],
    ring,
  };
};

const box = (x0, y0, x1, y1, ring = null) => {
  const loop = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  return { polygons: [loop], loops: [loop], ring };
};

const polygon = (loop, ring = null) => ({ polygons: [loop], loops: [loop], ring });

// The outline of a line of the given width along a centre line, with square corners.
export function pathOutline(points, width) {
  const h = width / 2;
  const unit = (a, b) => { const d = Math.hypot(b[0] - a[0], b[1] - a[1]); return [(b[0] - a[0]) / d, (b[1] - a[1]) / d]; };
  const left = [];
  const right = [];
  points.forEach((p, i) => {
    const before = i > 0 ? unit(points[i - 1], p) : unit(p, points[i + 1]);
    const after = i < points.length - 1 ? unit(p, points[i + 1]) : before;
    // the corner point lies along the sum of the two side normals, further out the sharper the corner
    const nx = -(before[1] + after[1]);
    const ny = before[0] + after[0];
    const scale = h / (1 + before[0] * after[0] + before[1] * after[1]);
    left.push([p[0] + nx * scale, p[1] + ny * scale]);
    right.push([p[0] - nx * scale, p[1] - ny * scale]);
  });
  return [...left, ...right.reverse()];
}

const line = (points, width, ring = null) => polygon(pathOutline(points, width), ring);

const fmt = (v, digits = 2) => String(Number(v.toFixed(digits)));

// the data's one-word source labels, in plain words for the notes
function sourceWords(tag) {
  return {
    assumed: 'assumed, not published',
    printed: 'taken from a published figure',
    derived: 'worked out from published figures',
  }[tag] || 'not labelled in the data';
}

export function buildLayout(geometry) {
  const g = geometry;
  const centres = g.ring_centers_um;
  const R = g.ring_radius_um;
  const w = g.rib_width_um;
  const prov = g.provenance || {};
  const sizes = g.site_sizes_um || {};
  const I = ILLUSTRATIVE_UM;
  const pitch = centres.length > 1 ? centres[1][0] - centres[0][0] : 0;
  const bus = g.bus_waveguide_um;
  const busY = bus[0][1];
  const gapNm = (d) => Math.round((Math.abs(d) - R - w) * 1000);
  const drops = g.drop_waveguides_um || [];
  const busGap = gapNm(busY - centres[0][1]);
  const dropGap = drops.length ? gapNm(drops[0][0][1] - centres[0][1]) : null;
  const heaterRings = g.heater_structure ? g.heater_structure.rects.map((q) => [q.r_inner_um, q.r_outer_um])
    : [[g.heater_annulus_um.inner, g.heater_annulus_um.outer]];
  const routing = 'Drawn, not modelled: the simulation has no waveguide routing.';
  const sitesAssumed = `Position ${sourceWords(prov['layout.sites'])}.`;
  const layers = [];
  // the illustrative layers start hidden, so the first picture and the default download hold only the model.
  const add = (layer) => layers.push({ shown: layer.group === 'model', ...layer });

  // ---- from the model
  add({
    id: 'ring', group: 'model', name: 'Ring waveguides', gds: 1, colour: '#00e5ff', fill: 'solid',
    note: `Eight silicon rings, radius ${fmt(R, 3)} µm (${sourceWords(prov['ring.geometry.radius_um'])}), waveguide width ${fmt(w)} µm (${sourceWords(prov['ring.geometry.width_nm'])}), spaced ${fmt(pitch)} µm apart (${sourceWords(prov['layout.ring_pitch_um'])}).`,
    shapes: centres.map(([x, y], r) => annulus(x, y, R - w / 2, R + w / 2, r)),
  });
  add({
    id: 'bus', group: 'model', name: 'Bus waveguide', gds: 2, colour: '#3d8bff', fill: 'solid',
    note: `${routing} The straight waveguide that carries the light past every ring, ${fmt(w)} µm wide, ${busGap} nm from each ring. Light enters at the left and passes ring 0 first.`,
    shapes: [line(bus, w)],
  });
  add({
    id: 'drop', group: 'model', name: 'Drop waveguides', gds: 3, colour: '#00ff66', fill: 'solid',
    note: `${routing} A short waveguide on the far side of each ring takes a small share of the light to that ring’s monitor photodiode. ${fmt(w)} µm wide${dropGap == null ? '' : `, ${dropGap} nm from the ring`}.`,
    shapes: drops.map((points, r) => line(points, w, r)),
  });
  add({
    id: 'heater', group: 'model', name: 'Ring heaters', gds: 11, colour: '#ff8000', fill: 'cross',
    note: `A heater inside each ring: a band from ${heaterRings.map(([a, b]) => `${fmt(a)} to ${fmt(b)} µm`).join(' and ')} out from the ring centre. Type and position are assumed (not published). The simulation treats each heater as a single point of heat at the ring centre.`,
    shapes: centres.flatMap(([x, y], r) => heaterRings.map(([a, b]) => annulus(x, y, a, b, r))),
  });
  add({
    id: 'monitor', group: 'model', name: 'Monitor photodiode sites', gds: 20, colour: '#00c8a0', fill: 'dots',
    note: `Where each ring’s monitor photodiode sits, drawn as a disc of radius ${fmt(sizes.monitor_pd_radius)} µm. ${sitesAssumed} The disc size is assumed; the simulation uses a point.`,
    shapes: (g.monitor_pd_um || []).map(([x, y], r) => disc(x, y, sizes.monitor_pd_radius, r)),
  });
  add({
    id: 'driver', group: 'model', name: 'Driver sites', gds: 30, colour: '#ff40ff', fill: 'forward',
    note: `Where the heat of each ring’s drive electronics is placed, drawn as a disc of radius ${fmt(sizes.driver_radius)} µm. ${sitesAssumed} The disc size is assumed; the simulation uses a point.`,
    shapes: (g.driver_um || []).map(([x, y], r) => disc(x, y, sizes.driver_radius, r)),
  });
  const sites = g.aggressor_sites_um || {};
  if (sites.aggressor) add({
    id: 'nearby', group: 'model', name: 'Nearby heater', gds: 40, colour: '#ff3030', fill: 'back',
    note: `The separate heater that disturbs the rings in the nearby-heater experiments, drawn as a disc of radius ${fmt(sizes.aggressor_radius)} µm. ${sitesAssumed} It shares its centre with ring 0’s driver site. The simulation uses a point.`,
    shapes: [disc(sites.aggressor[0], sites.aggressor[1], sizes.aggressor_radius)],
  });
  if (sites.aggressor_pd_adjacent) add({
    id: 'nearby2', group: 'model', name: 'Nearby heater, stress-test position', gds: 41, colour: '#ff3030', fill: 'dots', shown: false,
    note: `A second position for the nearby heater, beside ring 0’s monitor photodiode. Used only in stress tests. ${sitesAssumed}`,
    shapes: [disc(sites.aggressor_pd_adjacent[0], sites.aggressor_pd_adjacent[1], sizes.aggressor_radius)],
  });

  // ---- illustrative connections (not in the model)
  const xs = centres.map((c) => c[0]);
  const ys = centres.map((c) => c[1]);
  const facet = [bus[0][0] - I.taperLength, bus[bus.length - 1][0] + I.taperLength];   // where each fibre end sits
  const edge = [facet[0] - I.grooveLength, facet[1] + I.grooveLength];
  const padNear = Math.max(...ys) + I.padOffset;
  const padFar = Math.min(...ys) - I.padOffset;
  const top = padNear + I.padSize + I.chipMargin;
  const bottom = padFar - I.padSize - I.chipMargin;
  const gh = I.grooveWidth / 2;
  const picture = 'Illustrative, not in the model.';
  add({
    id: 'chip', group: 'illustrative', name: 'Chip edge', gds: 101, colour: '#b4bac4', fill: 'none',
    note: `${picture} An outline to show where the chip ends and the fibre grooves cut in. The real chip is larger and its outline is not published.`,
    shapes: [polygon([[edge[0], bottom], [edge[1], bottom], [edge[1], busY - gh], [facet[1], busY - gh], [facet[1], busY + gh],
      [edge[1], busY + gh], [edge[1], top], [edge[0], top], [edge[0], busY + gh], [facet[0], busY + gh], [facet[0], busY - gh], [edge[0], busY - gh]])],
  });
  add({
    id: 'groove', group: 'illustrative', name: 'Fibre grooves', gds: 102, colour: '#8f7cff', fill: 'forward',
    note: `${picture} A groove etched into the chip at each end of the bus holds an optical fibre in line with the waveguide. The published platform uses V-shaped grooves; the size here is chosen for the picture.`,
    shapes: [box(edge[0], busY - gh, facet[0], busY + gh), box(facet[1], busY - gh, edge[1], busY + gh)],
  });
  const fh = I.fibreDiameter / 2;
  add({
    id: 'fibre', group: 'illustrative', name: 'Optical fibres', gds: 103, colour: '#e8e8e8', fill: 'dots',
    note: `${picture} A standard single-mode fibre is ${I.fibreDiameter} µm of glass across, far larger than a ring. The left fibre brings the laser light in; the right fibre carries the modulated light out.`,
    shapes: [box(edge[0] - I.fibreOverhang, busY - fh, facet[0], busY + fh), box(facet[1], busY - fh, edge[1] + I.fibreOverhang, busY + fh)],
  });
  const ch = I.fibreCoreDiameter / 2;
  add({
    id: 'core', group: 'illustrative', name: 'Fibre cores', gds: 104, colour: '#ffe000', fill: 'solid',
    note: `${picture} The light travels in the centre of the fibre, about ${I.fibreCoreDiameter} µm across. That is still about ${Math.round(I.fibreCoreDiameter / w)} times wider than the ${fmt(w)} µm waveguide, which is why a taper is needed.`,
    shapes: [box(edge[0] - I.fibreOverhang, busY - ch, facet[0], busY + ch), box(facet[1], busY - ch, edge[1] + I.fibreOverhang, busY + ch)],
  });
  const tip = I.taperTipWidth / 2;
  add({
    id: 'taper', group: 'illustrative', name: 'Tapers (spot-size converters)', gds: 105, colour: '#7dff3a', fill: 'solid',
    note: `${picture} Between each fibre end and the bus, the waveguide is a fine tip (${fmt(I.taperTipWidth)} µm) at the chip edge and widens inward to the ${fmt(w)} µm bus. At the tip the light spreads out to match the fibre; as the guide widens the light is pulled in. The published platform uses a silicon-nitride spot-size converter; this simple taper and its ${I.taperLength} µm length are chosen for the picture.`,
    shapes: [
      polygon([[facet[0], busY - tip], [bus[0][0], busY - w / 2], [bus[0][0], busY + w / 2], [facet[0], busY + tip]]),
      polygon([[facet[1], busY + tip], [bus[bus.length - 1][0], busY + w / 2], [bus[bus.length - 1][0], busY - w / 2], [facet[1], busY - tip]]),
    ],
  });
  const monitors = g.monitor_pd_um || [];
  add({
    id: 'photodiode', group: 'illustrative', name: 'Monitor photodiode bodies', gds: 110, colour: '#00c8a0', fill: 'cross',
    note: `${picture} A germanium photodiode at the end of each drop waveguide turns the dropped light into the current the controller reads. The published platform has germanium photodiodes on the drop side; the ${I.photodiodeWidth} × ${I.photodiodeLength} µm body here is chosen for the picture.`,
    shapes: monitors.map(([x, y], r) => box(x - I.photodiodeWidth / 2, y - I.photodiodeLength / 2, x + I.photodiodeWidth / 2, y + I.photodiodeLength / 2, r)),
  });
  const contact = (heaterRings[0][0] + heaterRings[0][1]) / 2;   // the middle of the heater band
  add({
    id: 'wire', group: 'illustrative', name: 'Heater wiring', gds: 120, colour: '#ffc400', fill: 'back',
    note: `${picture} Two metal wires per ring carry the heater current: one from each side of the heater out to a bond pad. They run in the metal layers above the silicon, so they may cross a waveguide. The routes are chosen for the picture; the real wiring is not published.`,
    shapes: centres.flatMap(([x, y], r) => [
      line([[x - contact, y], [x - I.wireOffset, y], [x - I.wireOffset, padNear + 1]], I.wireWidth, r),
      line([[x + contact, y], [x + I.wireOffset, y], [x + I.wireOffset, padFar - 1]], I.wireWidth, r),
    ]),
  });
  const ph = I.padSize / 2;
  add({
    id: 'pad', group: 'illustrative', name: 'Bond pads', gds: 121, colour: '#ffc400', fill: 'cross',
    note: `${picture} Metal squares (${I.padSize} µm) where the heater wires leave the chip, two per ring. Size and position are chosen for the picture.`,
    shapes: centres.flatMap(([x], r) => [box(x - ph, padNear, x + ph, padNear + I.padSize, r), box(x - ph, padFar - I.padSize, x + ph, padFar, r)]),
  });

  const bounds = (list) => {
    const b = [Infinity, Infinity, -Infinity, -Infinity];
    for (const layer of list) for (const shape of layer.shapes) for (const loop of shape.loops) for (const [x, y] of loop) {
      b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y);
    }
    return b;
  };
  return {
    cell: 'MICRORING_BANK',
    layers,
    rings: centres.map(([x, y], r) => ({ ring: r, x, y, radius: R + w / 2 })),
    bounds,
    places: {
      // a view box [x0, y0, x1, y1] for each zoom button
      ringBox: (r) => [centres[r][0] - 3 * R, centres[r][1] - 3 * R, centres[r][0] + 3 * R, centres[r][1] + 3 * R],
      rings: [Math.min(...xs) - 3 * R, Math.min(...ys) - 6 * R, Math.max(...xs) + 3 * R, Math.max(...ys) + 6 * R],
      coupler: [edge[0] - I.fibreOverhang, busY - I.fibreDiameter * 0.75, bus[0][0] + 20, busY + I.fibreDiameter * 0.75],
    },
    labels: [
      { text: 'light in', x: edge[0] - I.fibreOverhang / 2, y: busY + fh, group: 'illustrative', layer: 'fibre' },
      { text: 'light out', x: edge[1] + I.fibreOverhang / 2, y: busY + fh, group: 'illustrative', layer: 'fibre' },
    ],
  };
}
