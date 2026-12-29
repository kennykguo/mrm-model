// Colour scales shared by the 3-D view and the 2-D plots (one lookup table, so a colour means the same
// number everywhere). Temperature: blue (no change) to red (hot), see HeatScale. Lock error and detuning:
// coolwarm (two hues, grey middle). Other recorded readings: inferno.

import { INFERNO, COOLWARM } from './colormaps.js';

const hexToRgb = (h) => [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
const srgbToLinear = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));

// Temperature colours, cold to hot: blue, light blue, green, yellow, orange, red.
const HEAT_STOPS = [[38, 70, 200], [40, 150, 230], [60, 190, 150], [150, 205, 70], [245, 200, 50], [240, 120, 40], [215, 40, 40]];
const HEAT = Array.from({ length: 256 }, (_, n) => {
  const x = (n / 255) * (HEAT_STOPS.length - 1);
  const i = Math.min(Math.floor(x), HEAT_STOPS.length - 2);
  return HEAT_STOPS[i].map((low, c) => Math.round(low + (HEAT_STOPS[i + 1][c] - low) * (x - i)));
});

// In the 3-D view the temperature colour is laid over the parts a little see-through, so their shape stays visible.
export const HEAT_OPACITY = 0.6;
export const DIE_SURFACE_RGB = [196, 200, 206];   // the plain chip surface under the temperature colour
export const overSurface = (rgb, under = DIE_SURFACE_RGB) => rgb.map((v, c) => Math.round(under[c] + (v - under[c]) * HEAT_OPACITY));

// Material colours of the parts in the 3-D view. All silicon is one grey.
export const MATERIAL_HEX = {
  silicon: '#79818c',       // base, thin silicon layer, waveguides, rings
  heater: '#d2a57a',        // doped-silicon heater, drawn a warm grey so it can be told from the ring
  germanium: '#a9a59d',     // monitor photodiode
  copper: '#f58a36',        // heater wiring
  aluminium: '#e3e7ec',     // bond pads
  via: '#5d636c',           // metal plugs between levels
  glass: '#dfeef5',         // glass (oxide) block and fibres; drawn clear
};
const LUTS = {};
for (const [name, table] of Object.entries({ inferno: INFERNO, coolwarm: COOLWARM, heat: HEAT })) {
  const rgb = table.map((entry) => (typeof entry === 'string' ? hexToRgb(entry) : entry));
  LUTS[name] = { rgb, lin: rgb.map((c) => c.map((v) => srgbToLinear(v / 255))) };
}

export class Scale {
  // lut: 'inferno' | 'coolwarm'; [lo, hi] the fixed range; values outside are clamped (the legend says so)
  constructor(lut, lo, hi, unit, label) {
    this.lut = LUTS[lut];
    this.lutName = lut;
    this.lo = lo;
    this.hi = hi;
    this.unit = unit;
    this.label = label;
  }

  frac(v) {
    if (v == null || !Number.isFinite(v)) return 0;
    const t = (v - this.lo) / (this.hi - this.lo);
    return t < 0 ? 0 : t > 1 ? 1 : t;
  }

  index(v) { return Math.round(this.frac(v) * 255); }
  rgb(v) { return this.lut.rgb[this.index(v)]; }
  lin(v) { return this.lut.lin[this.index(v)]; }

  css(v) {
    const [r, g, b] = this.rgb(v);
    return `rgb(${r},${g},${b})`;
  }

  // Plotly colorscale over [lo, hi]
  plotly(n = 33) {
    const out = [];
    for (let i = 0; i < n; i++) {
      const t = i / (n - 1);
      const [r, g, b] = this.lut.rgb[Math.round(t * 255)];
      out.push([t, `rgb(${r},${g},${b})`]);
    }
    return out;
  }

  // CSS gradient for the HTML legends; seeThrough: as drawn over the chip surface in the 3-D view
  gradient(n = 17, seeThrough = false) {
    const stops = [];
    for (let i = 0; i < n; i++) {
      const t = i / (n - 1);
      const at = this.lut.rgb[Math.round(t * 255)];
      const [r, g, b] = seeThrough ? overSurface(at) : at;
      stops.push(`rgb(${r},${g},${b}) ${(t * 100).toFixed(1)}%`);
    }
    return `linear-gradient(to right, ${stops.join(', ')})`;
  }
}

// Temperature scale: the colour follows the rise above the coldest die base temperature of the run.
// A plain linear scale would hide a rise of a degree next to a 100-degree heater, so the colour position is
// log(1 + rise / KNEE) / log(1 + top / KNEE): no rise is exactly the cold end, the first degrees get a wide
// share of the colours, and a rise at or above the top is clipped to the hot end.
const KNEE_K = 2;
export class HeatScale extends Scale {
  constructor(baseC, topRise, label) {
    super('heat', baseC, baseC + topRise, '°C', label);
    this.topRise = topRise;
  }

  fracOfRise(rise) {
    if (rise == null || !Number.isFinite(rise) || rise <= 0) return 0;
    return Math.min(1, Math.log1p(rise / KNEE_K) / Math.log1p(this.topRise / KNEE_K));
  }

  frac(v) { return v == null ? 0 : this.fracOfRise(v - this.lo); }

  // reference points for the legends: [position 0..1, label]
  ticks() {
    const inner = [1, 10, 50].filter((rise) => this.fracOfRise(rise) < 0.9);
    return [[0, 'no change'], ...inner.map((rise) => [this.fracOfRise(rise), `+${rise} °C`]), [1, `+${this.topRise} °C or more`]];
  }
}

// Linear mix of two sRGB colours (hex strings), for the bus-light brightness.
export function mixHex(a, b, t) {
  const A = hexToRgb(a.replace('#', ''));
  const B = hexToRgb(b.replace('#', ''));
  const c = A.map((v, i) => Math.round(v + (B[i] - v) * Math.max(0, Math.min(1, t))));
  return c;
}

// "Nice" upper bound: 1, 2, 2.5, 5 x 10^n at or above v.
export function niceUp(v) {
  if (!(v > 0)) return 1;
  const e = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * e >= v * (1 - 1e-9)) return m * e;
  return 10 * e;
}
