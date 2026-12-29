// The 3-D view: the chip as a physical device. The bus, the 8 rings, heaters, drop waveguides, monitor photodiode
// sites, driver sites and the nearby heater site come from meta.json's geometry. With "Connections and package"
// on, the view adds how such a chip is built and connected: a silicon base, a clear glass (oxide) block over the
// device layer, a fibre in a groove at each end of the bus, the tapers, the heater wiring, vias and bond pads, and
// the photodiode bodies. Those shapes are the ones the Chip layout view draws (layout-shapes.js), given a height
// here. They are illustrative: not in the simulation and not the real layout.
// Every part is drawn in the colour of its material. With the heat overlay on, each part that has a temperature
// (ring, heater, photodiode, chip surface) also carries that temperature's colour, a little see-through, in its
// own shape: the parts take the engine's own temperature of that part, the surfaces take the saved map.
// Meshes are built once from meta.json; a frame change only writes colours, heights and the map textures.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { K0 } from './data.js';
import { token } from './theme.js';
import { mixHex, overSurface, HEAT_OPACITY, MATERIAL_HEX } from './scales.js';
import { buildLayout, pathOutline, ILLUSTRATIVE_UM } from './layout-shapes.js';

export const WG_DRAW_UM = 1.2;   // drawn waveguide width; the rib is 0.4 um (drawn 3x so it shows at full view)
export const COL_MAX_UM = 30;    // heater-power gauge height at the top of its scale
const FIELD_DEPTH = 40;          // the height field spans this depth below the chip surface
const PD_SIZE = 6;               // fallback PD marker diameter (meta.geometry.site_sizes_um gives the extraction's radius)

// Drawn heights, um, bottom to top. Nothing vertical is to scale: the real layers are far thinner than drawn and
// the real silicon base is far thicker.
export const DRAWN_HEIGHT_UM = {
  base: [-26, -3],          // silicon base
  glass: [-3, 10],          // glass (oxide) below, around and above the device layer
  thinSilicon: [0, 0.3],    // thin silicon layer that joins each heater to its ring
  waveguide: [0, 0.9],      // ring, bus, drop waveguides and tapers
  heater: [0, 0.6],
  photodiodeSite: [0, 0.4],
  photodiode: [0, 1.5],
  via1: [0.6, 4],           // heater up to the wiring
  wire: [4, 5.2],           // first metal level: heater wiring
  via2: [5.2, 6.8],         // wiring up to the bond pad
  pad: [6.8, 10.1],         // top metal level: bond pads, open at the glass surface
};
// The fibre and its groove as drawn here. A real single-mode fibre is 125 um across, wider than the whole row of
// devices is deep; drawn at that size it hides the chip. So the 3-D view draws it far thinner and says so.
// (The Chip layout view keeps the true 125 um.)
export const DRAWN_FIBRE_UM = {
  diameter: 26,
  coreDiameter: 5,
  grooveWidth: 30,
  grooveLength: 60,     // chip edge to the fibre end
  length: 500,          // runs out of the default view
};
const FLOOR_UM = DRAWN_HEIGHT_UM.glass[0];   // the silicon surface under the glass, where the temperature map lies

const hex = (name) => new THREE.Color(MATERIAL_HEX[name]);
const made = (name, metalness, roughness, extra = {}) =>
  new THREE.MeshStandardMaterial({ color: hex(name), metalness, roughness, envMapIntensity: 0.9, ...extra });

const extent = (loop) => {
  const xs = loop.map((p) => p[0]);
  const ys = loop.map((p) => p[1]);
  return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
};

export class Scene3D {
  constructor(host, meta, { onPick, onHover }) {
    this.host = host;
    this.meta = meta;
    this.onPick = onPick;
    this.onHover = onHover;
    const tg = meta.thermal_grid;
    this.x0 = tg.x_um[0];
    this.x1 = tg.x_um[1];
    this.y0 = tg.y_um[0];
    this.y1 = tg.y_um[1];
    this.nx = tg.nx;
    this.ny = tg.ny;
    this.cx = (this.x0 + this.x1) / 2;
    this.cy = (this.y0 + this.y1) / 2;
    this.S = null;
    this.key = -1;
    this.frame = 0;
    this.ring = 0;
    this.colorMode = 'temp';
    this.mapMode = 'flat';
    this.heat = true;        // the heat overlay; off shows the plain device
    this.pkg = false;        // connections and package (illustrative); the page switches it on
    this.recorded = false;   // true while a saved run paints one reading per ring instead
    this.dirty = true;
    this.pickables = [];
    this.view = 'reset';
    this.far = false;
    this.close = false;

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.domElement.className = 'gl3d';
    host.appendChild(this.renderer.domElement);
    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = 'labels3d';
    host.appendChild(this.labels.domElement);

    this.scene = new THREE.Scene();
    // a soft room light, so the materials read bright in both themes
    this.scene.environment = new THREE.PMREMGenerator(this.renderer).fromScene(new RoomEnvironment(), 0.03).texture;
    this.camera = new THREE.PerspectiveCamera(30, 2, 4, 9000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 25;
    this.controls.maxDistance = 3200;
    this.controls.addEventListener('change', () => { this.dirty = true; });
    this.controls.addEventListener('start', () => { this.userMoved = true; });

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xc8ccd4, 1.7));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-500, 900, 600);
    this.scene.add(sun);

    this.build();
    this.setPackage(false);
    this.setTheme();

    this.raycaster = new THREE.Raycaster();
    this.pointer = null;
    const el = this.renderer.domElement;
    el.addEventListener('pointermove', (e) => { this.pointer = e; });
    el.addEventListener('pointerleave', () => { this.pointer = null; this.onHover(null); });
    el.addEventListener('pointerdown', (e) => { this.down = [e.clientX, e.clientY]; });
    el.addEventListener('pointerup', (e) => {
      if (!this.down) return;
      const moved = Math.hypot(e.clientX - this.down[0], e.clientY - this.down[1]);
      this.down = null;
      if (moved > 4) return;
      const hit = this.pick(e);
      if (hit && ['ring', 'heater', 'pd', 'driver'].includes(hit.kind)) this.onPick(hit.idx);
    });

    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    const loop = () => {
      requestAnimationFrame(loop);
      if (this.controls.update()) this.dirty = true;
      if (this.pointer) {
        const e = this.pointer;
        this.pointer = null;
        const hit = this.pick(e);
        this.onHover(hit ? { ...hit, clientX: e.clientX, clientY: e.clientY } : null);
      }
      if (this.dirty) {
        this.dirty = false;
        this.zoomLevel();
        this.renderer.render(this.scene, this.camera);
        this.labels.render(this.scene, this.camera);
      }
    };
    loop();
  }

  X(x) { return x - this.cx; }
  Z(y) { return -(y - this.cy); }

  label(text, x, y, h, cls = '') {
    const div = document.createElement('div');
    div.className = `label3d ${cls}`;
    div.textContent = text;
    const obj = new CSS2DObject(div);
    obj.position.set(this.X(x), h, this.Z(y));
    this.scene.add(obj);
    div.obj = obj;   // CSS2DRenderer drives display from obj.visible
    return div;
  }

  // A label that points at a part: a dot exactly on the part, a line up from it, and the text on a small panel.
  // cls: 'detail' shows only when zoomed in; 'package' belongs to the illustrative parts.
  pin(text, lift, cls = '') {
    const div = document.createElement('div');
    div.className = `pin3d ${cls}`;
    div.style.setProperty('--lift', `${lift}px`);
    for (const part of ['dot', 'stem']) div.appendChild(document.createElement('i')).className = part;
    div.appendChild(document.createElement('span')).textContent = text;
    const obj = new CSS2DObject(div);
    this.scene.add(obj);
    const pin = { obj, package: cls.includes('package'), place: (x, y, h) => { obj.position.set(this.X(x), h, this.Z(y)); return pin; } };
    this.pins.push(pin);
    return pin;
  }

  flat(geo) { geo.rotateX(-Math.PI / 2); return geo; }

  // Flat outlines (chip coordinates, um) raised from z0 to z1, as one geometry in scene coordinates.
  extrude(loops, [z0, z1]) {
    const parts = loops.map((loop) => new THREE.ExtrudeGeometry(new THREE.Shape(loop.map(([x, y]) => new THREE.Vector2(x, y))),
      { depth: z1 - z0, bevelEnabled: false }));
    const geo = parts.length === 1 ? parts[0] : mergeGeometries(parts);
    geo.rotateX(-Math.PI / 2);
    geo.translate(-this.cx, z0, this.cy);
    return geo;
  }

  // A flat ring between two radii, centred on the origin, from z0 to z1.
  band(inner, outer, [z0, z1]) {
    const shape = new THREE.Shape().absarc(0, 0, outer, 0, Math.PI * 2, false);
    if (inner > 0) shape.holes.push(new THREE.Path().absarc(0, 0, inner, 0, Math.PI * 2, true));
    const geo = new THREE.ExtrudeGeometry(shape, { depth: z1 - z0, bevelEnabled: false, curveSegments: 40 });
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, z0, 0);
    return geo;
  }

  // Thin dark lines along the sharp edges of a part, so its form reads clearly.
  outline(mesh, parent = mesh.parent) {
    let edges = this.edgeCache.get(mesh.geometry);
    if (!edges) { edges = new THREE.EdgesGeometry(mesh.geometry, 30); this.edgeCache.set(mesh.geometry, edges); }
    const lines = new THREE.LineSegments(edges, this.edgeLook);
    lines.position.copy(mesh.position);
    lines.rotation.copy(mesh.rotation);
    parent.add(lines);
    return lines;
  }

  // The colour layer of one part: the part's own shape again, drawn just in front of it and a little see-through.
  skin(mesh, material) {
    const skin = new THREE.Mesh(mesh.geometry, material);
    skin.position.copy(mesh.position);
    skin.rotation.copy(mesh.rotation);
    skin.renderOrder = 2;
    mesh.parent.add(skin);
    return skin;
  }

  skinLook(side = THREE.FrontSide) {
    return new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: HEAT_OPACITY, depthWrite: false, side,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  }

  // The colour layer of a part that has no temperature of its own in the data: it takes the saved map's
  // temperature at each point of its shape. The geometry must be in scene coordinates.
  mapSkin(mesh) {
    const geo = mesh.geometry.clone();
    const spots = geo.getAttribute('position');
    const uv = new Float32Array(spots.count * 2);
    for (let n = 0; n < spots.count; n++) {
      uv[2 * n] = (spots.getX(n) + mesh.position.x + this.mapW / 2) / this.mapW;
      uv[2 * n + 1] = (this.mapH / 2 - spots.getZ(n) - mesh.position.z) / this.mapH;
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    const skin = new THREE.Mesh(geo, this.mapSkinLook);
    skin.position.copy(mesh.position);
    skin.renderOrder = 2;
    mesh.parent.add(skin);
    this.mapSkins.push(skin);
    return skin;
  }

  build() {
    const g = this.meta.geometry;
    const S = this.scene;
    const H = DRAWN_HEIGHT_UM;
    const dx = (this.x1 - this.x0) / (this.nx - 1);
    const dy = (this.y1 - this.y0) / (this.ny - 1);
    // the map plane is half a node wider on every side, so each texel centre sits on its grid node
    const W = this.x1 - this.x0 + dx;
    const Hy = this.y1 - this.y0 + dy;
    this.mapW = W;
    this.mapH = Hy;
    this.pins = [];
    this.mapSkins = [];
    this.edgeCache = new Map();
    this.edgeLook = new THREE.LineBasicMaterial({ color: 0x1d2026 });
    const silicon = made('silicon', 0.15, 0.55);
    this.layout = buildLayout(g);

    // without the package: a plain silicon slab the size of the temperature map
    this.slab = new THREE.Mesh(new THREE.BoxGeometry(W, 4, Hy), made('silicon', 0.15, 0.55));
    this.slab.position.set(0, -2, 0);
    S.add(this.slab);
    this.slabEdges = this.outline(this.slab);

    // temperature map on the silicon surface: the temperature colour laid over the plain surface colour.
    // A second copy of the colours, not yet laid over anything, feeds the see-through layer of the thin parts.
    const texture = (data) => {
      const tex = new THREE.DataTexture(data, this.nx, this.ny, THREE.RGBAFormat);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.magFilter = THREE.LinearFilter;
      tex.minFilter = THREE.LinearFilter;
      tex.needsUpdate = true;
      return tex;
    };
    this.texData = new Uint8Array(this.nx * this.ny * 4);
    this.tex = texture(this.texData);
    this.rawData = new Uint8Array(this.nx * this.ny * 4).fill(255);
    this.rawTex = texture(this.rawData);
    this.mapSkinLook = new THREE.MeshBasicMaterial({ map: this.rawTex, transparent: true, opacity: HEAT_OPACITY, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    this.mapMesh = new THREE.Mesh(this.flat(new THREE.PlaneGeometry(W, Hy)),
      new THREE.MeshBasicMaterial({ map: this.tex, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }));
    S.add(this.mapMesh);

    // a see-through lid at the chip surface (height-field mode without the package)
    this.lidMat = new THREE.MeshBasicMaterial({ color: 0xbfc4c8, transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide });
    this.lid = new THREE.Mesh(this.flat(new THREE.PlaneGeometry(W, Hy)), this.lidMat);
    S.add(this.lid);
    this.lid.add(new THREE.LineSegments(new THREE.EdgesGeometry(this.flat(new THREE.PlaneGeometry(W, Hy))), this.edgeLook));

    // height field: one vertex per grid node, depth = the same clipped colour fraction
    const n = this.nx * this.ny;
    this.fieldPos = new Float32Array(n * 3);
    this.fieldCol = new Float32Array(n * 3);
    for (let j = 0; j < this.ny; j++) {
      for (let i = 0; i < this.nx; i++) {
        const v = j * this.nx + i;
        this.fieldPos[3 * v] = this.X(this.x0 + i * dx);
        this.fieldPos[3 * v + 1] = -FIELD_DEPTH;
        this.fieldPos[3 * v + 2] = this.Z(this.y0 + j * dy);
      }
    }
    const idx = [];
    for (let j = 0; j < this.ny - 1; j++) {
      for (let i = 0; i < this.nx - 1; i++) {
        const a = j * this.nx + i;
        const b = a + 1;
        const c = a + this.nx;
        const d = c + 1;
        idx.push(a, b, c, b, d, c);
      }
    }
    const fg = new THREE.BufferGeometry();
    fg.setAttribute('position', new THREE.BufferAttribute(this.fieldPos, 3));
    fg.setAttribute('color', new THREE.BufferAttribute(this.fieldCol, 3));
    fg.setIndex(idx);
    this.fieldGeo = fg;
    this.field = new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.94 }));
    S.add(this.field);

    // bus waveguide in 9 segments: input -> ring 0 -> ... -> ring 7 -> output. Its colour is the light it carries.
    const busY = g.bus_waveguide_um[0][1];
    const wgTop = H.waveguide[1];
    const xs = [g.bus_waveguide_um[0][0], ...g.bus_order.map((r) => g.ring_centers_um[r][0]),
      g.bus_waveguide_um[g.bus_waveguide_um.length - 1][0]];
    this.busSegs = [];
    for (let j = 0; j < xs.length - 1; j++) {
      const len = xs[j + 1] - xs[j];
      const m = new THREE.Mesh(new THREE.BoxGeometry(len, wgTop, WG_DRAW_UM), new THREE.MeshBasicMaterial({ color: 0x999999 }));
      m.position.set(this.X((xs[j] + xs[j + 1]) / 2), wgTop / 2, this.Z(busY));
      m.userData = { kind: 'bus', idx: j };
      S.add(m);
      this.busSegs.push(m);
      this.pickables.push(m);
    }
    const busLine = new THREE.Mesh(new THREE.BoxGeometry(xs[xs.length - 1] - xs[0], wgTop, WG_DRAW_UM));
    busLine.position.set(this.X((xs[0] + xs[xs.length - 1]) / 2), wgTop / 2, this.Z(busY));
    this.outline(busLine, S);
    // a wider invisible hit target along the bus
    for (let j = 0; j < xs.length - 1; j++) {
      const len = xs[j + 1] - xs[j];
      const hit = new THREE.Mesh(new THREE.BoxGeometry(len, 2, 5), new THREE.MeshBasicMaterial({ visible: false }));
      hit.position.copy(this.busSegs[j].position);
      hit.userData = { kind: 'bus', idx: j };
      S.add(hit);
      this.pickables.push(hit);
    }

    // drop waveguides (drawn, not modelled)
    const drops = g.drop_waveguides_um || [];
    if (drops.length) {
      const drop = new THREE.Mesh(this.extrude(drops.map((points) => pathOutline(points, WG_DRAW_UM)), H.waveguide), silicon);
      S.add(drop);
      this.outline(drop);
      this.mapSkin(drop);
    }

    // rings, heaters, heater-power columns and pick targets
    const R = g.ring_radius_um;
    const ha = g.heater_annulus_um;
    this.ringMats = [];
    this.columns = [];
    this.ringLabels = [];
    // the heater body of the preset's heater family (geometry.heater_structure: bands from r0 to r1)
    const hs = g.heater_structure;
    this.heaterBands = (hs ? hs.rects.map((q) => [q.r_inner_um, q.r_outer_um]) : [[ha.inner, ha.outer]]);
    const heaterGeos = this.heaterBands.map(([a, b]) => this.band(a, b, H.heater));
    const ringGeo = this.band(R - WG_DRAW_UM / 2, R + WG_DRAW_UM / 2, H.waveguide);
    this.heaterMats = [];
    this.ringSkins = [];
    this.heaterSkins = [];
    this.pdSkins = [];
    const heaterLook = made('heater', 0.4, 0.45);
    // the power gauge is a dark column, so it is not taken for copper wiring
    const colMat = new THREE.MeshStandardMaterial({ color: 0x2b3038, roughness: 0.5, metalness: 0.2, transparent: true, opacity: 0.85 });
    g.ring_centers_um.forEach(([x, y], r) => {
      const mat = this.skinLook();
      const ring = new THREE.Mesh(ringGeo, silicon);
      ring.position.set(this.X(x), 0, this.Z(y));
      S.add(ring);
      this.outline(ring);
      this.ringMats.push(mat);
      this.ringSkins.push(this.skin(ring, mat));
      const hm = this.skinLook();
      this.heaterMats.push(hm);
      heaterGeos.forEach((geo, k) => {
        const heater = new THREE.Mesh(geo, heaterLook);
        heater.position.set(this.X(x), 0, this.Z(y));
        heater.userData = { kind: 'heater', idx: r };
        S.add(heater);
        this.outline(heater);
        this.pickables.push(heater);
        this.heaterSkins.push(this.skin(heater, hm));
        const [a, b] = this.heaterBands[k];
        const hh = new THREE.Mesh(this.flat(new THREE.RingGeometry(a, b, 48)), new THREE.MeshBasicMaterial({ visible: false }));
        hh.position.set(this.X(x), 0.8, this.Z(y));
        hh.userData = { kind: 'heater', idx: r };
        S.add(hh);
        this.pickables.push(hh);
      });
      const col = new THREE.Mesh(new THREE.CylinderGeometry(1.2, 1.2, 1, 24).translate(0, 0.5, 0), colMat);
      col.position.set(this.X(x), 0.15, this.Z(y));
      col.userData = { kind: 'heater', idx: r };
      S.add(col);
      this.columns.push(col);
      this.pickables.push(col);
      const hit = new THREE.Mesh(this.flat(new THREE.CircleGeometry(R + 2.5, 40)), new THREE.MeshBasicMaterial({ visible: false }));
      hit.position.set(this.X(x), 1.0, this.Z(y));
      hit.userData = { kind: 'ring', idx: r };
      S.add(hit);
      this.pickables.push(hit);
      this.ringLabels.push(this.label(`R${r}`, x, y - 14, 0.5, 'ring'));
    });
    this.haloMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.halo = new THREE.Mesh(this.flat(new THREE.RingGeometry(R + 2.9, R + 3.5, 80)), this.haloMat);
    S.add(this.halo);

    // monitor photodiode sites (heat overlay colour = photodiode temperature) and driver sites
    this.pdMats = [];
    const sz = g.site_sizes_um || { monitor_pd_radius: PD_SIZE / 2, driver_radius: 4, aggressor_radius: 4 };
    const pdH = H.photodiodeSite[1];
    const pdGeo = new THREE.CylinderGeometry(sz.monitor_pd_radius, sz.monitor_pd_radius, pdH, 40);
    const pdLook = made('germanium', 0.45, 0.4);
    this.pdSites = g.monitor_pd_um.map(([x, y], r) => {
      const mat = this.skinLook();
      const pd = new THREE.Mesh(pdGeo, pdLook);
      pd.position.set(this.X(x), pdH / 2, this.Z(y));
      pd.userData = { kind: 'pd', idx: r };
      S.add(pd);
      this.outline(pd);
      this.pdSkins.push(this.skin(pd, mat));
      this.pdMats.push(mat);
      this.pickables.push(pd);
      return pd;
    });
    const drvGeo = new THREE.CylinderGeometry(sz.driver_radius, sz.driver_radius, 0.6, 40);
    const drvMat = new THREE.MeshStandardMaterial({ color: 0x8d8b85, roughness: 0.8 });
    g.driver_um.forEach(([x, y], r) => {
      const d = new THREE.Mesh(drvGeo, drvMat);
      d.position.set(this.X(x), 0.3, this.Z(y));
      d.userData = { kind: 'driver', idx: r };
      S.add(d);
      this.outline(d);
      this.pickables.push(d);
    });

    // nearby heater sites: a marker and a glow whose size and opacity follow the power
    const glowTex = new THREE.CanvasTexture(glowCanvas());
    glowTex.colorSpace = THREE.SRGBColorSpace;
    this.agg = {};
    for (const [site, [x, y]] of Object.entries(g.aggressor_sites_um)) {
      const ar = sz.aggressor_radius;
      const marker = new THREE.Mesh(this.flat(new THREE.RingGeometry(ar - 1.0, ar, 64)), new THREE.MeshBasicMaterial({ color: 0xd03b3b }));
      const disc = new THREE.Mesh(this.flat(new THREE.CircleGeometry(ar - 1.0, 64)), new THREE.MeshBasicMaterial({ color: 0xd03b3b, transparent: true, opacity: 0.18, depthWrite: false }));
      marker.add(disc);
      disc.position.set(0, -0.05, 0);
      marker.position.set(this.X(x), 1.25, this.Z(y));
      const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, transparent: true, depthWrite: false, opacity: 0 }));
      glow.position.set(this.X(x), 3, this.Z(y));
      const hit = new THREE.Mesh(this.flat(new THREE.CircleGeometry(ar, 32)), new THREE.MeshBasicMaterial({ visible: false }));
      hit.position.set(this.X(x), 1.4, this.Z(y));
      hit.userData = { kind: 'aggressor', idx: site };
      S.add(marker, glow, hit);
      this.pickables.push(hit);
      const lab = this.label(site === 'aggressor' ? 'nearby heater' : 'stress site', x, y - ar - 5, 0.5, 'minor site');
      this.agg[site] = { marker, glow, hit, lab };
    }

    // a few fixed labels and two scale bars
    const busX0 = g.bus_waveguide_um[0][0];
    this.label('light in →', busX0 + 22, busY - 7, 0.5, 'minor site');
    this.label('drivers', -32, g.driver_um[0][1], 0.5, 'minor site');
    // scale bars: 50 um and 10 um (true for everything flat on the chip; heights are not to scale).
    // They sit in a group, so they can move clear of the devices when the whole chip is drawn.
    const sbY = this.y0 + 6;
    this.barsAt = { x: this.x1 - 10, y: sbY };
    this.bars = new THREE.Group();
    S.add(this.bars);
    this.barMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    for (const [len, x0] of [[50, this.x1 - 60], [10, this.x1 - 100]]) {
      const bar = new THREE.Mesh(new THREE.BoxGeometry(len, 0.5, 1.2), this.barMat);
      bar.position.set(this.X(x0 + len / 2), 0.3, this.Z(sbY));
      this.bars.add(bar);
      for (const e of [x0, x0 + len]) {
        const tick = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.5, 4), this.barMat);
        tick.position.set(this.X(e), 0.3, this.Z(sbY));
        this.bars.add(tick);
      }
      this.bars.add(this.label(`${len} µm`, x0 + len / 2, sbY + 6, 0.5, 'minor').obj);
    }

    // labels that point at the model's parts; the three on a ring follow the selected ring
    this.busPin = this.pin('bus waveguide', 30).place((xs[0] + xs[1]) / 2 - 6, busY, wgTop);
    this.ringPin = this.pin('ring', 40, 'detail');
    this.heaterPin = this.pin('heater', 66, 'detail');
    this.pdPin = this.pin('monitor photodiode', 30, 'detail');

    this.buildPackage(silicon);
  }

  // How such a chip is built and connected. Illustrative: these shapes are the Chip layout view's illustrative
  // layers (layout-shapes.js) given a drawn height, plus the layers a real chip has above and below the devices.
  buildPackage(silicon) {
    const g = this.meta.geometry;
    const H = DRAWN_HEIGHT_UM;
    const I = ILLUSTRATIVE_UM;
    const P = new THREE.Group();
    this.package = P;
    this.scene.add(P);
    const layer = (id) => this.layout.layers.find((l) => l.id === id);
    const loops = (id) => layer(id).shapes.flatMap((shape) => shape.polygons);
    const part = (id) => ({ kind: 'part', idx: id, name: layer(id).name, note: layer(id).note });
    const add = (geo, look, id = null) => {
      const mesh = new THREE.Mesh(geo, look);
      P.add(mesh);
      this.outline(mesh);
      if (id) { mesh.userData = part(id); this.pickables.push(mesh); }
      return mesh;
    };
    const busY = g.bus_waveguide_um[0][1];
    const F = DRAWN_FIBRE_UM;
    const note = (name, text) => ({ kind: 'part', idx: name, name, note: `Illustrative, not in the model. ${text}` });
    // The chip outline: the layout's top and bottom edges (just beyond the bond pads), and at each end of the bus
    // a notch for the thin fibre drawn here. The fibre ends where the layout's taper begins.
    const tapers = loops('taper').map(extent);
    const facet = [Math.min(...tapers.map((t) => t.x0)), Math.max(...tapers.map((t) => t.x1))];
    const layoutEdge = extent(loops('chip')[0]);
    const edge = { x0: facet[0] - F.grooveLength, x1: facet[1] + F.grooveLength, y0: layoutEdge.y0, y1: layoutEdge.y1 };
    const half = F.grooveWidth / 2;
    const chip = [[[edge.x0, edge.y0], [edge.x1, edge.y0], [edge.x1, busY - half], [facet[1], busY - half], [facet[1], busY + half],
      [edge.x1, busY + half], [edge.x1, edge.y1], [edge.x0, edge.y1], [edge.x0, busY + half], [facet[0], busY + half],
      [facet[0], busY - half], [edge.x0, busY - half]]];
    this.chipBox = edge;
    this.facet = facet;

    // silicon base, with a V-shaped groove at each end of the bus for the fibre
    this.base = add(this.extrude(chip, H.base), made('silicon', 0.15, 0.55, { side: THREE.DoubleSide }));
    const fibreR = F.diameter / 2;
    const fibreY = H.waveguide[1] / 2;   // the fibre's core is level with the waveguides
    this.fibreY = fibreY;
    {
      // the groove's cross-section: two sloped walls that both touch the fibre and meet below it
      const top = H.base[1];
      const px = half;
      const py = top - fibreY;
      const reach = Math.hypot(px, py);
      let apex = top - half;
      if (reach > fibreR) {
        const angle = Math.atan2(py, px) - Math.acos(fibreR / reach);
        const tx = fibreR * Math.cos(angle);
        const ty = fibreR * Math.sin(angle);
        apex = fibreY + py + (ty - py) * (-px / (tx - px));
      }
      apex = Math.max(apex, H.base[0] + 2);
      const section = new THREE.Shape([[-half, H.base[0]], [half, H.base[0]], [half, top], [0, apex], [-half, top]]
        .map(([u, v]) => new THREE.Vector2(u, v)));
      for (const x0 of [edge.x0, facet[1]]) {
        const fill = new THREE.ExtrudeGeometry(section, { depth: F.grooveLength, bevelEnabled: false });
        fill.applyMatrix4(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, -1), new THREE.Vector3(0, 1, 0), new THREE.Vector3(1, 0, 0)));
        fill.translate(this.X(x0), 0, this.Z(busY));
        const piece = add(fill, this.base.material);
        piece.userData = note('Fibre groove', 'A V-shaped groove etched into the chip edge holds the fibre in line with the waveguide. The published platform uses V-shaped grooves; the size here is chosen for the picture.');
        this.pickables.push(piece);
      }
    }

    // thin silicon layer joining each heater to its ring
    const R = g.ring_radius_um;
    const inner = Math.max(0, this.heaterBands[0][0] - 0.6);
    const thinGeo = this.band(inner, R + WG_DRAW_UM / 2 + 1.6, H.thinSilicon);
    const thin = add(mergeGeometries(g.ring_centers_um.map(([x, y]) => thinGeo.clone().translate(this.X(x), 0, this.Z(y)))), silicon);
    this.thinSkin = this.mapSkin(thin);
    this.mapSkins.pop();   // shown only with the package: applyLooks handles it

    // tapers between each fibre end and the bus, widened like the other waveguides
    const widen = WG_DRAW_UM / g.rib_width_um;
    add(this.extrude(loops('taper').map((loop) => loop.map(([x, y]) => [x, busY + (y - busY) * widen])), H.waveguide), silicon, 'taper');

    // photodiode bodies at the model's photodiode sites; each carries its photodiode's temperature colour
    const pdLook = made('germanium', 0.45, 0.4);
    layer('photodiode').shapes.forEach((shape, r) => {
      const box = extent(shape.loops[0]);
      const h = H.photodiode[1] - H.photodiode[0];
      const body = new THREE.Mesh(new THREE.BoxGeometry(box.x1 - box.x0, h, box.y1 - box.y0), pdLook);
      body.position.set(this.X((box.x0 + box.x1) / 2), H.photodiode[0] + h / 2, this.Z((box.y0 + box.y1) / 2));
      body.userData = { kind: 'pd', idx: r };
      P.add(body);
      this.outline(body);
      this.pickables.push(body);
      this.skin(body, this.pdMats[r]).userData.pdSkin = true;
    });
    this.pdBodySkins = P.children.filter((child) => child.userData.pdSkin);

    // heater wiring on the first metal level, bond pads on the top level, vias between the levels
    add(this.extrude(loops('wire'), H.wire), made('copper', 0.55, 0.3), 'wire');
    add(this.extrude(loops('pad'), H.pad), made('aluminium', 0.5, 0.35), 'pad');
    const contact = (this.heaterBands[0][0] + this.heaterBands[0][1]) / 2;   // where a wire meets the heater
    const ys = g.ring_centers_um.map((c) => c[1]);
    const padNear = Math.max(...ys) + I.padOffset;
    const padFar = Math.min(...ys) - I.padOffset;
    const plug = (x, y, [z0, z1], radius) => new THREE.CylinderGeometry(radius, radius, z1 - z0, 16).translate(this.X(x), (z0 + z1) / 2, this.Z(y));
    const viaRadius = Math.min(0.45, (this.heaterBands[0][1] - this.heaterBands[0][0]) / 2);
    add(mergeGeometries(g.ring_centers_um.flatMap(([x, y]) => [
      plug(x - contact, y, H.via1, viaRadius), plug(x + contact, y, H.via1, viaRadius),
      plug(x - I.wireOffset, padNear + 0.5, H.via2, 0.45), plug(x + I.wireOffset, padFar - 0.5, H.via2, 0.45),
    ])), made('via', 0.5, 0.5));

    // glass (oxide) block over the device layer: clear, and it does not bend the view of what is inside it
    this.glassLook = new THREE.MeshPhysicalMaterial({ color: 0xf3fbff, roughness: 0.04, metalness: 0, transmission: 1, ior: 1.46,
      thickness: 0, specularIntensity: 0.3, envMapIntensity: 0.12, transparent: true, depthWrite: false });
    add(this.extrude(chip, H.glass), this.glassLook);

    // fibres: a round glass strand in each groove, its light-carrying core level with the taper
    const fibreLook = new THREE.MeshPhysicalMaterial({ color: 0xd9eef7, roughness: 0.08, transmission: 0.92, ior: 1.46, thickness: 0,
      specularIntensity: 0.9, envMapIntensity: 0.9, clearcoat: 1, transparent: true, depthWrite: false });
    const coreLook = new THREE.MeshBasicMaterial({ color: 0x4f8fb8, transparent: true, opacity: 0.55, depthWrite: false });
    const fibreNote = note('Optical fibre', `Drawn far thinner than it is: a real single-mode fibre is ${I.fibreDiameter} µm of glass across, wider than this whole row of rings is deep. The light travels in its core, the thin line down the middle. The left fibre brings the laser light in; the right fibre carries the modulated light out.`);
    for (const side of [-1, 1]) {
      const end = side < 0 ? facet[0] : facet[1];
      for (const [diameter, look, glass] of [[F.diameter, fibreLook, true], [F.coreDiameter, coreLook, false]]) {
        const mesh = new THREE.Mesh(new THREE.CylinderGeometry(diameter / 2, diameter / 2, F.length, 48).rotateZ(Math.PI / 2), look);
        mesh.position.set(this.X(end + (side * F.length) / 2), fibreY, this.Z(busY));
        mesh.renderOrder = glass ? 1 : 2;
        P.add(mesh);
        if (glass) { mesh.userData = fibreNote; this.outline(mesh); this.pickables.push(mesh); }
      }
    }

    // the part of the chip that has a saved temperature map
    const x0 = this.X(this.x0);
    const x1 = this.X(this.x1);
    const z0 = this.Z(this.y0);
    const z1 = this.Z(this.y1);
    const y = FLOOR_UM + 0.1;
    this.mapEdgeLook = new THREE.LineBasicMaterial({ color: 0x1d2026 });
    P.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[x0, z0], [x1, z0], [x1, z1], [x0, z1]].map(([x, z]) => new THREE.Vector3(x, y, z))),
      this.mapEdgeLook));

    // a floor grid under the chip, as in a simulation viewer
    this.gridY = H.base[0] - 1;

    // labels that point at the illustrative parts
    const taper = tapers[0];
    const pads = layer('pad').shapes.map((shape) => extent(shape.loops[0]));
    const pad = pads[Math.min(pads.length - 1, 6)];
    this.pin('fibre (drawn thin): light travels in its core', 64, 'package').place(edge.x0 - 26, busY, fibreY + F.coreDiameter / 2);
    this.pin('groove: holds the fibre in line', 24, 'package').place(facet[0] - F.grooveLength * 0.35, busY - half, H.base[1]);
    this.pin('taper: fine tip at the chip edge', 54, 'package detail').place((taper.x0 + taper.x1) / 2, busY, H.waveguide[1]);
    this.pin('bond pad', 30, 'package').place((pad.x0 + pad.x1) / 2, (pad.y0 + pad.y1) / 2, H.pad[1]);
    this.pin('glass over the devices', 30, 'package').place(edge.x1 - 50, edge.y1 - 14, H.glass[1]);
    this.pin('silicon base', 22, 'package').place(edge.x0 + (edge.x1 - edge.x0) * 0.62, edge.y0, (H.base[0] + H.base[1]) / 2);
    this.wirePin = this.pin('heater wiring', 26, 'package detail');
    this.viaPin = this.pin('via: joins the layers', 92, 'package detail');
    this.wireAt = { contact, offset: I.wireOffset };
  }

  // The box the camera should hold in view.
  viewBox() {
    if (this.pkgShown) {
      const c = this.chipBox;
      return new THREE.Box3(new THREE.Vector3(this.X(c.x0 - 14), DRAWN_HEIGHT_UM.base[0], this.Z(c.y1)), new THREE.Vector3(this.X(c.x1 + 14), 12, this.Z(c.y0)));
    }
    return new THREE.Box3(new THREE.Vector3(this.X(this.x0) - 10, 0, this.Z(this.y1) - 6), new THREE.Vector3(this.X(this.x1) + 10, 6, this.Z(this.y0) + 6));
  }

  // Place the camera so the box just fills the view, looking from the given direction (degrees).
  frameBox(box, azimuth, elevation, margin = 1.04) {
    const az = (azimuth * Math.PI) / 180;
    const el = (elevation * Math.PI) / 180;
    const back = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    const target = box.getCenter(new THREE.Vector3());
    const right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), back).normalize();
    const up = new THREE.Vector3().crossVectors(back, right);
    const tanV = Math.tan((this.camera.fov * Math.PI) / 360);
    const tanH = tanV * this.camera.aspect;
    let distance = 0;
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
      const p = new THREE.Vector3(x, y, z).sub(target);
      const near = p.dot(back);
      distance = Math.max(distance, near + Math.abs(p.dot(right)) / tanH, near + Math.abs(p.dot(up)) / tanV);
    }
    this.lookFrom(target, back, distance * margin);
  }

  lookFrom(target, back, distance) {
    this.camera.position.copy(target).addScaledVector(back, distance);
    this.camera.up.set(0, 1, 0);
    this.controls.target.copy(target);
    this.controls.update();
    this.userMoved = false;
    this.dirty = true;
  }

  resetView() {
    this.view = 'reset';
    if (this.pkgShown) this.frameBox(this.viewBox(), -14, 40);
    else this.frameBox(this.viewBox(), 0, 52, 1.1);
  }

  topView() {
    this.view = 'top';
    this.frameBox(this.viewBox(), 0, 89.9, this.pkgShown ? 1.04 : 1.1);
  }

  // Close on the left fibre end: the fibre in its groove, the taper and the start of the bus.
  fibreView() {
    if (!this.pkgShown) return this.resetView();
    this.view = 'fibre';
    const bus = this.meta.geometry.bus_waveguide_um[0];
    const facet = this.facet[0];
    const box = new THREE.Box3(new THREE.Vector3(this.X(facet - 95), -8, this.Z(bus[1] + 26)), new THREE.Vector3(this.X(bus[0] + 26), 8, this.Z(bus[1] - 26)));
    this.frameBox(box, -20, 34, 1.05);
  }

  // Close on the selected ring: ring, heater, vias, wiring, drop waveguide and photodiode.
  ringView() {
    this.view = 'ring';
    const [x, y] = this.meta.geometry.ring_centers_um[this.ring];
    const box = new THREE.Box3(new THREE.Vector3(this.X(x - 24), 0, this.Z(y + 30)), new THREE.Vector3(this.X(x + 24), 4, this.Z(y - 14)));
    this.frameBox(box, -12, 46, 1);
  }

  refit() {
    if (this.view === 'top') this.topView();
    else if (this.view === 'fibre') this.fibreView();
    else if (this.view === 'ring') this.ringView();
    else this.resetView();
  }

  // Far away, the ring labels are shortened; close up, the labels of the small parts appear.
  zoomLevel() {
    const distance = this.camera.position.distanceTo(this.controls.target);
    const far = distance > 620;
    const close = distance < 320;
    if (far === this.far && close === this.close) return;
    this.far = far;
    this.close = close;
    this.host.classList.toggle('close', close);
    this.host.classList.toggle('far', far);
    this.writeRingLabels();
  }

  resize() {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = `${w}px`;
    this.renderer.domElement.style.height = `${h}px`;
    this.labels.setSize(w, h);
    const compact = w < 700;
    if (compact !== this.compact) { this.compact = compact; this.writeRingLabels(); }
    this.host.classList.toggle('compact', this.compact);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    // refit while the viewer has not moved the camera
    if (!this.userMoved) this.refit();
    this.dirty = true;
  }

  setTheme() {
    this.scene.background = new THREE.Color(token('--scene-bg'));
    this.haloMat.color.set(token('--text-primary'));
    this.barMat.color.set(token('--text-primary'));
    this.busUnlit = token('--bus-unlit');
    this.busLit = token('--bus-lit');
    if (this.grid) { this.package.remove(this.grid); this.grid.geometry.dispose(); this.grid.material.dispose(); }
    this.grid = new THREE.GridHelper(3000, 60, token('--axis'), token('--grid'));
    this.grid.position.y = this.gridY;
    this.package.add(this.grid);
    this.key = -1;
    if (this.S) this.setFrame(this.frame);
    this.dirty = true;
  }

  setScenario(S) {
    this.S = S;
    this.key = -1;
    this.recorded = false;
    this.applyLooks();
    for (const [site, a] of Object.entries(this.agg)) {
      const show = (S.aggMax[site] || 0) > 0 || site === 'aggressor';
      a.marker.visible = show;
      a.hit.visible = show;
      a.lab.obj.visible = show;
      a.lab.textContent = (S.aggMax[site] || 0) > 0 ? (site === 'aggressor' ? 'nearby heater' : 'stress site') : 'nearby heater (off)';
      a.glow.visible = false;
    }
  }

  // Ordinary traces carry one reading per ring. Use the die as a schematic: each ring takes the colour of its
  // reading (a ring with no reading stays plain), and the heat map, heaters, photodiodes, bus intensity and
  // heater-power columns are left unpainted.
  setRecordedReadings(values, scale) {
    this.recorded = true;
    this.setMapMode('off');
    this.columns.forEach(column => { column.visible = false; });
    this.ringMats.forEach((material, i) => {
      this.ringSkins[i].visible = values[i] != null;
      if (values[i] != null) material.color.set(scale.css(values[i]));
    });
    for (const a of Object.values(this.agg)) {
      a.glow.visible = false;
      a.marker.visible = a.hit.visible = a.lab.obj.visible = false;
    }
    this.dirty = true;
  }

  setRing(r) {
    this.ring = r;
    const g = this.meta.geometry;
    const H = DRAWN_HEIGHT_UM;
    const [x, y] = g.ring_centers_um[r];
    this.halo.position.set(this.X(x), 0.12, this.Z(y));
    this.ringLabels.forEach((el, i) => el.classList.toggle('selected', i === r));
    const R = g.ring_radius_um;
    const heaterR = (this.heaterBands[0][0] + this.heaterBands[0][1]) / 2;
    this.ringPin.place(x + R * Math.cos(0.6), y + R * Math.sin(0.6), H.waveguide[1]);
    this.heaterPin.place(x + heaterR * Math.cos(2.2), y + heaterR * Math.sin(2.2), H.heater[1]);
    const [px, py] = g.monitor_pd_um[r];
    this.pdPin.place(px, py, this.pkgShown ? H.photodiode[1] : H.photodiodeSite[1]);
    this.wirePin.place(x + this.wireAt.offset, y - 18, H.wire[1]);
    this.viaPin.place(x + this.wireAt.contact, y, H.via1[1]);
    if (this.view === 'ring' && !this.userMoved) this.ringView();
    this.dirty = true;
  }

  setColorMode(m) { this.colorMode = m; this.applyLooks(); if (this.S) this.setFrame(this.frame); }

  setMapMode(m) { this.mapMode = m; this.applyLooks(); }

  // Heat overlay on: the parts and the chip surface carry their temperature colour. Off: the plain device.
  setHeat(on) { this.heat = !!on; this.applyLooks(); if (this.S) this.setFrame(this.frame); }

  // Connections and package on: the whole chip, with the illustrative parts. Off: only what the model has.
  setPackage(on) {
    this.pkg = !!on;
    this.applyLooks();
    this.setRing(this.ring);
    if (!this.userMoved) this.refit();
  }

  // Which colour layers show. Lock error and detuning are not temperatures: those ring colours stay on, solid,
  // when the heat overlay is off.
  applyLooks() {
    const m = this.heat ? this.mapMode : 'off';
    // The height map lies below the chip surface, so that mode shows only the model's parts: the package parts
    // (base, glass, fibres, wiring) are put away while it is on.
    const pkg = this.pkg && m !== 'height';
    const changed = pkg !== this.pkgShown;
    this.pkgShown = pkg;
    this.package.visible = pkg;
    for (const pin of this.pins) if (pin.package) pin.obj.visible = pkg;
    const c = this.chipBox;
    if (pkg) this.bars.position.set(c.x1 - 16 - this.barsAt.x, DRAWN_HEIGHT_UM.glass[1], -(c.y0 + 7 - this.barsAt.y));
    else this.bars.position.set(0, 0, 0);
    const floor = pkg ? FLOOR_UM : 0;
    this.mapMesh.visible = m === 'flat';
    this.mapMesh.position.y = floor + 0.04;
    this.field.visible = m === 'height';
    this.field.position.y = floor;
    this.lid.visible = m === 'height';
    // in height mode the silicon under the surface is taken away (its outline stays) so the field can be seen
    this.slab.visible = !pkg && m !== 'height';
    this.slabEdges.visible = !pkg && m !== 'height';
    const surfaces = m !== 'off' && !this.recorded;
    this.mapSkins.forEach((skin) => { skin.visible = surfaces; });
    this.thinSkin.visible = surfaces;
    const parts = this.heat && !this.recorded;
    this.heaterSkins.forEach((skin) => { skin.visible = parts; });
    this.pdSkins.forEach((skin) => { skin.visible = parts; });
    this.pdBodySkins.forEach((skin) => { skin.visible = parts; });
    this.columns.forEach((column) => { column.visible = parts; });   // the power gauges belong to the overlay, not the device
    const ringIsHeat = this.colorMode === 'temp' && !this.recorded;
    this.ringMats.forEach((material) => { material.opacity = ringIsHeat ? HEAT_OPACITY : 1; });
    if (!this.recorded) this.ringSkins.forEach((skin) => { skin.visible = this.heat || !ringIsHeat; });
    if (changed && !this.userMoved && this.camera.aspect) this.refit();   // the chip and the bare devices need different framing
    this.dirty = true;
  }

  writeRingLabels() {
    const S = this.S;
    const short = this.compact || this.far || !S || this.recorded;
    this.ringLabels.forEach((el, r) => {
      const lo = short ? null : S.scn.rings.line_on[this.frame][r];
      const text = short ? `R${r}` : lo >= 0 ? `R${r} · L${lo}` : `R${r} · off-line`;
      if (el.textContent !== text) el.textContent = text;
    });
    this.dirty = true;
  }

  setFrame(f) {
    const S = this.S;
    if (!S) return;
    this.frame = f;
    const R = S.scn.rings;
    const sc = S.scales;
    for (let r = 0; r < S.nR; r++) {
      let c;
      if (this.colorMode === 'err') c = sc.err.rgb(S.err[f][r]);
      else if (this.colorMode === 'det') c = sc.det.rgb(R.detuning_pm[f][r]);
      else c = sc.temp.rgb(R.t_ring_k[f][r] - K0);
      this.ringMats[r].color.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);
      const p = sc.temp.rgb(R.t_pd_k[f][r] - K0);
      this.pdMats[r].color.setRGB(p[0] / 255, p[1] / 255, p[2] / 255, THREE.SRGBColorSpace);
      const hc = sc.temp.rgb(R.t_heater_k[f][r] - K0);
      this.heaterMats[r].color.setRGB(hc[0] / 255, hc[1] / 255, hc[2] / 255, THREE.SRGBColorSpace);
      const h = Math.max(0.05, COL_MAX_UM * (R.p_heater_mw[f][r] || 0) / S.pHeatMax);
      this.columns[r].scale.y = h;
    }
    this.writeRingLabels();
    for (const [site, a] of Object.entries(this.agg)) {
      const series = S.scn.drives.aggressor_w[site];
      const mx = S.aggMax[site] || 0;
      if (!series || mx <= 0) { a.glow.visible = false; continue; }
      const t = Math.max(0, series[f] || 0) / mx;
      a.glow.visible = this.heat && t > 1e-4;
      a.glow.material.opacity = 0.25 + 0.75 * t;
      const s = 8 + 36 * Math.sqrt(t);
      a.glow.scale.set(s, s, 1);
    }
    const k = S.nearestKey[f];
    if (k !== this.key) {
      this.key = k;
      this.updateMap(k);
      this.updateBus(k);
    }
    this.dirty = true;
  }

  updateMap(k) {
    const S = this.S;
    const rise = S.therm.rise_k[k];
    const base = S.therm.t_base_k[k] - K0;
    const temp = S.scales.temp;
    const nx = this.nx;
    if (this.surfaceFor !== temp.lut) {
      // each temperature colour as it looks over the plain surface (sRGB bytes, and linear for the height field)
      this.surfaceFor = temp.lut;
      this.surfaceRgb = temp.lut.rgb.map((c) => overSurface(c));
      this.surfaceLin = this.surfaceRgb.map((c) => new THREE.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace).toArray());
    }
    for (let j = 0; j < this.ny; j++) {
      const row = rise[j];
      for (let i = 0; i < nx; i++) {
        const v = j * nx + i;
        const T = row[i] == null ? null : row[i] + base;
        const n = temp.index(T);
        const c = this.surfaceRgb[n];
        this.texData[4 * v] = c[0];
        this.texData[4 * v + 1] = c[1];
        this.texData[4 * v + 2] = c[2];
        this.texData[4 * v + 3] = 255;
        const raw = temp.lut.rgb[n];
        this.rawData[4 * v] = raw[0];
        this.rawData[4 * v + 1] = raw[1];
        this.rawData[4 * v + 2] = raw[2];
        const l = this.surfaceLin[n];
        this.fieldCol[3 * v] = l[0];
        this.fieldCol[3 * v + 1] = l[1];
        this.fieldCol[3 * v + 2] = l[2];
        this.fieldPos[3 * v + 1] = -FIELD_DEPTH + (FIELD_DEPTH - 1) * temp.frac(T);
      }
    }
    this.tex.needsUpdate = true;
    this.rawTex.needsUpdate = true;
    this.fieldGeo.attributes.position.needsUpdate = true;
    this.fieldGeo.attributes.color.needsUpdate = true;
    this.fieldGeo.computeBoundingSphere();
  }

  updateBus(k) {
    const S = this.S;
    if (!S.bus) return;
    const seg = S.bus[k];
    this.busSegs.forEach((m, j) => {
      const c = mixHex(this.busUnlit, this.busLit, seg[j] / S.busMax);
      m.material.color.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);
    });
  }

  pick(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const shown = (o) => { for (let at = o; at; at = at.parent) if (!at.visible) return false; return true; };
    const live = this.pickables.filter(shown);
    const hits = this.raycaster.intersectObjects(live, false);
    if (!hits.length) return null;
    // the heater band (inside the ring) wins over the ring's own pick disc; the ring over the bus beside it;
    // the illustrative parts come last, so a wire or a fibre never hides a part of the model
    const order = { heater: 0, ring: 1, aggressor: 2, pd: 3, driver: 4, bus: 5, part: 6 };
    hits.sort((a, b) => (order[a.object.userData.kind] - order[b.object.userData.kind]) || (a.distance - b.distance));
    return hits[0].object.userData;
  }
}

function glowCanvas() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgba(255,240,190,1)');
  g.addColorStop(0.25, 'rgba(255,170,60,0.85)');
  g.addColorStop(0.6, 'rgba(230,70,30,0.35)');
  g.addColorStop(1, 'rgba(200,30,20,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  return c;
}
