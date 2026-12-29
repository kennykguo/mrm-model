// A small GDSII stream writer: one top cell, every polygon a BOUNDARY on its layer's number.
// Database unit 1 nm, user unit 1 µm. No page access here, so node can run it (viewer/scripts/check-layout.mjs).
// Format: each record is a 2-byte length, a record type byte, a data type byte, then big-endian data.

const DB_UNITS_PER_UM = 1000;   // 1 nm grid

const RECORD = {
  HEADER: 0x0002, BGNLIB: 0x0102, LIBNAME: 0x0206, UNITS: 0x0305, ENDLIB: 0x0400, BGNSTR: 0x0502, STRNAME: 0x0606,
  ENDSTR: 0x0700, BOUNDARY: 0x0800, LAYER: 0x0d02, DATATYPE: 0x0e02, XY: 0x1003, ENDEL: 0x1100,
};

// The format's own 8-byte number: a sign bit, a base-16 exponent offset by 64, and a 56-bit fraction.
export function gdsReal(value) {
  const out = new Uint8Array(8);
  if (value === 0) return out;
  let mantissa = Math.abs(value);
  let exponent = 64;
  while (mantissa >= 1) { mantissa /= 16; exponent++; }
  while (mantissa < 1 / 16) { mantissa *= 16; exponent--; }
  out[0] = (value < 0 ? 0x80 : 0) | exponent;
  for (let i = 1; i < 8; i++) {
    mantissa *= 256;
    const byte = Math.floor(mantissa);
    out[i] = byte;
    mantissa -= byte;
  }
  return out;
}

function record(type, bytes = []) {
  const out = new Uint8Array(4 + bytes.length);
  new DataView(out.buffer).setUint16(0, out.length);
  out[2] = type >> 8;
  out[3] = type & 0xff;
  out.set(bytes, 4);
  return out;
}

const int16 = (values) => {
  const out = new Uint8Array(values.length * 2);
  const view = new DataView(out.buffer);
  values.forEach((v, i) => view.setInt16(i * 2, v));
  return out;
};

const int32 = (values) => {
  const out = new Uint8Array(values.length * 4);
  const view = new DataView(out.buffer);
  values.forEach((v, i) => view.setInt32(i * 4, v));
  return out;
};

// Text is padded to an even number of bytes.
const text = (string) => {
  const out = new Uint8Array(string.length + (string.length % 2));
  for (let i = 0; i < string.length; i++) out[i] = string.charCodeAt(i) & 0x7f;
  return out;
};

// layers: [{ gds, shapes: [{ polygons: [[[x_um, y_um], ...], ...] }] }]. Returns the file as bytes.
export function writeGds(layers, { cell = 'TOP', library = 'MRM', date = new Date() } = {}) {
  const stamp = [date.getFullYear(), date.getMonth() + 1, date.getDate(), date.getHours(), date.getMinutes(), date.getSeconds()];
  const parts = [
    record(RECORD.HEADER, int16([600])),
    record(RECORD.BGNLIB, int16([...stamp, ...stamp])),
    record(RECORD.LIBNAME, text(library)),
    record(RECORD.UNITS, [...gdsReal(1 / DB_UNITS_PER_UM), ...gdsReal(1e-6 / DB_UNITS_PER_UM)]),
    record(RECORD.BGNSTR, int16([...stamp, ...stamp])),
    record(RECORD.STRNAME, text(cell)),
  ];
  for (const layer of layers) {
    for (const shape of layer.shapes) {
      for (const points of shape.polygons) {
        const xy = [];
        for (const [x, y] of [...points, points[0]]) xy.push(Math.round(x * DB_UNITS_PER_UM), Math.round(y * DB_UNITS_PER_UM));
        parts.push(record(RECORD.BOUNDARY), record(RECORD.LAYER, int16([layer.gds])), record(RECORD.DATATYPE, int16([0])),
          record(RECORD.XY, int32(xy)), record(RECORD.ENDEL));
      }
    }
  }
  parts.push(record(RECORD.ENDSTR), record(RECORD.ENDLIB));
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}
