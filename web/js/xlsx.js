// A minimal .xlsx writer: one sheet, the axis labels as its header row and two
// numeric columns under them.
//
// Written by hand rather than taken from a library because the app ships as a
// folder that has to work offline with nothing installed, and a two-column
// sheet needs five small XML parts inside a ZIP. Entries are stored
// uncompressed, which keeps the container to a CRC and two headers; a table of
// a few thousand points stays well under a megabyte either way.

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** MS-DOS date and time, the only stamp a ZIP entry can carry. */
function dosStamp(when) {
  const year = Math.max(1980, when.getFullYear());
  const date = ((year - 1980) << 9) | ((when.getMonth() + 1) << 5) | when.getDate();
  const time =
    (when.getHours() << 11) | (when.getMinutes() << 5) | (when.getSeconds() >> 1);
  return { date, time };
}

/**
 * A ZIP of stored (uncompressed) entries.
 * `parts` is [{name, text}]; the result is a Blob-ready Uint8Array.
 */
function zip(parts, when = new Date()) {
  const enc = new TextEncoder();
  const { date, time } = dosStamp(when);
  const locals = [];
  const central = [];
  let offset = 0;

  for (const part of parts) {
    const name = enc.encode(part.name);
    const data = enc.encode(part.text);
    const sum = crc32(data);

    const local = new Uint8Array(30 + name.length + data.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);           // version needed
    lv.setUint16(6, 0x0800, true);       // UTF-8 names
    lv.setUint16(8, 0, true);            // stored
    lv.setUint16(10, time, true);
    lv.setUint16(12, date, true);
    lv.setUint32(14, sum, true);
    lv.setUint32(18, data.length, true);
    lv.setUint32(22, data.length, true);
    lv.setUint16(26, name.length, true);
    local.set(name, 30);
    local.set(data, 30 + name.length);
    locals.push(local);

    const entry = new Uint8Array(46 + name.length);
    const cv = new DataView(entry.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);           // version made by
    cv.setUint16(6, 20, true);           // version needed
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, time, true);
    cv.setUint16(14, date, true);
    cv.setUint32(16, sum, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, name.length, true);
    cv.setUint32(42, offset, true);
    entry.set(name, 46);
    central.push(entry);

    offset += local.length;
  }

  const centralSize = central.reduce((n, e) => n + e.length, 0);
  const end = new Uint8Array(22);
  const ev = new DataView(end.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, parts.length, true);
  ev.setUint16(10, parts.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);

  const total = offset + centralSize + end.length;
  const out = new Uint8Array(total);
  let at = 0;
  for (const chunk of [...locals, ...central, end]) {
    out.set(chunk, at);
    at += chunk.length;
  }
  return out;
}

/** Escape the five characters XML text may not carry raw. */
function xml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

const HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
const NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const NS_PKG = "http://schemas.openxmlformats.org/package/2006/relationships";

/**
 * An .xlsx workbook of the digitized points, as bytes.
 *
 * `values` is the already-rounded number for each cell, so the workbook and a
 * CSV written beside it hold the same digits. A cell whose value could not be
 * computed is written empty rather than as zero.
 */
export function pointsToXLSX(points, xlabel, ylabel, toValue = (v) => v) {
  const rows = [
    `<row r="1">${cellText("A1", xlabel)}${cellText("B1", ylabel)}</row>`,
  ];
  points.forEach(([x, y], i) => {
    const r = i + 2;
    rows.push(`<row r="${r}">${cellNumber(`A${r}`, toValue(x))}` +
              `${cellNumber(`B${r}`, toValue(y))}</row>`);
  });

  const sheet =
    `${HEAD}<worksheet xmlns="${NS}"><sheetData>${rows.join("")}</sheetData></worksheet>`;

  return zip([
    {
      name: "[Content_Types].xml",
      text: `${HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">` +
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
        '<Default Extension="xml" ContentType="application/xml"/>' +
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' +
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' +
        "</Types>",
    },
    {
      name: "_rels/.rels",
      text: `${HEAD}<Relationships xmlns="${NS_PKG}">` +
        `<Relationship Id="rId1" Type="${NS_REL}/officeDocument" Target="xl/workbook.xml"/>` +
        "</Relationships>",
    },
    {
      name: "xl/workbook.xml",
      text: `${HEAD}<workbook xmlns="${NS}" xmlns:r="${NS_REL}">` +
        '<sheets><sheet name="Digitized" sheetId="1" r:id="rId1"/></sheets></workbook>',
    },
    {
      name: "xl/_rels/workbook.xml.rels",
      text: `${HEAD}<Relationships xmlns="${NS_PKG}">` +
        `<Relationship Id="rId1" Type="${NS_REL}/worksheet" Target="worksheets/sheet1.xml"/>` +
        "</Relationships>",
    },
    { name: "xl/worksheets/sheet1.xml", text: sheet },
  ]);
}

/** A header cell, carrying its text inline so no shared-string table is needed. */
function cellText(ref, text) {
  return `<c r="${ref}" t="inlineStr"><is><t xml:space="preserve">${xml(text)}</t></is></c>`;
}

function cellNumber(ref, value) {
  if (!Number.isFinite(value)) return `<c r="${ref}"/>`;
  return `<c r="${ref}"><v>${value}</v></c>`;
}
