// Read the depth (disparity) map embedded in an iPhone HEIC.
//
// An iPhone Portrait HEIC holds several images: the photo (a grid of tiles),
// an HDR gain map, an HDR "tmap" version, and a small depth map stored as an
// auxiliary image of the photo. Browsers only decode the main image, and Safari
// on newer iPhones shows the HDR version of the photo no matter which item the
// file marks as primary. So instead of patching the iPhone file, we copy the
// depth item's coded data and its decoder settings into a new, minimal HEIC
// that contains nothing but that one image, and let Safari decode that.
//
// Returns { blob, urn, width, height } or null when there is no depth item.
// width/height are the depth size the file declares, so the caller can check
// that what Safari decoded really is the depth map and not the photo.

export function depthHEIC(buffer) {
  const b = new Uint8Array(buffer), end = b.length;

  // ---------- Small readers ----------
  const num = (p, n) => {
    if (p < 0 || p + n > end) throw Error('Truncated HEIF');
    let v = 0;
    for (let i = 0; i < n; i++) v = v * 256 + b[p + i];
    return v;
  };
  const type = p => String.fromCharCode(...b.subarray(p, p + 4));
  // List the boxes between s and e: { t: type, s: start, p: payload start, e: end }
  function boxes(s, e) {
    const out = [];
    while (s + 8 <= e) {
      let n = num(s, 4), h = 8;
      if (n === 1) { n = num(s + 8, 8); h = 16; } else if (n === 0) n = e - s;
      if (n < h || s + n > e) throw Error('Invalid HEIF box');
      out.push({ t: type(s + 4), s, p: s + h, e: s + n });
      s += n;
    }
    return out;
  }

  // ---------- Find the depth item ----------
  const meta = boxes(0, end).find(x => x.t === 'meta');
  if (!meta) return null;
  const kids = boxes(meta.p + 4, meta.e);
  const box = t => kids.find(x => x.t === t);
  const pitm = box('pitm'), iprp = box('iprp'), iloc = box('iloc'), idat = box('idat');
  if (!pitm || !iprp || !iloc) return null;
  const primary = num(pitm.p + 4, b[pitm.p] === 0 ? 2 : 4);

  const props = boxes(iprp.p, iprp.e), ipco = props.find(x => x.t === 'ipco');
  if (!ipco) return null;
  const plist = boxes(ipco.p, ipco.e);           // property index i+1 -> plist[i]

  // Which property indices each item uses (from ipma), with the essential flag.
  const assoc = new Map();
  for (const a of props.filter(x => x.t === 'ipma')) {
    const version = b[a.p], wide = (num(a.p + 1, 3) & 1) !== 0;
    let p = a.p + 4;
    const count = num(p, 4); p += 4;
    for (let i = 0; i < count; i++) {
      const idLen = version < 1 ? 2 : 4, id = num(p, idLen); p += idLen;
      const c = num(p++, 1), list = [];
      for (let j = 0; j < c; j++) {
        const v = num(p, wide ? 2 : 1); p += wide ? 2 : 1;
        list.push({ index: v & (wide ? 0x7fff : 0x7f), essential: (v & (wide ? 0x8000 : 0x80)) !== 0 });
      }
      assoc.set(id, list);
    }
  }

  // An item is depth when its auxC names depth or disparity (Apple uses the
  // MPEG depth URN). Matte and gain-map URNs never match.
  const urnOf = index => {
    const x = plist[index - 1];
    if (!x || x.t !== 'auxC') return null;
    let q = x.p + 4; while (q < x.e && b[q]) q++;
    return new TextDecoder().decode(b.subarray(x.p + 4, q));
  };
  const isDepth = urn => /(?:depth|disparity)(?:$|[.:_-])|urn:mpeg:hevc:2015:auxid:2$/i.test(urn || '');

  // It must also be linked to the photo with an 'auxl' reference.
  const iref = box('iref'), refs = iref ? boxes(iref.p + 4, iref.e) : [];
  const rn = iref && b[iref.p] !== 0 ? 4 : 2;
  const linkedToPhoto = id => refs.some(x => {
    if (x.t !== 'auxl' || num(x.p, rn) !== id) return false;
    const count = num(x.p + rn, 2);
    for (let i = 0; i < count; i++) if (num(x.p + rn + 2 + i * rn, rn) === primary) return true;
    return false;
  });

  let depthId = 0, urn = '';
  for (const [id, list] of assoc) {
    const u = list.map(a => urnOf(a.index)).find(isDepth);
    if (u && linkedToPhoto(id)) { depthId = id; urn = u; break; }
  }
  if (!depthId) return null;

  // ---------- Its decoder settings and size ----------
  // Keep hvcC (decoder config), ispe (size), pixi (bit depth), colr, and the
  // transforms clap (crop), irot (rotation), imir (mirror) in the same order.
  // Drop auxC, so the new file's only image is an ordinary one.
  const keep = assoc.get(depthId).filter(a => ['hvcC', 'ispe', 'pixi', 'colr', 'clap', 'irot', 'imir'].includes(plist[a.index - 1]?.t));
  if (!keep.some(a => plist[a.index - 1].t === 'hvcC')) return null;
  const ispe = keep.map(a => plist[a.index - 1]).find(x => x.t === 'ispe');
  // Declared size, before crop or rotation; the caller allows for both.
  const width = ispe ? num(ispe.p + 4, 4) : 0, height = ispe ? num(ispe.p + 8, 4) : 0;

  // ---------- Its coded data (from iloc) ----------
  const v = b[iloc.p];
  let p = iloc.p + 4;
  const offSize = b[p] >> 4, lenSize = b[p] & 15, baseSize = b[p + 1] >> 4, idxSize = v >= 1 ? b[p + 1] & 15 : 0;
  p += 2;
  const itemCount = v < 2 ? num(p, 2) : num(p, 4); p += v < 2 ? 2 : 4;
  let chunks = null;
  for (let i = 0; i < itemCount; i++) {
    const id = v < 2 ? num(p, 2) : num(p, 4); p += v < 2 ? 2 : 4;
    const method = v >= 1 ? num(p, 2) & 15 : 0; if (v >= 1) p += 2;
    p += 2;                                         // data_reference_index
    const base = baseSize ? num(p, baseSize) : 0; p += baseSize;
    const extents = num(p, 2); p += 2;
    const list = [];
    for (let j = 0; j < extents; j++) {
      p += idxSize;
      const off = offSize ? num(p, offSize) : 0; p += offSize;
      const len = lenSize ? num(p, lenSize) : 0; p += lenSize;
      list.push([base + off, len]);
    }
    if (id !== depthId) continue;
    if (method === 1 && !idat) return null;
    const origin = method === 1 ? idat.p : 0;      // 0 = file offsets, 1 = inside idat
    chunks = list.map(([o, l]) => b.subarray(origin + o, origin + o + l));
  }
  if (!chunks) return null;

  // ---------- Write the depth-only HEIC ----------
  const u32 = n => [n >>> 24 & 255, n >>> 16 & 255, n >>> 8 & 255, n & 255];
  const u16 = n => [n >>> 8 & 255, n & 255];
  const str = s => [...s].map(c => c.charCodeAt(0));
  const mk = (t, ...parts) => {
    const body = parts.flatMap(x => Array.from(x));
    return [...u32(body.length + 8), ...str(t), ...body];
  };
  const full = (t, version, flags, ...parts) => mk(t, [version, ...u32(flags).slice(1)], ...parts);

  const ftyp = mk('ftyp', str('heic'), u32(0), str('mif1'), str('heic'));
  const hdlr = full('hdlr', 0, 0, u32(0), str('pict'), u32(0), u32(0), u32(0), [0]);
  const pitmB = full('pitm', 0, 0, u16(1));
  const infe = full('infe', 2, 0, u16(1), u16(0), str('hvc1'), [0]);
  const iinf = full('iinf', 0, 0, u16(1), infe);
  const ipcoB = mk('ipco', ...keep.map(a => { const x = plist[a.index - 1]; return b.subarray(x.s, x.e); }));
  const ipma = full('ipma', 0, 0, u32(1), u16(1), [keep.length],
    keep.map((a, i) => (i + 1) | (plist[a.index - 1].t === 'hvcC' ? 0x80 : 0)));
  const iprpB = mk('iprp', ipcoB, ipma);
  const dataLen = chunks.reduce((n, c) => n + c.length, 0);

  // iloc v0, 4-byte offsets and lengths, one extent; the offset points into mdat,
  // so its size depends on the meta box size. Build once, then fill the offset.
  const ilocFor = off => full('iloc', 0, 0, [0x44, 0x00], u16(1), u16(1), u16(0), u16(1), u32(off), u32(dataLen));
  const metaFor = off => full('meta', 0, 0, hdlr, pitmB, ilocFor(off), iinf, iprpB);
  const metaLen = metaFor(0).length;
  const dataStart = ftyp.length + metaLen + 8;    // + mdat header
  const head = new Uint8Array([...ftyp, ...metaFor(dataStart), ...u32(dataLen + 8), ...str('mdat')]);

  return { blob: new Blob([head, ...chunks], { type: 'image/heic' }), urn, width, height };
}
