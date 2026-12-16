// Find a depth/disparity map embedded in an iPhone Portrait JPEG.
// Apple stores extra images (depth, mattes, HDR gain map) after the main JPEG
// using the CIPA Multi-Picture Format (MPF, APP2 "MPF\0"). Each extra image
// carries XMP describing what it is.

// The depth map as { blob, urn }, or null when the JPEG has none.
export function depthJPEG(buffer) {
  const hit = jpegExtras(buffer).find(x => x.kind === 'depth');
  return hit ? { blob: new Blob([hit.img], { type: 'image/jpeg' }), urn: 'jpeg-mpf' } : null;
}

// Every extra image in the JPEG with a readable kind:
// 'depth', 'HDR gain map', 'matte' or 'other'. Used for the depth lookup and
// to tell the user what a file contains when no depth is found.
export function jpegExtras(buffer) {
  const b = new Uint8Array(buffer);
  if (b[0] !== 0xFF || b[1] !== 0xD8) return [];               // not a JPEG

  // Walk the marker segments of the main image looking for APP2 "MPF\0".
  let p = 2;
  while (p + 4 < b.length && b[p] === 0xFF) {
    const marker = b[p + 1];
    if (marker === 0xDA) break;                               // start of scan, headers over
    const len = (b[p + 2] << 8) | b[p + 3];
    if (marker === 0xE2 && b[p + 4] === 0x4D && b[p + 5] === 0x50 && b[p + 6] === 0x46 && b[p + 7] === 0) {
      return fromMPF(b, p + 8);
    }
    p += 2 + len;
  }
  return [];
}

function fromMPF(b, tiff) {
  // MPF is a small TIFF structure; offsets are relative to `tiff`.
  const le = b[tiff] === 0x49;
  const u16 = o => le ? b[o] | b[o + 1] << 8 : b[o] << 8 | b[o + 1];
  const u32 = o => (le ? (b[o] | b[o + 1] << 8 | b[o + 2] << 16 | b[o + 3] << 24)
                       : (b[o] << 24 | b[o + 1] << 16 | b[o + 2] << 8 | b[o + 3])) >>> 0;
  const ifd = tiff + u32(tiff + 4);
  const n = u16(ifd);
  let entries = 0, count = 0;
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12, tag = u16(e);
    if (tag === 0xB002) { count = u32(e + 4) / 16; entries = tiff + u32(e + 8); }   // MP Entry table
  }
  if (!entries) return [];

  // Entry 0 is the main image; the others are the extras.
  const out = [];
  for (let i = 1; i < count; i++) {
    const e = entries + i * 16, size = u32(e + 4), off = tiff + u32(e + 8);
    if (off + size > b.length) continue;
    const img = b.subarray(off, off + size);
    const head = new TextDecoder('latin1').decode(img.subarray(0, Math.min(size, 65536)));
    out.push({ img, kind: kindOf(head) });
  }
  return out;
}

// Apple describes all extras with the same "apdi" XMP namespace, so the
// AuxiliaryImageType value decides. It is written either as an element
// (<apdi:AuxiliaryImageType>disparity</...>) or as an attribute (="disparity").
// The HDR gain map looks like a grey copy of the photo and must never be
// taken for depth.
function kindOf(xmp) {
  const m = xmp.match(/AuxiliaryImageType(?:>|="|=')([^<"']*)/);
  const t = m ? m[1] : '';
  if (/gainmap/i.test(t) || (!m && /HDRGainMap/i.test(xmp))) return 'HDR gain map';
  if (/matte/i.test(t)) return 'matte';
  if (/depth|disparity/i.test(t)) return 'depth';
  if (!m && /depthData:/i.test(xmp) && !/matte/i.test(xmp)) return 'depth';
  return 'other';
}
