// Find a depth/disparity map embedded in an iPhone Portrait JPEG.
// Apple stores extra images (depth, mattes) after the main JPEG using the
// CIPA Multi-Picture Format (MPF, APP2 "MPF\0"). Each extra image carries XMP
// describing what it is; depth maps reference Apple's depthData namespace.

export function depthJPEG(buffer) {
  const b = new Uint8Array(buffer);
  if (b[0] !== 0xFF || b[1] !== 0xD8) return null;           // not a JPEG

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
  return null;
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
  if (!entries) return null;

  // Entry 0 is the main image; check the others for depth XMP.
  // Apple stores several extra images here (HDR gain map, mattes, depth), all
  // described with the same "apdi" XMP namespace. Only the image whose
  // AuxiliaryImageType says depth or disparity is the depth map. The HDR gain
  // map in particular looks like a grey copy of the photo and must be skipped.
  for (let i = 1; i < count; i++) {
    const e = entries + i * 16, size = u32(e + 4), off = tiff + u32(e + 8);
    if (off + size > b.length) continue;
    const img = b.subarray(off, off + size);
    const head = new TextDecoder('latin1').decode(img.subarray(0, Math.min(size, 65536)));
    if (isDepthXMP(head)) return { blob: new Blob([img], { type: 'image/jpeg' }), urn: 'jpeg-mpf' };
  }
  return null;
}

// The AuxiliaryImageType value, written either as an element
// (<apdi:AuxiliaryImageType>disparity</...>) or as an attribute (="disparity").
function isDepthXMP(xmp) {
  const m = xmp.match(/AuxiliaryImageType(?:>|="|=')([^<"']*)/);
  if (m) return /depth|disparity/i.test(m[1]) && !/matte|gainmap/i.test(m[1]);
  // No type given: accept only Apple's depthData description, never mattes or gain maps.
  return /depthData:/i.test(xmp) && !/matte|gainmap|HDRGainMap/i.test(xmp);
}
