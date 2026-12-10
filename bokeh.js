// Depth-based lens blur (bokeh) on the GPU with WebGL.
//
// Three passes:
//   0. Refine     : once per photo, upscale the low-resolution depth map with
//                   the photo as a guide (joint bilateral upsampling), so depth
//                   edges follow the real object outlines instead of being smeared.
//   1. Tile pass  : for small screen tiles, find the largest blur radius nearby.
//                   That sets how far each pixel has to look for light.
//   2. Blur pass  : at reduced resolution, every pixel gathers samples from a
//                   disc around it. A sample adds light only if the pixel falls
//                   inside that sample's own aperture shape (blades, roundness,
//                   cat-eye), scaled by the sample's own blur size. Colours are
//                   handled in linear light so highlights bloom like real bokeh.
//   3. Composite  : at full resolution, sharp pixels stay sharp and blurred
//                   areas take the blurred result.
//
// "Lens character" changes how light is spread inside each bokeh disc:
//   rim   > 0 : bright outline (soap-bubble lenses like the Trioplan)
//   rim   < 0 : bright centre, soft edge (apodization / "creamy" lenses)
//   swirl > 0 : cat-eye discs toward the frame edges (swirly lenses like the Helios 44)

const N = 160;                // samples per pixel in the blur pass
const BLUR_RES = 960;         // long side of the blur buffer in pixels
const REFINE_RES = 2048;      // long side of the edge-refined depth map

// Aperture outline used by the on-screen preview. Same maths as the shader.
export function aperture(blades, roundness) {
  if (blades < 3) return (x, y) => x * x + y * y <= 1;
  const seg = 2 * Math.PI / blades, half = seg / 2;
  return (x, y) => {
    const r = Math.hypot(x, y);
    const m = ((Math.atan2(x, -y) % seg) + seg) % seg - half;
    const edge = Math.cos(half) / Math.cos(m);
    return r <= edge + (1 - edge) * roundness;
  };
}

export const CHARACTERS = {
  modern: { rim: 0.15, swirl: 0 },     // clean, evenly lit discs
  creamy: { rim: -0.85, swirl: 0 },    // soft-edged, smooth backgrounds
  bubble: { rim: 0.9, swirl: 0 },      // bright-ringed soap bubbles
  swirly: { rim: 0.35, swirl: 0.55 },  // cat-eye discs swirling around the centre
};

// ---------- Shaders ----------
const VS = `attribute vec2 p; varying vec2 uv;
void main(){ uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); gl_Position = vec4(p, 0.0, 1.0); }`;

// Passes that render into a texture compute at image position t = fb(uv), so
// those textures end up stored in normal image order and are read with plain uv.
const COMMON = `precision highp float;
varying vec2 uv;
vec2 fb(vec2 t){ return vec2(t.x, 1.0 - t.y); }
`;

const TILE_FS = COMMON + `
uniform sampler2D dep;
uniform vec2 res;        // blur buffer size (px)
uniform float maxR, focus, tile;
void main(){
  vec2 c = fb(uv) * res;
  float half_ = tile * 0.5 + maxR;
  float m = 0.0;
  for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) {
    vec2 q = c + (vec2(float(i), float(j)) / 7.0 * 2.0 - 1.0) * half_;
    m = max(m, abs(texture2D(dep, clamp(q / res, 0.0, 1.0)).r - focus));
  }
  gl_FragColor = vec4(m, 0.0, 0.0, 1.0);
}`;

const REFINE_FS = COMMON + `
uniform sampler2D dep, img, small;
uniform vec2 lowRes;        // depth map size in texels
void main(){
  vec2 t = fb(uv);
  vec3 c0 = texture2D(img, t).rgb;          // colour of this pixel at full detail
  vec2 p = t * lowRes - 0.5;
  vec2 base = floor(p);
  float acc = 0.0, wsum = 0.0;
  // 6x6 neighbouring depth texels. Each one counts more when it is close and
  // when the photo colour there matches this pixel's colour (same object).
  for (int j = -2; j <= 3; j++) for (int i = -2; i <= 3; i++) {
    vec2 k = base + vec2(float(i), float(j));
    vec2 q = (k + 0.5) / lowRes;
    vec2 dd = k - p;
    float ws = exp(-dot(dd, dd) / 2.88);                 // spatial, sigma 1.2 texels
    vec3 dc = texture2D(small, q).rgb - c0;
    float wr = exp(-dot(dc, dc) / 0.0128);               // colour, sigma 0.08
    float w = ws * wr + 1e-5;
    acc += texture2D(dep, q).r * w; wsum += w;
  }
  gl_FragColor = vec4(acc / wsum, 0.0, 0.0, 1.0);
}`;

const BLUR_FS = COMMON + `
uniform sampler2D img, dep, tiles;
uniform vec2 res;
uniform float maxR, focus, hi, blades, roundness, rim, swirl;

// Distance from centre to the aperture edge in direction pn (unit disc = 1).
float edgeR(vec2 pn){
  if (blades < 2.5) return 1.0;
  float seg = 6.2831853 / blades;
  float m = mod(atan(pn.x, -pn.y), seg) - seg * 0.5;
  float e = cos(seg * 0.5) / cos(m);
  return e + (1.0 - e) * roundness;
}
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 lin(vec3 c){ return pow(c, vec3(2.2)); }

void main(){
  vec2 t = fb(uv);
  float d0 = texture2D(dep, t).r;
  float c0 = abs(d0 - focus) * maxR;
  float R = max(texture2D(tiles, t).r * maxR, c0);
  vec3 col0 = texture2D(img, t).rgb;
  if (R < 0.5) { gl_FragColor = vec4(col0, 0.0); return; }

  // Random rotation of the sampling spiral per pixel turns sampling patterns
  // into fine, film-like grain instead of visible dots.
  float rot = hash(t * res) * 6.2831853;
  float w0 = 1.0 / max(c0 * c0, 0.25);
  vec4 acc = vec4(lin(col0) * w0, w0);
  float cocSum = c0 * w0;
  // Separate near-field scattering from background blur. Coverage is the
  // integral of the foreground discs, not a hard depth-mask boundary.
  bool near0 = d0 > focus && c0 > 0.5;
  vec4 nearAcc = vec4(0.0);
  float nearCoverage = 0.0;
  if (near0) { acc = vec4(0.0); cocSum = 0.0; }

  for (int i = 0; i < ${N}; i++) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / ${N}.0);
    float a = fi * 2.3999632 + rot;
    vec2 off = vec2(cos(a), sin(a)) * r * R;
    vec2 s = t - off / res;
    float ds = texture2D(dep, s).r;
    float cs = abs(ds - focus) * maxR;
    bool nearSample = ds > focus && cs > 0.5;
    if (!nearSample && !near0 && ds < d0) cs = min(cs, c0);
    // For the background behind an out-of-focus foreground silhouette,
    // allow sharp background samples to supply the uncovered portion.
    if (near0 && !nearSample) cs = max(cs, max(c0, 1.0));
    if (cs < 0.5) continue;

    // Where does this pixel sit inside the sample's own bokeh disc?
    vec2 pn = off / cs;
    float rr = length(pn);
    float e = edgeR(pn);
    float cover = clamp((e - rr) * cs + 0.5, 0.0, 1.0);
    // Cat-eye: the disc is clipped by a second circle shifted toward the frame centre.
    vec2 q = (s - 0.5) * 2.0;
    cover *= clamp((1.0 - length(pn + q * swirl)) * cs + 0.5, 0.0, 1.0);
    if (cover <= 0.0) continue;

    float rp = rr / e;
    float shade = max(0.05, 1.0 + rim * (2.0 * rp * rp - 1.0));
    float w = cover * shade / (cs * cs);

    vec3 c = lin(texture2D(img, s).rgb);
    // Clipped highlights were brighter than the sensor could record: give them back energy.
    float peak = max(c.r, max(c.g, c.b));
    // Only near-clipped pixels (about 245+ of 255) are boosted, so white walls and paper stay put.
    c *= 1.0 + hi * 4.0 * smoothstep(0.85, 1.0, peak);
    if (nearSample) {
      nearAcc += vec4(c * w, w);
      nearCoverage += w * R * R / ${N}.0;
    } else {
      acc += vec4(c * w, w);
      cocSum += cs * w;
    }
  }
  vec3 base = acc.a > 0.00001 ? acc.rgb / acc.a : lin(col0);
  float coverage = clamp(nearCoverage, 0.0, 1.0);
  // Add a small centre contribution to avoid holes when the near blur is tiny.
  if (near0 && nearAcc.a < 0.00001) { nearAcc = vec4(lin(col0), 1.0); coverage = 1.0; }
  vec3 fg = nearAcc.a > 0.00001 ? nearAcc.rgb / nearAcc.a : base;
  vec3 outc = pow(clamp(mix(base, fg, coverage), 0.0, 1.0), vec3(1.0 / 2.2));
  float baseCoc = acc.a > 0.00001 ? cocSum / acc.a : c0;
  float effective = max(baseCoc, coverage > 0.0 ? 3.0 : 0.0);
  gl_FragColor = vec4(outc, clamp(effective / max(maxR, 0.001), 0.0, 1.0));
}`;

// The composite can draw one horizontal band of the image at a time
// (band = top, height as fractions), so big exports never need a huge canvas.
// Focus peaking: where the photo has fine detail and the pixel is in focus,
// paint it red, like the peaking overlay on a mirrorless camera.
const COMP_FS = COMMON + `
uniform sampler2D img, dep, blur;
uniform float maxR, focus, peak;   // maxR in output pixels, peak 0 or 1
uniform vec2 band, px;             // px = one output pixel in uv units
float luma(vec2 p){ return dot(texture2D(img, p).rgb, vec3(0.299, 0.587, 0.114)); }
void main(){
  vec2 t = vec2(uv.x, band.x + uv.y * band.y);
  vec3 sharp = texture2D(img, t).rgb;
  vec4 b = texture2D(blur, t);
  float c0 = abs(texture2D(dep, t).r - focus) * maxR;
  float m = smoothstep(0.7, 3.0, max(c0, b.a * maxR));
  vec3 col = mix(sharp, b.rgb, m);
  if (peak > 0.5) {
    // Sobel edge strength of the sharp photo, kept only where the lens is in focus.
    float tl = luma(t + px * vec2(-1.0, -1.0)), tc = luma(t + px * vec2(0.0, -1.0)), tr = luma(t + px * vec2(1.0, -1.0));
    float ml = luma(t + px * vec2(-1.0, 0.0)),                                       mr = luma(t + px * vec2(1.0, 0.0));
    float bl = luma(t + px * vec2(-1.0, 1.0)), bc = luma(t + px * vec2(0.0, 1.0)), br = luma(t + px * vec2(1.0, 1.0));
    float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
    float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
    float edge = smoothstep(0.25, 0.6, length(vec2(gx, gy)));
    float inFocus = 1.0 - smoothstep(0.6, 1.8, max(c0, b.a * maxR));
    col = mix(col, vec3(1.0, 0.15, 0.1), edge * inFocus);
  }
  gl_FragColor = vec4(col, 1.0);
}`;

export class Bokeh {
  constructor() {
    this.canvas = document.createElement('canvas');
    const gl = this.gl = this.canvas.getContext('webgl', { preserveDrawingBuffer: true, premultipliedAlpha: false });
    if (!gl) throw Error('WebGL not available');
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.tile = this.program(TILE_FS);
    this.blurP = this.program(BLUR_FS);
    this.comp = this.program(COMP_FS);
    this.refine = this.program(REFINE_FS);
    this.fullTex = this.texture(); this.smallTex = this.texture(); this.depTex = this.texture();
  }

  program(fs) {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
      return s;
    };
    const pr = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(pr));
    const loc = {};
    const n = gl.getProgramParameter(pr, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const u = gl.getActiveUniform(pr, i).name; loc[u] = gl.getUniformLocation(pr, u); }
    return { pr, loc, attr: gl.getAttribLocation(pr, 'p') };
  }

  texture() {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  // A texture we can render into.
  target(w, h) {
    const gl = this.gl, tex = this.texture();
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo, w, h };
  }

  // Upload a new photo (canvas) and its depth map (Float32 0..1, w x h).
  setImage(photo, depth, w, h) {
    const gl = this.gl;
    const sb = Math.min(1, BLUR_RES / Math.max(photo.width, photo.height));
    const bw = Math.round(photo.width * sb), bh = Math.round(photo.height * sb);

    // Downscaled copy for the blur pass (the browser filters it nicely).
    const small = document.createElement('canvas'); small.width = bw; small.height = bh;
    const sc = small.getContext('2d'); sc.imageSmoothingQuality = 'high'; sc.drawImage(photo, 0, 0, bw, bh);

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindTexture(gl.TEXTURE_2D, this.fullTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, photo);
    gl.bindTexture(gl.TEXTURE_2D, this.smallTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, small);
    const bytes = new Uint8Array(w * h);
    for (let i = 0; i < bytes.length; i++) bytes[i] = depth[i] * 255;
    gl.bindTexture(gl.TEXTURE_2D, this.depTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, w, h, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, bytes);

    this.tileSize = 16;
    this.tiles = this.target(Math.ceil(bw / this.tileSize), Math.ceil(bh / this.tileSize));
    this.blurT = this.target(bw, bh);

    // Edge-aware upsampled depth, computed once here because it does not depend on focus.
    const sr = Math.min(1, REFINE_RES / Math.max(photo.width, photo.height));
    this.refT = this.target(Math.round(photo.width * sr), Math.round(photo.height * sr));
    this.draw(this.refine, this.refT, { dep: this.depTex, img: this.fullTex, small: this.smallTex }, { lowRes: [w, h] });
  }

  draw(prog, target, textures, uniforms) {
    const gl = this.gl;
    gl.useProgram(prog.pr);
    gl.enableVertexAttribArray(prog.attr);
    gl.vertexAttribPointer(prog.attr, 2, gl.FLOAT, false, 0, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null);
    gl.viewport(0, 0, target ? target.w : this.canvas.width, target ? target.h : this.canvas.height);
    Object.entries(textures).forEach(([name, tex], i) => {
      gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(prog.loc[name], i);
    });
    for (const [name, v] of Object.entries(uniforms)) {
      if (!(name in prog.loc)) continue;
      Array.isArray(v) ? gl.uniform2f(prog.loc[name], v[0], v[1]) : gl.uniform1f(prog.loc[name], v);
    }
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  // amount 0..1, focus depth 0..1, blades 0 or 3..16, roundness 0..1,
  // highlights 0..3, character: one of CHARACTERS.
  // outW x outH: output size (screen size for preview, photo size for export).
  // Blur passes only; call before composite().
  prepare(amount, focus, blades, roundness, highlights = 1, character = CHARACTERS.modern) {
    const b = this.blurT, frac = amount * 0.06;      // largest blur = 6% of the long side
    const maxRb = frac * Math.max(b.w, b.h);
    const common = { focus, res: [b.w, b.h], maxR: maxRb };
    this.draw(this.tile, this.tiles, { dep: this.refT.tex }, { ...common, tile: this.tileSize });
    this.draw(this.blurP, b, { img: this.smallTex, dep: this.refT.tex, tiles: this.tiles.tex }, {
      ...common, hi: highlights, blades, roundness, rim: character.rim, swirl: character.swirl,
    });
    this.state = { focus, frac };
  }

  // Draw rows y0..y0+bandH of an outW x outH result into this.canvas (outW x bandH).
  composite(outW, outH, y0 = 0, bandH = outH, peak = false) {
    if (this.canvas.width !== outW || this.canvas.height !== bandH) { this.canvas.width = outW; this.canvas.height = bandH; }
    const { focus, frac } = this.state;
    this.draw(this.comp, null, { img: this.fullTex, dep: this.refT.tex, blur: this.blurT.tex }, {
      focus, maxR: frac * Math.max(outW, outH), peak: peak ? 1 : 0,
      band: [y0 / outH, bandH / outH], px: [1 / outW, 1 / outH],
    });
    return this.canvas;
  }

  // Shrink the output canvas to free GPU memory after a big export.
  release() { this.canvas.width = this.canvas.height = 1; }
}
