// Depth-based lens blur (bokeh) on the GPU with WebGL.
// For every output pixel we look at samples spread over the shape of the
// aperture (circle, hexagon, heart, star...). A sample contributes if its own
// circle of confusion is large enough to reach this pixel ("scatter as gather").
// Bright samples get extra weight so highlights bloom into visible shapes.

const MAX_SAMPLES = 160;

// Point tests for each aperture shape, in a unit square [-1,1].
const shapes = {
  circle: (x, y) => x * x + y * y <= 1,
  hexagon: (x, y) => {
    const ax = Math.abs(x), ay = Math.abs(y);
    return ay <= 0.866 && ay * 0.5 + ax * 0.866 <= 0.866;
  },
  heart: (x, y) => {
    // Classic implicit heart curve, flipped so the point is at the bottom.
    const X = x * 1.15, Y = -y * 1.15 + 0.25;
    const a = X * X + Y * Y - 1;
    return a * a * a - X * X * Y * Y * Y <= 0;
  },
  star: (x, y) => {
    // Five-pointed star with straight edges: fold the angle into one half-arm,
    // then compare the radius with the edge running from tip (r=1) to valley.
    const r = Math.hypot(x, y), k = Math.PI / 5, inner = 0.45;
    let m = ((Math.atan2(x, -y) % (2 * k)) + 2 * k) % (2 * k);
    if (m > k) m = 2 * k - m;
    const bx = inner * Math.cos(k), by = inner * Math.sin(k);
    return r <= 1 / (Math.cos(m) - Math.sin(m) * (bx - 1) / by);
  },
  cateye: (x, y) => x * x + y * y <= 1 && (x - 0.45) * (x - 0.45) + y * y <= 1,
};

// Spread sample points evenly inside the shape (Vogel spiral, then filtered).
function kernel(name) {
  const test = shapes[name] || shapes.circle;
  const golden = Math.PI * (3 - Math.sqrt(5));
  // Fill the unit disc with `total` spiral points and keep those inside the
  // shape. Grow `total` until the shape holds about as many as the shader takes.
  let best = null;
  for (let total = 140; total < 1200; total += 20) {
    const pts = [];
    for (let i = 0; i < total; i++) {
      const r = Math.sqrt((i + 0.5) / total), a = i * golden;
      const x = r * Math.cos(a), y = r * Math.sin(a);
      if (test(x, y)) pts.push(x, y);
    }
    if (pts.length / 2 > MAX_SAMPLES) break;
    best = pts;
  }
  return new Float32Array(best);
}

const VS = `attribute vec2 p; varying vec2 uv;
void main(){ uv = p * 0.5 + 0.5; uv.y = 1.0 - uv.y; gl_Position = vec4(p, 0.0, 1.0); }`;

const FS = `precision highp float;
varying vec2 uv;
uniform sampler2D img, dep;
uniform vec2 res;           // output size in pixels
uniform float focus;        // depth value that stays sharp (0..1)
uniform float maxR;         // largest blur radius in pixels
uniform float hi;           // highlight boost
uniform int n;              // number of kernel points
uniform vec2 pts[${MAX_SAMPLES}];

float coc(float d){ return abs(d - focus) * maxR; }

void main(){
  float d0 = texture2D(dep, uv).r;
  float c0 = coc(d0);
  vec4 acc = vec4(0.0);
  for (int i = 0; i < ${MAX_SAMPLES}; i++) {
    if (i >= n) break;
    vec2 off = pts[i] * maxR;
    // Minus: a bright point at P spreads to P + shape, so pixel X gathers from X - shape.
    vec2 s = uv - off / res;
    float ds = texture2D(dep, s).r;
    float cs = coc(ds);
    // A sample behind an in-focus pixel must not smear over it.
    if (ds < d0) cs = min(cs, c0);
    float dist = length(off);
    float cover = clamp(cs - dist + 1.0, 0.0, 1.0);       // does its disc reach us?
    vec3 col = texture2D(img, s).rgb;
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    float w = cover / max(cs * cs, 1.0) * (1.0 + hi * pow(lum, 8.0) * 12.0);
    acc += vec4(col * w, w);
  }
  vec3 self = texture2D(img, uv).rgb;
  float ws = 1.0 / max(c0 * c0, 1.0);
  acc += vec4(self * ws, ws);
  gl_FragColor = vec4(acc.rgb / acc.a, 1.0);
}`;

export class Bokeh {
  constructor() {
    this.canvas = document.createElement('canvas');
    const gl = this.gl = this.canvas.getContext('webgl', { preserveDrawingBuffer: true, premultipliedAlpha: false });
    if (!gl) throw Error('WebGL not available');
    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
      return s;
    };
    const pr = this.prog = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(pr));
    gl.useProgram(pr);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(pr, 'p');
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.u = name => gl.getUniformLocation(pr, name);
    this.imgTex = this.tex(0); this.depTex = this.tex(1);
    gl.uniform1i(this.u('img'), 0); gl.uniform1i(this.u('dep'), 1);
    this.shapeName = null;
  }

  tex(unit) {
    const gl = this.gl, t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
      [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }

  // Upload a new photo (canvas) and its depth map (Float32 0..1, w x h).
  setImage(photo, depth, w, h) {
    const gl = this.gl;
    // Keep the output at a size every iPhone GPU handles comfortably.
    const s = Math.min(1, 3000 / Math.max(photo.width, photo.height));
    this.canvas.width = Math.round(photo.width * s); this.canvas.height = Math.round(photo.height * s);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.imgTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, photo);
    const bytes = new Uint8Array(w * h);
    for (let i = 0; i < bytes.length; i++) bytes[i] = depth[i] * 255;
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.depTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, w, h, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, bytes);
  }

  // amount: 0..1 slider value, focus: depth 0..1, shape: key of `shapes`.
  render(amount, focus, shape, highlights = 1) {
    const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
    if (shape !== this.shapeName) {
      const k = kernel(shape);
      gl.uniform2fv(this.u('pts'), padded(k));
      gl.uniform1i(this.u('n'), k.length / 2);
      this.shapeName = shape;
    }
    gl.viewport(0, 0, W, H);
    gl.uniform2f(this.u('res'), W, H);
    gl.uniform1f(this.u('focus'), focus);
    gl.uniform1f(this.u('maxR'), amount * Math.max(W, H) * 0.035);
    gl.uniform1f(this.u('hi'), highlights);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    return this.canvas;
  }
}

function padded(k) {
  const a = new Float32Array(MAX_SAMPLES * 2); a.set(k); return a;
}

export const SHAPES = ['circle', 'hexagon', 'heart', 'star', 'cateye'];
