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
//   rimF      : rim used in front of the focus plane. Under-corrected spherical
//               aberration gives bright-ringed discs behind focus and soft,
//               creamy ones in front; rimF lets the two sides differ.
//   ring      : how thin the bright rim is (2 = broad, 8 = thin soap bubble)
//   glint     : gain (x) for small isolated highlights (sparkles, dew),
//               so they bloom into full discs the way real specular points do
//   haze      : veiling glow over the whole frame, like an old uncoated lens
//   squeeze   : anamorphic oval bokeh; discs are this many times taller than wide
//   streak    : anamorphic flare; bright points throw thin blue horizontal lines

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

const BASE = { swirl: 0, ring: 2, glint: 0, haze: 0, squeeze: 1, streak: 0 };
export const CHARACTERS = {
  modern: { ...BASE, rim: 0.15, rimF: 0.15 },                 // clean, evenly lit discs
  creamy: { ...BASE, rim: -0.85, rimF: -0.85 },               // soft-edged, smooth backgrounds
  bubble: { ...BASE, rim: 0.9, rimF: 0.9, ring: 5 },          // bright-ringed soap bubbles
  swirly: { ...BASE, rim: 0.35, rimF: 0.35, swirl: 0.55 },    // cat-eye discs swirling around the centre
  // Old manual-focus lens wide open: thin bright rings behind focus, soft blur
  // in front, mild cat-eye toward the corners, glowing sparkles and some haze.
  vintage: { ...BASE, rim: 0.9, rimF: -0.6, ring: 4, swirl: 0.3, glint: 60, haze: 0.15 },
  // Cinema anamorphic lens: oval discs about 1.8x taller than wide, bright
  // points bloom and throw blue horizontal streaks, slight veiling glow.
  anamorphic: { ...BASE, rim: 0.3, rimF: 0.1, ring: 3, glint: 30, haze: 0.06, squeeze: 1.8, streak: 1 },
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
  float mean = acc / wsum;
  // At an object edge (hair against a far wall) the average above gives an
  // in-between depth that belongs to nothing. The blur then treats that band
  // as a separate layer floating between subject and background and smears
  // it outwards: a noisy, ghostly fringe around hair. So where the texels
  // split into a clearly near and a clearly far group, take the group with
  // more weight (better colour match) instead of the average. Smooth depth
  // changes (a floor, a wall at an angle) have no such split and keep the mean.
  float hiA = 0.0, hiW = 0.0, loA = 0.0, loW = 0.0;
  for (int j = -2; j <= 3; j++) for (int i = -2; i <= 3; i++) {
    vec2 k = base + vec2(float(i), float(j));
    vec2 q = (k + 0.5) / lowRes;
    vec2 dd = k - p;
    vec3 dc = texture2D(small, q).rgb - c0;
    float w = exp(-dot(dd, dd) / 2.88) * exp(-dot(dc, dc) / 0.0128) + 1e-5;
    float d = texture2D(dep, q).r;
    if (d > mean) { hiA += d * w; hiW += w; } else { loA += d * w; loW += w; }
  }
  float hi = hiW > 0.0 ? hiA / hiW : mean, lo = loW > 0.0 ? loA / loW : mean;
  // Soft choice where both groups match about equally (anti-aliased edge).
  float snapped = mix(lo, hi, smoothstep(0.35, 0.65, hiW / (hiW + loW)));
  float split = smoothstep(0.04, 0.12, hi - lo);
  gl_FragColor = vec4(mix(mean, snapped, split), 0.0, 0.0, 1.0);
}`;

// Once per photo at blur resolution: copy the colour and mark small isolated
// highlights in alpha: bright, and clearly brighter than EVERY point on a ring
// around them. Comparing with the brightest ring point (not the average) means
// the bright side of an edge (glasses rims, glossy fabric, a sunlit hat edge)
// is not taken for a sparkle; only points surrounded by darker pixels are.
// Large bright areas such as snow or sky are not marked, so they do not glow.
const SPEC_FS = COMMON + `
uniform sampler2D img;
uniform vec2 res;
float L(vec2 q){ return dot(texture2D(img, q).rgb, vec3(0.299, 0.587, 0.114)); }
void main(){
  vec2 t = fb(uv);
  vec3 c = texture2D(img, t).rgb;
  float l = dot(c, vec3(0.299, 0.587, 0.114)), ring = 0.0;
  for (int i = 0; i < 12; i++) {
    float a = float(i) * 0.5235988;
    ring = max(ring, L(t + vec2(cos(a), sin(a)) * 3.0 / res));
  }
  float spec = smoothstep(0.7, 0.95, l) * smoothstep(0.05, 0.15, l - ring);
  gl_FragColor = vec4(c, spec);
}`;

// Second step: spread each marked sparkle over a small Gaussian footprint
// (energy kept, x4 for 8-bit precision). The blur pass only takes 160 samples,
// so a one-pixel sparkle would otherwise turn into a speckled, grainy disc.
const SPREAD_FS = COMMON + `
uniform sampler2D img, mask;
uniform vec2 res;
void main(){
  vec2 t = fb(uv);
  float acc = 0.0;
  for (int j = -3; j <= 3; j++) for (int i = -3; i <= 3; i++) {
    vec2 o = vec2(float(i), float(j));
    acc += texture2D(mask, t + o / res).a * exp(-dot(o, o) / 8.0) / 25.13;   // sigma 2 px
  }
  gl_FragColor = vec4(texture2D(img, t).rgb, min(1.0, acc * 4.0));
}`;

// Anamorphic streaks, built in two passes at blur resolution: a short
// horizontal smear (step 1 px) and then a long one (step 24 px) of the first
// result. Together they give a continuous line, fading over ~100 px, from each
// small bright point, without the dashes a single sparse pass leaves.
// The first pass takes only sparkles that are out of focus (blur of 4+ px),
// so shiny in-focus details such as a buckle never draw lines across the subject.
const STREAK_FS = COMMON + `
uniform sampler2D src, dep;
uniform vec2 res;
uniform float stepPx, fall, gain, fromAlpha, focus, maxR;
void main(){
  vec2 t = fb(uv);
  float acc = 0.0;
  for (int i = -31; i <= 31; i++) {
    vec2 q = t + vec2(float(i) * stepPx / res.x, 0.0);
    vec4 v = texture2D(src, q);
    float x = fromAlpha > 0.5 ? v.a * smoothstep(4.0, 10.0, abs(texture2D(dep, q).r - focus) * maxR) : v.r;
    acc += x * exp(-abs(float(i)) / fall);
  }
  gl_FragColor = vec4(min(1.0, acc * gain), 0.0, 0.0, 1.0);
}`;

const BLUR_FS = COMMON + `
uniform sampler2D img, dep, tiles;
uniform vec2 res;
uniform float maxR, focus, hi, blades, roundness, rim, rimF, ring, swirl, glint, squeeze;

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
  float d0 = texture2D(dep,t).r;
  float c0 = abs(d0-focus)*maxR;
  float R = min(maxR, max(texture2D(tiles,t).r*maxR,c0)+1.0);
  vec3 center = lin(texture2D(img,t).rgb);
  if(maxR<0.5 || R<0.5){ gl_FragColor=vec4(0.0); return; }

  // Local surface, occluding foreground and disoccluded background.
  // Normalized aperture integrals in linear light.
  float rot=hash(t*res)*6.2831853;
  float area=R*R/${N}.0;
  float localR=max(c0,0.65);
  float localSeed=min(1.0,area/(localR*localR));
  vec4 localAcc=vec4(center*localSeed,localSeed);
  // Coverage of this pixel by its own surface, without the rim shading, so a
  // bright-ringed look does not make the inside of blurred objects see-through.
  float localCov=localSeed;
  vec4 fgAcc=vec4(0.0), backAcc=vec4(0.0);
  // Which samples count as the same surface. A sharp pixel only mixes with
  // samples at almost its own depth, so the background never bleeds onto it.
  // The more a pixel is blurred, the wider this band gets: a real lens mixes
  // sky and sea, or sea and pier, once both are well out of focus, instead of
  // blurring each one separately with a hard line between them.
  float tolerance=max(0.008,1.5/max(maxR,1.0))+0.35*abs(d0-focus);
  for(int i=0;i<${N};i++){
    float fi=float(i);
    float r=sqrt((fi+0.5)/${N}.0);
    float a=fi*2.3999632+rot;
    vec2 off=vec2(cos(a),sin(a))*r*R;
    vec2 q=clamp(t-off/res,0.0,1.0);
    float ds=texture2D(dep,q).r;
    float cs=abs(ds-focus)*maxR;
    float front=smoothstep(tolerance,2.0*tolerance,ds-d0);
    float behind=smoothstep(tolerance,2.0*tolerance,d0-ds);
    float same=1.0-max(front,behind);
    vec4 src=texture2D(img,q);
    vec3 col=lin(src.rgb);
    // Light disc brightness ("hi", the Light discs slider, 0..3).
    // A photo stores a lamp and a white wall both as plain white, so the real
    // brightness of highlights is lost. Out-of-focus samples near white get
    // their light multiplied back (up to 10x at the top of the slider), and
    // isolated sparkles (alpha of the spec pass) get a much larger boost.
    // Only for samples that are themselves out of focus: a sharp highlight
    // stays as it is, so in-focus faces and edges get no extra light.
    float p=max(col.r,max(col.g,col.b));
    float defocus=smoothstep(4.0,10.0,cs);
    // Large bright surfaces (a white bird, a sunlit wall) get only a quarter
    // of the boost; small light points (src.a, the spread sparkle mask) get all of it.
    col *= 1.0+hi*3.0*defocus*smoothstep(0.8,1.0,p)*mix(0.25,1.0,min(1.0,src.a*4.0));
    // Spread sparkle energy (alpha / 4) adds light, tinted a little by the local colour.
    col += (hi*25.0+glint)*defocus*src.a*0.25*mix(vec3(1.0),col/max(p,0.05),0.4);
    float radius=max(cs,0.65);
    vec2 pn=off/radius;
    // Anamorphic: the aperture is an upright oval, narrower by "squeeze".
    vec2 pe=vec2(pn.x*squeeze,pn.y);
    float edge=edgeR(pe);
    float rr=length(pe);
    float cover=clamp((edge-rr)*radius+0.5,0.0,1.0);
    cover*=clamp((1.0-length(pn+(q-0.5)*2.0*swirl))*radius+0.5,0.0,1.0);
    float rs=ds<focus?rim:rimF;            // behind focus vs in front of it
    float shade=max(0.05,1.0+rs*(2.0*pow(min(rr/edge,1.0),ring)-1.0));
    // Approximate aperture area normalization, including polygon area.
    float polygon=blades>2.5?sin(6.2831853/blades)*blades/6.2831853:1.0;
    float norm=mix(polygon,1.0,roundness);
    // An oval has 1/squeeze of the circle's area, so each covered sample counts more.
    float w=area*cover*shade*squeeze/(radius*radius*max(norm,0.4));
    localAcc+=vec4(col,1.0)*w*same;
    localCov+=area*cover*squeeze/(radius*radius*max(norm,0.4))*same;
    fgAcc+=vec4(col,1.0)*w*front*smoothstep(0.5,1.5,cs);
    // Approximate unavailable background behind a defocused near edge.
    float fillR=max(c0,radius);
    float fill=clamp(1.0-length(off)/max(fillR,0.65),0.0,1.0);
    backAcc+=vec4(col,1.0)*area*fill*behind/(fillR*fillR);
  }
  vec3 local=localAcc.rgb/max(localAcc.a,0.00001);
  // How much this pixel is blurred. One blur pixel covers about 2x2 texels of
  // the edge-refined depth, and around fine hair those texels flip between
  // hair and background. Reading only the centre made neighbouring pixels
  // either fully sharp or fully blurred: a dotted, noisy fringe. Averaging
  // over the footprint gives a soft partial blur there instead.
  vec2 hp=0.5/res;
  float localMix=0.2*(smoothstep(0.5,2.0,c0)
    +smoothstep(0.5,2.0,abs(texture2D(dep,t+vec2(-hp.x,-hp.y)).r-focus)*maxR)
    +smoothstep(0.5,2.0,abs(texture2D(dep,t+vec2( hp.x,-hp.y)).r-focus)*maxR)
    +smoothstep(0.5,2.0,abs(texture2D(dep,t+vec2(-hp.x, hp.y)).r-focus)*maxR)
    +smoothstep(0.5,2.0,abs(texture2D(dep,t+vec2( hp.x, hp.y)).r-focus)*maxR));
  // Where this surface only partly covers the pixel (the soft edge of a blurred
  // object), let what lies behind it show through. Applies on both sides of
  // focus, so blurred background objects (a gull, a pier) get soft outlines
  // instead of looking cut out. Sharp pixels are untouched (localMix is 0).
  if(backAcc.a>0.00001){
    float uncovered=clamp(1.0-localCov,0.0,1.0)*localMix;
    local=mix(local,backAcc.rgb/backAcc.a,uncovered);
  }
  float fgMix=clamp(fgAcc.a,0.0,1.0);
  vec3 fg=fgAcc.rgb/max(fgAcc.a,0.00001);
  float alpha=fgMix+(1.0-fgMix)*localMix;
  vec3 blurred=(fg*fgMix+local*localMix*(1.0-fgMix))/max(alpha,0.00001);
  // Alpha stores how much this pixel is blurred; RGB stores the blurred
  // linear-light colour premultiplied by alpha. Premultiplied, sharp pixels
  // (alpha 0) add nothing when the composite scales this buffer up, so the
  // hair colour of a sharp edge pixel does not bleed into its blurred
  // neighbours as blotches.
  gl_FragColor=vec4(clamp(blurred,0.0,1.0)*alpha,alpha);
}`;

// The composite can draw one horizontal band of the image at a time
// (band = top, height as fractions), so big exports never need a huge canvas.
// Focus peaking: where the photo has fine detail and the pixel is in focus,
// paint it red, like the peaking overlay on a mirrorless camera.
const COMP_FS = COMMON + `
uniform sampler2D img, dep, blur, small, spec;
uniform float maxR, focus, peak, haze, fade, streak;   // maxR in output pixels, peak and fade 0 or 1
uniform vec2 band, px;             // px = one output pixel in uv units
uniform vec2 blurRes;              // size of the blur buffer in pixels
uniform float toBlur;              // blur buffer pixels per output pixel
float luma(vec2 p){ return dot(texture2D(img, p).rgb, vec3(0.299, 0.587, 0.114)); }
// Blur amount 0..1 from the edge-refined depth at one point (same curve as the blur pass).
float mixAt(vec2 p){ return smoothstep(0.5, 2.0, abs(texture2D(dep, p).r - focus) * maxR * toBlur); }
void main(){
  vec2 t = vec2(uv.x, band.x + uv.y * band.y);
  vec3 sharp = texture2D(img, t).rgb;
  vec4 b = texture2D(blur, t);
  float c0 = abs(texture2D(dep, t).r - focus) * maxR;
  float m = b.a;
  // The blur buffer is coarser than the output, so on its own it can only make
  // a soft band where fine hair meets the background, and that band shows the
  // sharp background and its noise at half strength. Add back the fine detail
  // of the sharp/blur decision from the full-detail depth: this pixel's value
  // minus the average over one blur pixel. Hair strands stay sharp, the gaps
  // between them get the blur.
  vec2 hp = 0.5 / blurRes;
  float mc = mixAt(t);
  float ma = 0.2 * (mc + mixAt(t + vec2(-hp.x, -hp.y)) + mixAt(t + vec2(hp.x, -hp.y))
                       + mixAt(t + vec2(-hp.x, hp.y)) + mixAt(t + vec2(hp.x, hp.y)));
  m = clamp(m + mc - ma, 0.0, 1.0);
  // Un-premultiply the blurred colour. Where the buffer has almost no blur
  // (alpha near 0) there is no blurred colour to use, so stay with the photo.
  vec3 sl = pow(sharp, vec3(2.2));
  vec3 bc = mix(sl, b.rgb / max(b.a, 0.004), smoothstep(0.0, 0.03, b.a));
  vec3 lc = mix(sl, bc, m);
  if (haze > 0.0) {
    // Veiling glow: a wide soft blur of the frame added on top in linear light,
    // weighted toward bright areas, while the image itself loses some contrast.
    vec3 g = vec3(0.0);
    for (int i = 0; i < 12; i++) {
      float a = float(i) * 2.3999632, r = 0.012 + 0.03 * float(i) / 11.0;
      g += pow(texture2D(small, t + vec2(cos(a), sin(a) * px.x / px.y) * r).rgb, vec3(2.2));
    }
    g /= 12.0;
    // Glow comes from the bright parts of the surroundings only, so a face next
    // to a bright sky gets a soft halo instead of being washed over.
    float gl = dot(g, vec3(0.299, 0.587, 0.114));
    lc = lc * (1.0 - 0.15 * haze) + g * haze * 1.2 * smoothstep(0.35, 0.9, gl);
  }
  if (streak > 0.0) {
    // Anamorphic flare: the streak texture (see STREAK_FS), tinted blue like
    // the coatings on cinema anamorphics, added as light.
    lc += streak * 0.3 * texture2D(spec, t).r * vec3(0.35, 0.6, 1.0);
  }
  vec3 col = pow(clamp(lc,0.0,1.0),vec3(1.0/2.2));
  if (fade > 0.5) {
    // Warm, faded film look: a little less saturation, lifted warm blacks,
    // highlights pulled down and blue reduced, like old colour negative stock.
    float l = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(l), col, 0.78);
    // Warmth fades out toward the highlights so whites (snow, sky) stay near neutral.
    vec3 gain = mix(vec3(0.95, 0.89, 0.76), vec3(0.93, 0.92, 0.89), smoothstep(0.45, 0.95, l));
    col = vec3(0.07, 0.055, 0.035) + col * gain;
  }
  if (peak > 0.5) {
    // Sobel edge strength of the sharp photo, kept only where the lens is in focus.
    float tl = luma(t + px * vec2(-1.0, -1.0)), tc = luma(t + px * vec2(0.0, -1.0)), tr = luma(t + px * vec2(1.0, -1.0));
    float ml = luma(t + px * vec2(-1.0, 0.0)),                                       mr = luma(t + px * vec2(1.0, 0.0));
    float bl = luma(t + px * vec2(-1.0, 1.0)), bc = luma(t + px * vec2(0.0, 1.0)), br = luma(t + px * vec2(1.0, 1.0));
    float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
    float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
    float edge = smoothstep(0.25, 0.6, length(vec2(gx, gy)));
    float inFocus = 1.0 - smoothstep(0.6, 1.8, max(c0, b.a * 3.0));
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
    this.specP = this.program(SPEC_FS);
    this.spreadP = this.program(SPREAD_FS);
    this.streakP = this.program(STREAK_FS);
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
    this.maskT = this.target(bw, bh);
    this.specT = this.target(bw, bh);
    this.draw(this.specP, this.maskT, { img: this.smallTex }, { res: [bw, bh] });
    this.draw(this.spreadP, this.specT, { img: this.smallTex, mask: this.maskT.tex }, { res: [bw, bh] });
    // Streak textures for the anamorphic look, drawn in prepare().
    this.streakA = this.target(bw, bh);
    this.streakB = this.target(bw, bh);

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
  prepare(amount, focus, blades, roundness, highlights = 0, character = CHARACTERS.modern) {
    const b = this.blurT;
    // Relative disparity is proportional to inverse distance; aperture diameter
    // scales with 1/f-number. Calibrated metric distance is not available.
    const fNumber = 16 * Math.pow(1.4 / 16, amount);
    const frac = 0.06 * (1/fNumber - 1/16) / (1/1.4 - 1/16);      // largest blur = 6% of the long side
    const maxRb = frac * Math.max(b.w, b.h);
    const common = { focus, res: [b.w, b.h], maxR: maxRb };
    this.draw(this.tile, this.tiles, { dep: this.refT.tex }, { ...common, tile: this.tileSize });
    this.draw(this.blurP, b, { img: this.specT.tex, dep: this.refT.tex, tiles: this.tiles.tex }, {
      ...common, hi: highlights, blades, roundness, rim: character.rim, rimF: character.rimF ?? character.rim,
      ring: character.ring ?? 2, swirl: character.swirl, glint: character.glint ?? 0,
      squeeze: character.squeeze ?? 1,
    });
    const streak = character.streak ?? 0;
    if (streak > 0) {
      const sr = [b.w, b.h];
      this.draw(this.streakP, this.streakA, { src: this.specT.tex, dep: this.refT.tex }, { res: sr, stepPx: 1, fall: 16, gain: 0.25, fromAlpha: 1, focus, maxR: maxRb });
      this.draw(this.streakP, this.streakB, { src: this.streakA.tex, dep: this.refT.tex }, { res: sr, stepPx: 24, fall: 3, gain: 0.6, fromAlpha: 0, focus, maxR: maxRb });
    }
    this.state = { focus, frac, haze: character.haze ?? 0, streak };
  }

  // Draw rows y0..y0+bandH of an outW x outH result into this.canvas (outW x bandH).
  composite(outW, outH, y0 = 0, bandH = outH, peak = false) {
    if (this.canvas.width !== outW || this.canvas.height !== bandH) { this.canvas.width = outW; this.canvas.height = bandH; }
    const { focus, frac, haze, streak } = this.state, fade = this.fade ? 1 : 0;
    this.draw(this.comp, null, { img: this.fullTex, dep: this.refT.tex, blur: this.blurT.tex, small: this.smallTex, spec: this.streakB.tex }, {
      focus, maxR: frac * Math.max(outW, outH), peak: peak ? 1 : 0, haze, fade, streak,
      band: [y0 / outH, bandH / outH], px: [1 / outW, 1 / outH],
      blurRes: [this.blurT.w, this.blurT.h], toBlur: this.blurT.w / outW,
    });
    return this.canvas;
  }

  // fade: set true for the warm, faded colour grade (applies to preview and export).
  // Shrink the output canvas to free GPU memory after a big export.
  release() { this.canvas.width = this.canvas.height = 1; }
}
