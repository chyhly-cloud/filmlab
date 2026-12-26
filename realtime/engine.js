/* filmlab 实时引擎 (T60)。物理与参考实现 filmlab/develop.py 相同, 每一级由 tools/realtime/bake.py 烘焙成表:
   照片 → 反解相机曲线 → 高光重建 → [曝光 → 光晕 → 显影 → 颗粒 → 扫描 → 冲印店定光 → 数字相纸] (方括号内在显卡上)。
   光晕只在换照片 / 胶片 / 画幅 / 光线时算一次 (FFT), 其余参数只重跑着色器。 */
"use strict";
const FilmEngine = (() => {
const LUMA = [0.2126, 0.7152, 0.0722], MID = 0.18;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const F32 = s => new Float32Array(bytes(s).buffer);
const U16 = s => new Uint16Array(bytes(s).buffer);
const h2f = (() => { const t = new Float32Array(65536); for (let h = 0; h < 65536; h++) { const s = h >> 15 ? -1 : 1, e = h >> 10 & 31, m = h & 1023;
  t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15); } return t; })();
const F16 = s => { const u = U16(s), f = new Float32Array(u.length); for (let i = 0; i < u.length; i++) f[i] = h2f[u[i]]; return f; };
const dec = v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
const interp = (x, xs, ys) => { const n = xs.length; if (x <= xs[0]) return ys[0]; if (x >= xs[n - 1]) return ys[n - 1];
  let a = 0, b = n - 1; while (b - a > 1) { const m = a + b >> 1; xs[m] <= x ? a = m : b = m; } return ys[a] + (ys[b] - ys[a]) * (x - xs[a]) / (xs[b] - xs[a]); };

/* ---------- 输入 ---------- */
function undevelop(cam) {                       // 相机 JPEG 影调曲线的反函数 (实测中位曲线, T57)
  const { x, y } = cam, n = y.length, ly = y.map(Math.log), lx = x.map(Math.log), s = (lx[n - 1] - lx[n - 3]) / (ly[n - 1] - ly[n - 3]);
  return v => v < y[0] ? x[0] / y[0] * v : v > y[n - 1] ? x[n - 1] * (v / y[n - 1]) ** s : Math.exp(interp(Math.log(v), ly, lx));
}
function exif(buf) {                            // JPEG 的快门 / 光圈 / 感光度 (绝对亮度用); 缺任何一项返回 null
  try {
    const d = new DataView(buf); if (d.getUint16(0) !== 0xffd8) return null;
    for (let p = 2; p < d.byteLength - 4;) { const mk = d.getUint16(p), len = d.getUint16(p + 2);
      if (mk === 0xffe1 && d.getUint32(p + 4) === 0x45786966) { const b = p + 10, le = d.getUint16(b) === 0x4949, u2 = o => d.getUint16(b + o, le), u4 = o => d.getUint32(b + o, le);
        const dir = o => { const r = {}; for (let i = 0, n = u2(o); i < n; i++) { const e = o + 2 + 12 * i; r[u2(e)] = [u2(e + 2), e + 8]; } return r; };
        const i0 = dir(u4(4)); if (!i0[0x8769]) return null; const x = dir(u4(i0[0x8769][1])), rat = t => { const o = u4(x[t][1]); return u4(o) / u4(o + 4); };
        const r = [rat(0x829a), rat(0x829d), x[0x8827][0] === 3 ? u2(x[0x8827][1]) : u4(x[0x8827][1])]; return r.every(v => v > 0 && isFinite(v)) ? r : null; }
      if ((mk & 0xff00) !== 0xff00 || mk === 0xffda) break; p += 2 + len; }
  } catch (e) { } return null;
}
const P3 = [1.2249401763, -0.2249401763, 0, -0.0420569547, 1.0420569547, 0, -0.0196375546, -0.0786360456, 1.0982736001];   // Display P3 → sRGB (线性, D65)
async function decode(blob) {                   // 文件 → 8 位像素。用 Display P3 画布: 手机照片超出 sRGB 的颜色不丢
  const bmp = await createImageBitmap(blob), k = Math.min(1, Math.sqrt(16e6 / (bmp.width * bmp.height))), w = Math.round(bmp.width * k), h = Math.round(bmp.height * k), c = document.createElement("canvas"); c.width = w; c.height = h;
  let x = c.getContext("2d", { colorSpace: "display-p3", willReadFrequently: true }), at = null; if (x && x.getContextAttributes) at = x.getContextAttributes(); x.imageSmoothingQuality = "high"; x.drawImage(bmp, 0, 0, w, h); if (bmp.close) bmp.close();
  const d = x.getImageData(0, 0, w, h); return { data: d.data, width: w, height: h, space: (d.colorSpace || (at && at.colorSpace)) === "display-p3" ? "p3" : "srgb" };
}
function reduce(im, w, h, und) {                // 反解相机曲线后按面积平均缩小; 第 4 通道 = 三通道都到顶的面积比例
  const { data: img, width: W, height: H } = im, M = im.space === "p3" ? P3 : [1, 0, 0, 0, 1, 0, 0, 0, 1], o = new Float32Array(w * h * 4), row = new Float32Array(w * 4), xs = new Int32Array(w + 1); for (let i = 0; i <= w; i++) xs[i] = Math.round(i * W / w);
  const D = Float32Array.from({ length: 256 }, (_, i) => dec(i / 255)), N = 8192, T = Float32Array.from({ length: N + 2 }, (_, i) => und((i / N) ** 2 * 1.3)), ts = N / Math.sqrt(1.3), top = dec(249.5 / 255), U = v => { if (v <= 0) return 0; const q = Math.min(Math.sqrt(v) * ts, N), i = q | 0; return T[i] + (T[i + 1] - T[i]) * (q - i); };
  let key = -1, cr = 0, cg = 0, cb = 0, cc = 0;
  for (let j = 0; j < h; j++) { const a = Math.round(j * H / h), b = Math.max(a + 1, Math.round((j + 1) * H / h)); row.fill(0);
    for (let y = a; y < b; y++) for (let i = 0, p = y * W * 4; i < w; i++) { let r = 0, g = 0, bl = 0, c = 0; const e = Math.max(xs[i] + 1, xs[i + 1]);
      for (let x = xs[i]; x < e; x++) { const q = p + x * 4, k = img[q] << 16 | img[q + 1] << 8 | img[q + 2]; if (k !== key) { key = k; const R = D[img[q]], G = D[img[q + 1]], B = D[img[q + 2]], x1 = M[0] * R + M[1] * G + M[2] * B, x2 = M[3] * R + M[4] * G + M[5] * B, x3 = M[6] * R + M[7] * G + M[8] * B; cr = U(x1); cg = U(x2); cb = U(x3); cc = Math.min(x1, x2, x3) >= top ? 1 : 0; } r += cr; g += cg; bl += cb; c += cc; }
      const k = 1 / (e - xs[i]); row[4 * i] += r * k; row[4 * i + 1] += g * k; row[4 * i + 2] += bl * k; row[4 * i + 3] += c * k; }
    const k = 1 / (b - a); for (let i = 0; i < w * 4; i++) o[j * w * 4 + i] = row[i] * k; }
  return o;
}
function edt(m, w, h) {                         // 到最近的 0 的欧氏距离 (Felzenszwalb)
  const INF = 1e12, f = new Float64Array(w * h), n = Math.max(w, h), v = new Int32Array(n), z = new Float64Array(n + 1), g = new Float64Array(n);
  for (let i = 0; i < w * h; i++) f[i] = m[i] ? INF : 0;
  const one = (at, st, len) => { let k = 0; for (let q = 0; q < len; q++) g[q] = f[at + q * st]; v[0] = 0; z[0] = -INF; z[1] = INF;
    for (let q = 1; q < len; q++) { let s; while ((s = (g[q] + q * q - g[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k])) <= z[k]) k--; k++; v[k] = q; z[k] = s; z[k + 1] = INF; }
    for (let q = 0, k2 = 0; q < len; q++) { while (z[k2 + 1] < q) k2++; f[at + q * st] = (q - v[k2]) ** 2 + g[v[k2]]; } };
  for (let x = 0; x < w; x++) one(x, w, h); for (let y = 0; y < h; y++) one(y * w, 1, w);
  return f.map(Math.sqrt);
}
const median = a => { a.sort((x, y) => x - y); const n = a.length; return n ? (n & 1 ? a[n >> 1] : (a[n / 2 - 1] + a[n / 2]) / 2) : 0; };
const pct = (a, p) => { a.sort((x, y) => x - y); const k = (a.length - 1) * p, i = Math.floor(k); return a[i] + (a[Math.min(i + 1, a.length - 1)] - a[i]) * (k - i); };
function highlights(px, w, h, L, mode, lclip, rnd) {   // rawio.reconstruct_highlights: 相机截断的光源按亮度先验补回
  const N = w * h, c = new Uint8Array(N), lab = new Int32Array(N), Y = i => px[4 * i] * LUMA[0] + px[4 * i + 1] * LUMA[1] + px[4 * i + 2] * LUMA[2];
  let any = false; for (let i = 0; i < N; i++) if (px[4 * i + 3] > 0.25) { any = true; const x = i % w; c[i] = 1; if (x) c[i - 1] = 1; if (x < w - 1) c[i + 1] = 1; if (i >= w) c[i - w] = 1; if (i < N - w) c[i + w] = 1; }
  if (!any) return 0; const blobs = [], st = [];
  for (let i = 0; i < N; i++) if (c[i] && !lab[i]) { const id = blobs.length + 1, b = { id, n: 0, x0: w, x1: 0, y0: h, y1: 0 }; lab[i] = id; st.push(i);
    while (st.length) { const p = st.pop(), x = p % w, y = (p - x) / w; b.n++; if (x < b.x0) b.x0 = x; if (x >= b.x1) b.x1 = x + 1; if (y < b.y0) b.y0 = y; if (y >= b.y1) b.y1 = y + 1;
      for (const q of [x ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) if (q >= 0 && q < N && c[q] && !lab[q]) { lab[q] = id; st.push(q); } } blobs.push(b); }
  const src = px.slice();
  for (const b of blobs) {
    const pad = Math.max(4, Math.floor(0.6 * Math.sqrt((b.y1 - b.y0) * (b.x1 - b.x0)))), y0 = Math.max(b.y0 - pad, 0), y1 = Math.min(b.y1 + pad, h), x0 = Math.max(b.x0 - pad, 0), x1 = Math.min(b.x1 + pad, w), bw = x1 - x0, bh = y1 - y0;
    const m = new Uint8Array(bw * bh), d1 = new Int32Array(bw * bh).fill(1e6), at = (x, y) => (y + y0) * w + x + x0;
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) if (lab[at(x, y)] === b.id) { m[y * bw + x] = 1; d1[y * bw + x] = 0; }
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) { const i = y * bw + x; if (x) d1[i] = Math.min(d1[i], d1[i - 1] + 1); if (y) d1[i] = Math.min(d1[i], d1[i - bw] + 1); }
    for (let y = bh; y--;) for (let x = bw; x--;) { const i = y * bw + x; if (x < bw - 1) d1[i] = Math.min(d1[i], d1[i + 1] + 1); if (y < bh - 1) d1[i] = Math.min(d1[i], d1[i + bw] + 1); }
    const edge = [], ring = [], own = [], Yb = [], f = [];
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) { const i = y * bw + x, q = at(x, y); if (m[i]) { own.push([i, q]); Yb.push(Y2(q)); f.push(clamp(src[4 * q + 3], 0, 1)); }
      else if (!lab[q]) { if (d1[i] <= 3) edge.push(q); if (d1[i] > 2 && d1[i] <= pad) ring.push(q); } }
    function Y2(q) { return src[4 * q] * LUMA[0] + src[4 * q + 1] * LUMA[1] + src[4 * q + 2] * LUMA[2]; }
    let set = edge.length >= 5 ? edge : ring; if (edge.length < 5 && ring.length >= 5) { const t = pct(ring.map(Y2), 0.7); set = ring.filter(q => Y2(q) >= t); } if (set.length < 5 && ring.length < 5) set = own.map(o => o[1]);
    const col = [0, 1, 2].map(k => median(set.map(q => src[4 * q + k]))), lc = col[0] * LUMA[0] + col[1] * LUMA[1] + col[2] * LUMA[2]; for (let k = 0; k < 3; k++) col[k] = lc > 0 ? col[k] / lc : 1;
    const base = pct(Yb, 0.9); let cls = b.n / N < L.lamp_area ? "lamp" : "large";
    { let n = 0, sx = 0, sy = 0; const P = []; for (const [, q] of own) if (src[4 * q + 3] > 0.25) { const x = q % w, y = (q - x) / w; P.push([x, y]); sx += x; sy += y; n++; }
      if (n >= 3) { sx /= n; sy /= n; let a = 0, e = 0, g = 0; for (const [x, y] of P) { a += (x - sx) ** 2; e += (y - sy) ** 2; g += (x - sx) * (y - sy); } a /= n - 1; e /= n - 1; g /= n - 1;
        const l1 = (a + e) / 2 + Math.sqrt(((a - e) / 2) ** 2 + g * g) + 1e-9, len = Math.sqrt(12 * l1), wd = n / Math.max(len, 1); if (wd <= 2 && len >= 4 * wd) cls = "line"; } }
    const u = rnd(), un = r => r[0] + (r[1] - r[0]) * u; let stops;
    if (mode === "stops") stops = clamp(un(L.ranges[cls]), 0.05, L.max); else if (lclip) stops = clamp(Math.log2(Math.exp(un(L.cd[cls].map(Math.log))) / lclip), 0.05, L.max); else stops = un(L.prior[cls]);
    const pm = new Uint8Array((bw + 2) * (bh + 2)); let D, off;                      // 画面边缘不算块的边界 (scipy 同义)
    D = edt(m, bw, bh); off = 0; let dm = 0; for (const [i] of own) { if (!isFinite(D[i]) || D[i] > 1e5) D[i] = 1; if (D[i] > dm) dm = D[i]; }
    const dome = own.map(([i]) => (D[i] / Math.max(dm, 1)) ** 0.7);
    if (mode === "stops" && cls === "lamp") { let sf = 0, sl = 0; f.forEach((v, i) => { sf += v; sl += v * 2 ** (stops * dome[i]); }); const r = Math.sqrt(sf / Math.PI) * 36000 / Math.max(w, h);
      const target = 2 ** Math.max(Math.log2(sl / Math.max(sf, 1e-12)) + L.offset[r < L.size_um[0] ? 0 : r < L.size_um[1] ? 1 : 2], 0); let lo = 0, hi = 24;
      for (let k = 0; k < 40; k++) { const s = (lo + hi) / 2; let g = 0; f.forEach((v, i) => g += v * 2 ** (s * dome[i])); g / Math.max(sf, 1e-12) < target ? lo = s : hi = s; } stops = Math.max((lo + hi) / 2, 0.05); }
    own.forEach(([, q], i) => { const l = base * 2 ** (stops * dome[i]); for (let k = 0; k < 3; k++) px[4 * q + k] = (1 - f[i]) * src[4 * q + k] + f[i] * l * col[k]; });
  }
  return blobs.length;
}

/* ---------- FFT (光晕卷积) ---------- */
function fft1(re, im, n, tw, rev, o, s) { for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { const a = o + i * s, b = o + j * s; let t = re[a]; re[a] = re[b]; re[b] = t; t = im[a]; im[a] = im[b]; im[b] = t; } }
  for (let l = 2; l <= n; l <<= 1) { const h = l >> 1, st = n / l; for (let i = 0; i < n; i += l) for (let k = 0; k < h; k++) { const c = tw[2 * k * st], d = tw[2 * k * st + 1], a = o + (i + k) * s, b = a + h * s, x = re[b] * c - im[b] * d, y = re[b] * d + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } } }
function fft2(re, im, W, H, inv) { const go = (n, cnt, st, step) => { const tw = new Float64Array(n), rev = new Int32Array(n), b = Math.log2(n); for (let i = 0; i < n / 2; i++) { const a = (inv ? 2 : -2) * Math.PI * i / n; tw[2 * i] = Math.cos(a); tw[2 * i + 1] = Math.sin(a); }
    for (let i = 0; i < n; i++) { let r = 0; for (let k = 0; k < b; k++) r |= (i >> k & 1) << b - 1 - k; rev[i] = r; }
    const R = new Float32Array(n), I = new Float32Array(n); for (let j = 0; j < cnt; j++) { const o = j * step; if (st === 1) fft1(re, im, n, tw, rev, o, 1); else { for (let i = 0; i < n; i++) { R[i] = re[o + i * st]; I[i] = im[o + i * st]; } fft1(R, I, n, tw, rev, 0, 1); for (let i = 0; i < n; i++) { re[o + i * st] = R[i]; im[o + i * st] = I[i]; } } } };
  go(W, H, 1, W); go(H, W, W, 1); if (inv) { const k = 1 / (W * H); for (let i = 0; i < W * H; i++) { re[i] *= k; im[i] *= k; } } }

/* ---------- 着色器 ---------- */
const VS = `#version 300 es
in vec2 p; out vec2 uv; void main(){ uv = vec2(p.x*.5+.5, .5-p.y*.5); gl_Position = vec4(p,0.,1.); }`;
const HEAD = `#version 300 es
precision highp float; precision highp sampler3D; precision highp sampler2D; in vec2 uv;
uniform vec3 uTop; uniform int uKind;
vec3 t3(sampler3D s, vec3 c){ float n = float(textureSize(s,0).x); return texture(s,(clamp(c,0.,1.)*(n-1.)+.5)/n).rgb; }
vec3 enc(vec3 x){ x = clamp(x,0.,1.); return mix(1.055*pow(max(x,1e-6),vec3(1./2.4))-.055, 12.92*x, lessThanEqual(x,vec3(.0031308))); }
vec3 out22(vec3 v){ return enc(sign(v)*pow(abs(v),vec3(2.2))); }
vec3 row(sampler2D s, vec3 t, float v){ return vec3(texture(s,vec2(t.r,v)).r, texture(s,vec2(t.g,v)).g, texture(s,vec2(t.b,v)).b); }
`;
// S1 曝光: 直接曝光 (E) → 乳剂内散射 + 片基光晕 → log10 H; 同时输出一次显影量 (S2 的抑制剂来源)
const FS_E = HEAD + `out vec4 o; uniform sampler2D uImg; uniform sampler3D uExp; uniform float uE, uY0, uY1; uniform vec4 uXY;
void main(){ vec3 c = texelFetch(uImg, ivec2(uv*vec2(textureSize(uImg,0))),0).rgb, n = vec3(textureSize(uExp,0));
  vec3 X = vec3(dot(c,vec3(.4124564,.3575761,.1804375)), dot(c,vec3(.2126729,.7151522,.072175)), dot(c,vec3(.0193339,.119192,.9503041))); float s = X.x+X.y+X.z, Y = max(X.y,0.); vec2 q = s>1e-9 ? X.xy/s : vec2(.3127,.329);
  vec3 t = vec3((q.x-uXY.x)/(uXY.y-uXY.x), (q.y-uXY.z)/(uXY.w-uXY.z), log(max(Y,1e-6)/uY0)/log(uY1/uY0));   // 反射率决定光谱; 多给的光 (uE) 只乘光量 (T62)
  o = vec4(texture(uExp,(clamp(t,0.,1.)*(n-1.)+.5)/n).rgb*Y*exp2(uE)/64.,1.); }`;
const FS_H = HEAD + `layout(location=0) out vec4 oH; layout(location=1) out vec4 oF; uniform sampler2D uDir, uHalo, uCurve; uniform float uE, uX0, uX1; uniform vec3 uW[6];
void main(){ ivec2 z = textureSize(uDir,0), p = ivec2(gl_FragCoord.xy); vec3 H = vec3(0.);
  if(uW[0].b>.9999) H = texelFetch(uDir,p,0).rgb; else for(int j=-2;j<=2;j++) for(int i=-2;i<=2;i++){ int a = max(abs(i),abs(j)), b = min(abs(i),abs(j)); H += uW[a*(a+1)/2+b]*texelFetch(uDir,clamp(p+ivec2(i,j),ivec2(0),z-1),0).rgb; }
  H = H*64. + texture(uHalo,uv).rgb*exp2(uE); vec3 lh = log(max(H,vec3(1e-9)))/log(10.), t = (clamp((lh-uX0)/(uX1-uX0),0.,1.)*511.+.5)/512.;
  oH = vec4(lh,1.); oF = vec4(row(uCurve,t,.25),1.); }`;
// S2 显影: 抑制剂横向扩散 → 层间抑制 → 每层染料 (银) 量 → 颗粒 → 底片密度 (反转片: 直接是成片)
const FS_D = HEAD + `out vec4 o; uniform sampler2D uLH, uFirst, uCurve, uSd, uNoise, uBw; uniform sampler3D uScan;
uniform float uX0, uX1, uGrain, uSig; uniform vec3 uSdTop; uniform mat3 uA; uniform vec2 uNoff;
void main(){ ivec2 z = textureSize(uLH,0), p = ivec2(gl_FragCoord.xy); vec3 f = texelFetch(uFirst,p,0).rgb;
  if(uSig>0.){ int R = int(min(ceil(3.*uSig),4.)); float w = 0.; f = vec3(0.); for(int j=-R;j<=R;j++) for(int i=-R;i<=R;i++){ float k = exp(-float(i*i+j*j)/(2.*uSig*uSig)); f += k*texelFetch(uFirst,clamp(p+ivec2(i,j),ivec2(0),z-1),0).rgb; w += k; } f /= w; }
  vec3 u = texelFetch(uLH,p,0).rgb - uA*f, t = (clamp((u-uX0)/(uX1-uX0),0.,1.)*511.+.5)/512., y = row(uCurve,t,.75);
  if(uGrain>0.){ vec3 l = sqrt(clamp(y/uSdTop,0.,1.)), sd = row(uSd,l,.5), n = (texelFetch(uNoise, ivec2(mod(vec2(p)+uNoff, vec2(textureSize(uNoise,0)))),0).rgb-128./255.)*(255./28.); y = max(y + (uKind==2 ? vec3(sd.g*n.g) : sd*n)*uGrain, 0.); }
  if(uKind==1) o = vec4(out22(t3(uScan,(y/uTop).bgr)),1.);
  else o = vec4(uKind==2 ? vec3(texture(uBw,vec2((clamp(y.g/uTop.g,0.,1.)*255.+.5)/256.,.5)).r) : t3(uScan,(y/uTop).bgr), 1.); }`;
// S4 扫描: 镜头点扩散 (透射率上) → 定光 → 数字相纸
const FS_P = HEAD + `out vec4 o; uniform sampler2D uDn, uPaper; uniform sampler3D uPrint; uniform float uPx0, uPx1, uK0, uDmax, uSig; uniform vec3 uK, uOff, uR, uS;
void main(){ ivec2 z = textureSize(uDn,0), p = ivec2(gl_FragCoord.xy); vec3 D = texelFetch(uDn,p,0).rgb;
  if(uSig>0.){ int R = int(min(ceil(3.*uSig),4.)); float w = 0.; vec3 T = vec3(0.); for(int j=-R;j<=R;j++) for(int i=-R;i<=R;i++){ float k = exp(-float(i*i+j*j)/(2.*uSig*uSig)); T += k*pow(vec3(10.),-texelFetch(uDn,clamp(p+ivec2(i,j),ivec2(0),z-1),0).rgb); w += k; } D = -log(T/w)/log(10.); }
  vec3 xe = uK - uS*(uOff + uR*D), t = (clamp((xe-uPx0)/(uPx1-uPx0),0.,1.)*511.+.5)/512., Dp = vec3(texture(uPaper,vec2(t.r,.5)).r, texture(uPaper,vec2(t.g,.5)).r, texture(uPaper,vec2(t.b,.5)).r);
  o = vec4(uKind==2 ? enc(vec3((pow(10.,-Dp.g)-uK0)/(1.-uK0))) : out22(t3(uPrint,(Dp/uDmax).bgr)),1.); }`;
// S4f 冲印店软件的亮度锐化 (黑白)
const FS_S = HEAD + `out vec4 o; uniform sampler2D uT; uniform float uSig, uAmt;
void main(){ ivec2 z = textureSize(uT,0), p = ivec2(gl_FragCoord.xy); float a = 0., w = 0., c = texelFetch(uT,p,0).g;
  for(int j=-3;j<=3;j++) for(int i=-3;i<=3;i++){ float k = exp(-float(i*i+j*j)/(2.*uSig*uSig)); a += k*texelFetch(uT,clamp(p+ivec2(i,j),ivec2(0),z-1),0).g; w += k; }
  o = vec4(vec3(clamp(c + uAmt*(c-a/w),0.,1.)),1.); }`;

return class {
  constructor(canvas, common) {
    this.cv = canvas; this.common = common; this.und = undevelop(common.camera); this.top = this.und(1);
    const gl = this.gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, antialias: false, alpha: false }); if (!gl) throw new Error("这个浏览器不支持 WebGL2");
    const prog = (v, f) => { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); }
      gl.bindAttribLocation(p, 0, "p"); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name.replace("[0]", ""); u[n] = gl.getUniformLocation(p, n); } return { p, u }; };
    if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) throw new Error("这台设备的显卡不支持浮点渲染"); this.P = { E: prog(VS, FS_E), H: prog(VS, FS_H), D: prog(VS, FS_D), P: prog(VS, FS_P), S: prog(VS, FS_S) }; const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.tex = {}; this.films = {}; this.white = null; const P = common.paper; P.c = F32(P.curve); this.set("uPaper", 512, 1, P.c, gl.R16F, gl.RED); this.set3("uPrint", P.n, P.n, P.n, F16(P.table));
    this.max = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), 4096); this.par = { ev: 0, over: 0, push: 0, k: 1, grain: 1, format: "35mm", light: "auto" }; this.rnd = null;
  }
  _t(n, tgt, filt, wrap) { const gl = this.gl; if (!this.tex[n]) this.tex[n] = { t: gl.createTexture(), tgt }; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(tgt, this.tex[n].t); for (const a of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(tgt, a, gl.CLAMP_TO_EDGE); gl.texParameteri(tgt, gl.TEXTURE_MIN_FILTER, filt); gl.texParameteri(tgt, gl.TEXTURE_MAG_FILTER, filt); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); }
  set(n, w, h, d, ifmt, fmt, near, type) { const gl = this.gl; this._t(n, gl.TEXTURE_2D, near ? gl.NEAREST : gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, ifmt || gl.RGBA16F, w, h, 0, fmt || gl.RGBA, type || (ifmt === gl.RGBA8 ? gl.UNSIGNED_BYTE : gl.FLOAT), d); }
  set3(n, w, h, d, rgb) { const gl = this.gl, a = new Float32Array(w * h * d * 4); for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) { a[j] = rgb[i]; a[j + 1] = rgb[i + 1]; a[j + 2] = rgb[i + 2]; } this._t(n, gl.TEXTURE_3D, gl.LINEAR); gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA16F, w, h, d, 0, gl.RGBA, gl.FLOAT, a); }

  /* 照片: image = decode() 的结果; ex = [快门, 光圈, 感光度] 或 null */
  photo(image, ex, size = 1600) { this.src = { image, ex }; this._photo(size); this._film(); }
  _photo(size) {
    const { image, ex } = this.src, W = image.width, H = image.height, s = Math.min(1, size / Math.max(W, H)), w = this.w = Math.max(1, Math.round(W * s)), h = this.h = Math.max(1, Math.round(H * s));
    const px = reduce(image, w, h, this.und), Lg = ex ? 10 * ex[1] ** 2 / (0.65 * ex[0] * ex[2]) : null; this.lum = null;
    if (Lg) { const a = []; for (let i = 0; i < w * h; i += 5) a.push(px[4 * i] * LUMA[0] + px[4 * i + 1] * LUMA[1] + px[4 * i + 2] * LUMA[2]); this.lum = median(a) / MID * Lg; }
    this.day = this.lum !== null && this.lum > this.common.daylight; let seed = 7 + W * 31 + H; const rnd = this.rnd || (() => { seed = seed * 1664525 + 1013904223 >>> 0; return seed / 4294967296; });
    for (let i = 0; i < w * h; i++) for (let k = 0; k < 3; k++) px[4 * i + k] /= this.top;                                       // 以截断电平为 1
    this.lamps = highlights(px, w, h, this.common.lamps, this.lum !== null && !this.day ? "stops" : "prior", Lg ? this.top / MID * Lg : null, rnd);
    for (let i = 0; i < w * h; i++) for (let k = 0; k < 3; k++) px[4 * i + k] = clamp(px[4 * i + k] * this.top, 0, 6e4);
    this.px = px; this.set("uImg", w, h, px, 0, 0, true); if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; }
  }
  film(data) { if (!data.ready) { for (const L of Object.values(data.expose)) { L.d = F16(L.direct); L.h = F16(L.halo); } for (const p of Object.values(data.push)) { p.f = F32(p.first); p.y = F32(p.final); } data.scan.t = data.kind === "bw" ? F32(data.scan.table) : F16(data.scan.table); data.grain.s = F32(data.grain.sd); if (data.halo) data.halo.k = F32(data.halo.density); data.ready = 1; } this.f = data; if (this.px) this._film(); }
  update(p) { const o = this.par, n = this.par = { ...o, ...p }; if (!this.px || !this.f) return; if (n.format !== o.format || n.light !== o.light) this._film(); else { if (n.k !== o.k) this._grain(); this.draw(); } }
  get light() { const f = this.f, a = this.par.light, L = a === "auto" ? (this.day ? "D55" : f.balance) : a === "day" ? "D55" : a === "tungsten" ? "BB3200" : f.balance; return f.expose[L] ? L : f.balance; }
  _exp(t, r, g, b, scale, out) {                // 反射率表的 CPU 版 (三线性), 与着色器同一公式
    const q = this.f.xy, nx = q.nx, ny = q.ny, L = this.f.yaxis, nl = L.length, X = .4124564 * r + .3575761 * g + .1804375 * b, Y = Math.max(.2126729 * r + .7151522 * g + .072175 * b, 0), s = X + Y + .0193339 * r + .119192 * g + .9503041 * b;
    const a = clamp(((s > 1e-9 ? X / s : .3127) - q.x0) / (q.x1 - q.x0), 0, 1) * (nx - 1), c = clamp(((s > 1e-9 ? Y / s : .329) - q.y0) / (q.y1 - q.y0), 0, 1) * (ny - 1), e = clamp(Math.log(Math.max(Y, 1e-6) / L[0]) / Math.log(L[nl - 1] / L[0]), 0, 1) * (nl - 1);
    const i = Math.min(a | 0, nx - 2), j = Math.min(c | 0, ny - 2), k = Math.min(e | 0, nl - 2), x = a - i, y = c - j, z = e - k;
    for (let q = 0; q < 3; q++) { let v = 0; for (let m = 0; m < 8; m++) v += t[(((k + (m & 1)) * ny + j + (m >> 1 & 1)) * nx + i + (m >> 2)) * 3 + q] * (m & 1 ? z : 1 - z) * (m >> 1 & 1 ? y : 1 - y) * (m >> 2 ? x : 1 - x); out[q] = v * Y * scale; } }
  _film() {
    const f = this.f, gl = this.gl; if (!f || !this.px) return; const E = f.expose[this.light]; this.set3("uExp", f.xy.nx, f.xy.ny, f.yaxis.length, E.d);
    if (f.kind === "bw") this.set("uBw", 256, 1, f.scan.t, gl.R16F, gl.RED); else this.set3("uScan", f.scan.n, f.scan.n, f.scan.n, f.scan.t);
    if (!this.tex.uBw) this.set("uBw", 1, 1, new Float32Array(1), gl.R16F, gl.RED); if (!this.tex.uScan) this.set3("uScan", 1, 1, 1, new Float32Array(3));
    this.pxum = this.common.formats[this.par.format] * 1000 / Math.max(this.w, this.h); this._halo(E); this._grain(); this.draw();
  }
  _halo(E) {                                    // S1 片基光晕: 半分辨率 FFT 卷积 (R、G 层装在一个复数里; B 层的光晕 < 1e-4, 略去)
    const f = this.f, w = this.w, h = this.h, a = w + 1 >> 1, b = h + 1 >> 1; this.hw = a; this.hh = b; const out = this.halo = new Float32Array(a * b * 4); if (f.halo) {
      const p2 = this.pxum * 2, R = Math.min(Math.ceil(3000 / p2), Math.max(a, b)), pow = n => 2 ** Math.ceil(Math.log2(n)), W = pow(a + R), H = pow(b + R), re = new Float32Array(W * H), im = new Float32Array(W * H), t = [0, 0, 0], px = this.px;
      for (let y = 0; y < b; y++) for (let x = 0; x < a; x++) { let r = 0, g = 0, l = 0, m = 0; for (let j = 2 * y; j < Math.min(2 * y + 2, h); j++) for (let i = 2 * x; i < Math.min(2 * x + 2, w); i++) { const q = (j * w + i) * 4; r += px[q]; g += px[q + 1]; l += px[q + 2]; m++; } this._exp(E.h, r / m, g / m, l / m, 1, t); re[y * W + x] = t[0]; im[y * W + x] = t[1]; }
      const kr = new Float32Array(W * H), ki = new Float32Array(W * H), K = f.halo.k, rad = (c, r) => { const z = Math.min(r / f.halo.step_um, 599.99), i = z | 0; return K[c * 601 + i] + (K[c * 601 + i + 1] - K[c * 601 + i]) * (z - i); }; let s0 = 0, s1 = 0; const sub = p2 > 30 ? 5 : 3;
      for (let y = 0; y <= R; y++) for (let x = 0; x <= R; x++) { let u = 0, v = 0; const n = x + y < 12 ? sub : 1; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const r = Math.hypot(x + (i + .5) / n - .5, y + (j + .5) / n - .5) * p2; if (r <= 3000) { u += rad(0, r); v += rad(1, r); } } u /= n * n; v /= n * n;
        for (const X of x ? [x, W - x] : [0]) for (const Q of y ? [y, H - y] : [0]) { kr[Q * W + X] = u; ki[Q * W + X] = v; s0 += u; s1 += v; } }
      for (let i = 0; i < W * H; i++) { kr[i] *= f.halo.total[0] / s0; ki[i] *= f.halo.total[1] / s1; }
      fft2(re, im, W, H, false); fft2(kr, ki, W, H, false);               // 核是偶函数: FFT 实部 = R 层的谱, 虚部 = G 层的谱
      const o1 = new Float32Array(W * H), o2 = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x, j = (H - y) % H * W + (W - x) % W, ar = (re[i] + re[j]) / 2, ai = (im[i] - im[j]) / 2, br = (im[i] + im[j]) / 2, bi = (re[j] - re[i]) / 2; o1[i] = ar * kr[i] - bi * ki[i]; o2[i] = ai * kr[i] + br * ki[i]; }
      fft2(o1, o2, W, H, true); for (let y = 0; y < b; y++) for (let x = 0; x < a; x++) { const i = (y * a + x) * 4; out[i] = clamp(o1[y * W + x], 0, 6e4); out[i + 1] = clamp(o2[y * W + x], 0, 6e4); } }
    this.set("uHalo", a, b, out);
  }
  _grain() {                                    // 颗粒: 引擎在均匀片上的标准差与相关 (按 q = 像素 / 粗细 插值) + 同相关的高斯场
    const g = this.f.grain, q = this.pxum / this.par.k, lq = g.q.map(Math.log), n = g.q.length, nl = g.levels.length, ext = q > g.q[n - 1] ? g.q[n - 1] / q : 1, x = clamp(Math.log(q), lq[0], lq[n - 1]), rho = [0, 1, 2].map(c => interp(x, lq, g.rho.map(r => r[c]))) , T = new Float32Array(64 * 4);
    for (let i = 0; i < 64; i++) for (let c = 0; c < 3; c++) { const lv = ((i + .5) / 64) ** 2, at = j => interp(lv, g.levels, Array.from({ length: nl }, (_, m) => g.s[(j * nl + m) * 3 + c])); let j = 0; while (j < n - 2 && lq[j + 1] < x) j++; T[4 * i + c] = (at(j) + (at(j + 1) - at(j)) * (x - lq[j]) / (lq[j + 1] - lq[j])) * ext; }
    this.set("uSd", 64, 1, T); const N = 1024; if (!this.white) { this.white = [0, 1, 2].map(c => { let s = 99 + c * 7919; const r = () => { s = s * 1664525 + 1013904223 >>> 0; return (s + .5) / 4294967296; }, a = new Float32Array(N * N); for (let i = 0; i < N * N; i += 2) { const m = Math.sqrt(-2 * Math.log(r())), t = 6.283185307 * r(); a[i] = m * Math.cos(t); a[i + 1] = m * Math.sin(t); } return a; }); }
    const key = rho.map(r => r.toFixed(2)).join(); if (key === this.nk) return; this.nk = key; const o = new Uint8Array(N * N * 4);
    for (let c = 0; c < 3; c++) { let a = this.white[c]; if (rho[c] > .015) { const s = Math.sqrt(-1 / (4 * Math.log(Math.min(rho[c], .97)))), R = Math.ceil(3 * s), k = []; for (let i = -R; i <= R; i++) k.push(Math.exp(-i * i / (2 * s * s))); const z = Math.sqrt(k.reduce((p, v) => p + v * v, 0)); for (let i = 0; i < k.length; i++) k[i] /= z;
        const b = new Float32Array(N * N), d = new Float32Array(N * N); for (let y = 0; y < N; y++) for (let x2 = 0; x2 < N; x2++) { let v = 0; for (let i = -R; i <= R; i++) v += k[i + R] * a[y * N + (x2 + i & N - 1)]; b[y * N + x2] = v; } for (let i = -R; i <= R; i++) for (let y = 0; y < N; y++) { const p = y * N, r = (y + i & N - 1) * N, kk = k[i + R]; for (let x2 = 0; x2 < N; x2++) d[p + x2] += kk * b[r + x2]; } a = d; }
      for (let i = 0; i < N * N; i++) o[4 * i + c] = clamp(Math.round(128 + 28 * a[i]), 0, 255); }
    this.set("uNoise", N, N, o, this.gl.RGBA8, this.gl.RGBA, true);
  }
  _timing(E, P) {                               // S4c 冲印店定光: 固定光号 + 按整帧平均密度的偏色给颜色偏移 (T07)
    const f = this.f, T = P.timing, ov = clamp(this.par.over, f.over[0], f.over[f.over.length - 1]); let i = 0; while (i < f.over.length - 2 && f.over[i + 1] < ov) i++; const z = (ov - f.over[i]) / (f.over[i + 1] - f.over[i]), mix = k => T[i][k].map((v, c) => v + (T[i + 1][k][c] - v) * z);
    const K = mix("K"), off = mix("off"), r = mix("r"), s = T[i].s; if (f.kind === "bw") return { K, off, r, s }; const g = mix("gray"), st = Math.max(1, Math.round(Math.sqrt(this.w * this.h / 16000))), m = [0, 0, 0], t = [0, 0, 0], sc = 2 ** E, n = f.x[2], at = (a, c, v) => { const u = clamp((v - f.x[0]) / (f.x[1] - f.x[0]), 0, 1) * (n - 1), j = Math.min(u | 0, n - 2); return a[j * 3 + c] + (a[(j + 1) * 3 + c] - a[j * 3 + c]) * (u - j); }; let N = 0; const X = f.expose[this.light], M = f.scan.n, tb = f.scan.t;
    for (let y = st >> 1; y < this.h; y += st) for (let x = st >> 1; x < this.w; x += st) { const q = (y * this.w + x) * 4, hq = ((y >> 1) * this.hw + (x >> 1)) * 4; this._exp(X.d, this.px[q], this.px[q + 1], this.px[q + 2], sc, t); const lh = t.map((v, c) => Math.log10(Math.max(v + this.halo[hq + c] * sc, 1e-9))), fi = lh.map((v, c) => at(P.f, c, v));
      const d = lh.map((v, c) => at(P.y, c, v - fi[0] * P.A[0][c] - fi[1] * P.A[1][c] - fi[2] * P.A[2][c])).map((v, c) => clamp(v / f.scan.top[c], 0, 1) * (M - 1)), I = d.map(v => Math.min(v | 0, M - 2)), F = d.map((v, c) => v - I[c]);
      for (let b = 0; b < 8; b++) { const e = [b & 1, b >> 1 & 1, b >> 2], wt = e.reduce((p, v, c) => p * (v ? F[c] : 1 - F[c]), 1), o = (((I[0] + e[0]) * M + I[1] + e[1]) * M + I[2] + e[2]) * 3; for (let c = 0; c < 3; c++) m[c] += wt * tb[o + c]; } N++; }
    const v = m.map((x, c) => x / N - g[c]), l = this.common.paper.lab; off[0] += l.R[0] - l.R[1] * (v[0] - v[1]); off[2] += l.B[0] - l.B[1] * (v[2] - v[1]); return { K, off, r, s }; }
  draw() {
    const gl = this.gl, f = this.f, p = this.par, pk = f.push[String(p.push)] || f.push["0"], C = this.common.paper; if (!f || !this.px) return; const push = f.push[String(p.push)] ? p.push : 0, E = p.ev + p.over - push + f.ev0;
    if (this.ck !== f.key + push) { const n = f.x[2], a = new Float32Array(n * 2 * 4); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { a[4 * i + c] = pk.f[3 * i + c]; a[4 * (n + i) + c] = pk.y[3 * i + c]; } this.set("uCurve", n, 2, a); this.ck = f.key + push; }
    const T = f.kind === "positive" ? null : this._timing(E, pk), K = { positive: 1, negative: 0, bw: 2 }[f.kind], X = { uX0: f.x[0], uX1: f.x[1] }, usm = f.kind === "bw" && f.spatial.usm_amount > 0, sig = (v, m) => v >= m ? v : 0;
    this._targets(); const dif = sig(f.blur_um / this.pxum, 0.3), opt = f.kind === "bw" ? sig(f.spatial.optics_px, 0.1) : sig(this.common.scan_psf_um / this.pxum, 0.3);
    this._pass("E", "e", { uE: E, uXY: [f.xy.x0, f.xy.x1, f.xy.y0, f.xy.y1], uY0: f.yaxis[0], uY1: f.yaxis[f.yaxis.length - 1] }, ["uImg", "uExp"]);
    this._pass("H", "h", { ...X, uE: E, uW: this._scatter() }, ["uDir", "uHalo", "uCurve"]);
    this._pass("D", K === 1 ? null : "d", { ...X, uKind: K, uTop: f.scan.top, uSig: dif, uGrain: p.grain, uSdTop: f.grain.top, uNoff: [137, 59], uA: [0, 1, 2].flatMap(r => pk.A[r]) }, ["uLH", "uFirst", "uCurve", "uSd", "uNoise", K === 2 ? "uBw" : "uScan"].concat(K === 2 ? ["uScan"] : ["uBw"]));   // uA 的第 r 列 = A[r, :] → (uA·f)_c = Σ_r f_r·A[r, c]
    if (K === 1) return; this._pass("P", usm ? "s" : null, { uKind: K, uSig: opt, uPx0: C.x[0], uPx1: C.x[1], uK0: C.k, uDmax: C.dmax, uK: T.K, uOff: T.off, uR: T.r, uS: [T.s, T.s, T.s] }, ["uDn", "uPaper", "uPrint"]);
    if (usm) this._pass("S", null, { uSig: f.spatial.usm_sigma, uAmt: f.spatial.usm_amount }, ["uT"]);
  }
  _scatter() {                                  // 乳剂内散射: 高斯 σ = 4 µm (film.emulsion_scatter; < 0.3 像素时不计); 5×5 内 6 个独立权重
    const o = new Float32Array(18), v = this.common.scatter_um / this.pxum; if (v < 0.3) { o[0] = o[1] = o[2] = 1; return o; }
    const w = [0, 1, 2, 4, 5, 8].map(r2 => Math.exp(-r2 / (2 * v * v))), t = w[0] + 4 * (w[1] + w[2] + w[3] + w[5]) + 8 * w[4]; w.forEach((k, i) => o.fill(k / t, 3 * i, 3 * i + 3)); return o; }
  _targets() {
    if (this.tw === this.w && this.th === this.h) return; const gl = this.gl; this.tw = this.w; this.th = this.h; this.fb = this.fb || {}; for (const [n, ts] of [["e", ["uDir"]], ["h", ["uLH", "uFirst"]], ["d", ["uDn"]], ["s", ["uT"]]]) {
      const f = this.fb[n] = this.fb[n] || gl.createFramebuffer(); for (const t of ts) this.set(t, this.w, this.h, null, n === "s" ? gl.RGBA8 : gl.RGBA16F, gl.RGBA, true, n === "s" ? 0 : gl.HALF_FLOAT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, f); ts.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, this.tex[t].t, 0)); gl.drawBuffers(ts.map((_, i) => gl.COLOR_ATTACHMENT0 + i)); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); }
  _pass(prog, fb, vals, tex) { const gl = this.gl, P = this.P[prog], u = P.u; gl.useProgram(P.p); gl.bindFramebuffer(gl.FRAMEBUFFER, fb ? this.fb[fb] : null); gl.viewport(0, 0, this.w, this.h);
    tex.forEach((n, i) => { gl.activeTexture(gl.TEXTURE1 + i); gl.bindTexture(this.tex[n].tgt, this.tex[n].t); gl.uniform1i(u[n], i + 1); });
    for (const k in vals) { const v = vals[k], l = u[k]; if (k === "uKind") gl.uniform1i(l, v); else if (k === "uW") gl.uniform3fv(l, v); else if (k === "uA") gl.uniformMatrix3fv(l, false, v); else if (!Array.isArray(v)) gl.uniform1f(l, v); else v.length === 2 ? gl.uniform2fv(l, v) : v.length === 4 ? gl.uniform4fv(l, v) : gl.uniform3fv(l, v); }
    gl.drawArrays(gl.TRIANGLES, 0, 3); }
  pixels() { const gl = this.gl, a = new Uint8Array(this.w * this.h * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, this.w, this.h, gl.RGBA, gl.UNSIGNED_BYTE, a); return a; }
  static exif(b) { return exif(b); }
  static decode(b) { return decode(b); }
};
})();
if (typeof module !== "undefined") module.exports = FilmEngine;
