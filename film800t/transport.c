/* 800T 层叠里的逐光子追踪 (T73)。长度单位 µm, z 向下 (0 = 乳剂表面)。
 *
 * 平板晶体 (T-grain): 直径 D、厚 t 的圆片。片内场取无限大薄板在同一入射角下的解 (多次内反射, s / p 偏振各半),
 * 远场 = 片内极化的体积分: F(ŝ) ∝ [∫ (a e^{ik_c z} + b e^{-ik_c z}) e^{-ik_s z} dz] · [2J1(qR)/(qR)], 前向、背向一起给出。
 * 没有角分布参数。吸收 = 1 − |T|² − |R|²。
 * 晶体取向: 湿涂层里各向同性, 干燥时厚度方向缩为 1/s, 所以 tan β = tan β_湿 / s。
 * 光子逐个追踪, 吸收即终止 (不用权重)。"返回" = 吸收前在片基背面反射过。 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <complex.h>
typedef double complex cd;
#define NC 101
typedef struct { uint64_t s[4]; } Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline double U(Rng *r) { uint64_t o = r->s[0] + r->s[3], t = r->s[1] << 17; r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3]; r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45); return ((o >> 11) + 0.5) * 0x1.0p-53; }
static void seed(Rng *r, uint64_t x) { for (int i = 0; i < 4; i++) { x += 0x9e3779b97f4a7c15ULL; uint64_t z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; r->s[i] = z ^ (z >> 31); } }

typedef struct { cd a, b, kc, T, R; double ex, ez, k; } Slab;      /* 片内前向 / 背向波振幅, 片内 z 波数, 透射 / 反射振幅, 片内电场方向 */
static Slab slab(double cosp, cd nc, double ng, double lam, double t, int pol) {
    Slab o; double k0 = 2 * M_PI / lam, sinp = sqrt(fmax(0, 1 - cosp * cosp)), kg = k0 * ng * cosp; cd kc = k0 * csqrt(nc * nc - ng * ng * sinp * sinp), e = cexp(I * kc * t), t12, r21, t21;
    if (pol == 0) { t12 = 2 * kg / (kg + kc); t21 = 2 * kc / (kg + kc); r21 = (kc - kg) / (kc + kg); }
    else { cd p = nc * nc * kg, q = ng * ng * kc; t12 = 2 * nc * ng * kg / (p + q); t21 = 2 * nc * ng * kc / (p + q); r21 = (q - p) / (q + p); r21 = -r21; }
    cd den = 1 - r21 * r21 * e * e; o.a = t12 / den; o.b = o.a * r21 * e * e; o.kc = kc; o.k = k0 * ng; o.T = o.a * e * t21 * cexp(-I * kg * t); o.R = -r21 + o.b * t21;
    double cc = creal(kc) / (k0 * creal(nc)); if (cc > 1) cc = 1; o.ex = pol ? cc : 0; o.ez = pol ? -sqrt(1 - cc * cc) : 0; return o; }
static inline cd phi(cd x, double t) { return cabs(x) * t < 1e-6 ? (cd)t : (cexp(I * x * t) - 1) / (I * x); }
/* 一个出射方向的 |场|² (不含侧向衍射因子), 出射方向在片坐标 (x 沿入射的面内方向): (sx, sy, sz) */
static inline double field2(const Slab *s, double t, int pol, double sx, double sy, double sz) {
    cd ks = s->k * sz, f = s->a * phi(s->kc - ks, t), g = s->b * phi(-s->kc - ks, t);
    if (pol == 0) return (1 - sy * sy) * creal((f + g) * conj(f + g));
    cd vx = (f + g) * s->ex, vz = (f - g) * s->ez, d = vx * sx + vz * sz;      /* 背向波: 面内电场同号, 法向电场反号 */
    return creal(vx * conj(vx) + vz * conj(vz) - d * conj(d)); }

/* 一种平板晶体的效率 (÷ 圆片面积): cosψ 网格 i/(NC−1) → 散射 (远场积分)、吸收 (薄板)、消光 (光学定理, 只作核对)。直径取按面积加权的对数正态 */
void plate_table(double D, double sig, double t, double nr, double ni, double ng, double lam, double *Qs, double *Qa, double *Qo, double *gcos) {
    static const double z5[5] = {-1.7, -0.8, 0, 0.8, 1.7}; double w5[5], W = 0; for (int i = 0; i < 5; i++) { w5[i] = exp(-z5[i] * z5[i] / 2); W += w5[i]; }
    cd nc = nr + I * ni; double k0 = 2 * M_PI / lam, med = D * exp(-sig * sig / 2) * exp(2 * sig * sig);
    for (int i = 0; i < NC; i++) {
        double c = fmax((double)i / (NC - 1), 0.1), si = sqrt(1 - c * c); Qs[i] = Qa[i] = Qo[i] = gcos[i] = 0;
        for (int pol = 0; pol < 2; pol++) { Slab s = slab(c, nc, ng, lam, t, pol); double T2 = creal(s.T * conj(s.T)), R2 = creal(s.R * conj(s.R)); Qa[i] += .5 * fmax(0, 1 - T2 - R2); Qo[i] += .5 * 2 * creal(1 - s.T); cd eps = nc * nc - ng * ng; double pre = creal(eps * conj(eps)) * pow(k0, 4) / (16 * M_PI * M_PI);
            for (int d = 0; d < 5; d++) { double R = med * exp(sig * z5[d]) / 2, A = M_PI * R * R, sum = 0, sg = 0; int nt = 240, np = 48;
                for (int a = 0; a < nt; a++) { double th = M_PI * (a + .5) / nt, sz = cos(th), st = sin(th); for (int b = 0; b < np; b++) { double ph = 2 * M_PI * (b + .5) / np, sx = st * cos(ph), sy = st * sin(ph), qx = s.k * (sx - si), qy = s.k * sy, u = sqrt(qx * qx + qy * qy) * R, ai = u < 1e-6 ? 1 : 2 * j1(u) / u, v = field2(&s, t, pol, sx, sy, sz) * ai * ai * st; sum += v; sg += v * (sx * si + sz * c); } }
                double o = pre * A * A * sum * (M_PI / nt) * (2 * M_PI / np) / A; Qs[i] += .5 * w5[d] / W * o / c; gcos[i] += .5 * w5[d] / W * o / c * (sum > 0 ? sg / sum : 0); } }
        gcos[i] /= fmax(Qs[i], 1e-30); } }

/* 散射方向的累积分布: 入射角 ψ 取 NPSI 个节点 (0–90°), 每个节点对 "切向动量改变量" (q, φ) 与出射侧 (前 / 后) 建表; q 相对镜面 / 直射方向,
 * 所以节点之间可以按概率取近邻而不改变主瓣位置。两个偏振、7 个直径加权。同时给出散射效率 Qs[NPSI] (÷ 圆片投影面积)。 */
#define NPSI 46
#define NQB 160
#define NPH 16
static double qedge(int i) { double x = (double)i / NQB; return 2.0 * x * x * (0.25 + 0.75 * x); }
void plate_cdf(double D, double sig, double t, double nr, double ni, double ng, double lam, double *cdf, double *Qs) {
    cd nc = nr + I * ni, eps = nc * nc - ng * ng; double k0 = 2 * M_PI / lam, k = k0 * ng, pre = creal(eps * conj(eps)) * pow(k0, 4) / (16 * M_PI * M_PI), med = D * exp(-sig * sig / 2) * exp(2 * sig * sig), W = 0, WA = 0, w[7], R[7], *air = malloc(sizeof(double) * NQB * 4);
    for (int d = 0; d < 7; d++) { double z = -2.1 + .7 * d; w[d] = exp(-z * z / 2); R[d] = med * exp(sig * z) / 2; W += w[d]; }
    for (int d = 0; d < 7; d++) WA += w[d] / W;                                                      /* 直径已按面积加权 */
    for (int i = 0; i < NQB; i++) for (int s = 0; s < 4; s++) { double q0 = qedge(i), q1 = qedge(i + 1), q = sqrt(q0 * q0 + (s + .5) / 4 * (q1 * q1 - q0 * q0)), v = 0; for (int d = 0; d < 7; d++) { double u = q * k * R[d], ai = u < 1e-6 ? 1 : 2 * j1(u) / u; v += w[d] / W * M_PI * R[d] * R[d] * ai * ai; } air[i * 4 + s] = v; }
    for (int n = 0; n < NPSI; n++) { double psi = M_PI / 2 * n / (NPSI - 1), c = fmax(cos(psi), .05), si = sqrt(1 - c * c), sum = 0, *C = cdf + (size_t)n * NQB * NPH * 2; Slab S[2] = {slab(c, nc, ng, lam, t, 0), slab(c, nc, ng, lam, t, 1)};
        for (int i = 0; i < NQB; i++) { double q0 = qedge(i), q1 = qedge(i + 1), da = (q1 * q1 - q0 * q0) / 2 * (M_PI / NPH) / 4;
            for (int b = 0; b < NPH; b++) for (int g = 0; g < 2; g++) { double v = 0; for (int s = 0; s < 4; s++) { double q = sqrt(q0 * q0 + (s + .5) / 4 * (q1 * q1 - q0 * q0)), ph = M_PI * (b + (s % 2 ? .25 : .75)) / NPH, sx = si + q * cos(ph), sy = q * sin(ph), m = sx * sx + sy * sy; if (m >= 1) continue; double cz = sqrt(1 - m), sz = g ? -cz : cz; v += .5 * (field2(&S[0], t, 0, sx, sy, sz) + field2(&S[1], t, 1, sx, sy, sz)) * air[i * 4 + s] / fmax(cz, .03) * da; } sum += v; C[(i * NPH + b) * 2 + g] = sum; } }
        Qs[n] = 2 * pre * sum / c; for (int i = 0; i < NQB * NPH * 2; i++) C[i] /= sum; }
    free(air); }

typedef struct { int layer; double N, D, sig, t; const double *Qs, *Qa, *cdf; } Plate;

static double fresnel(double c, double n1, double n2, double *ct) { double s2 = (n1 / n2) * (n1 / n2) * (1 - c * c); if (s2 >= 1) { *ct = 0; return 1; } *ct = sqrt(1 - s2); double rs = (n1 * c - n2 * *ct) / (n1 * c + n2 * *ct), rp = (n2 * c - n1 * *ct) / (n2 * c + n1 * *ct); return .5 * (rs * rs + rp * rp); }
static inline double lut(const double *q, double c) { double x = c * (NC - 1); int i = (int)x; if (i >= NC - 1) return q[NC - 1]; return q[i] + (x - i) * (q[i + 1] - q[i]); }
static inline double geom(const Plate *p, double c) { return c + 4 * p->t / (M_PI * p->D) * sqrt(fmax(0, 1 - c * c)); }        /* 投影面积 ÷ 圆片面积 (含侧边) */
static void rotate(double *d, double ct, double ph) { double st = sqrt(fmax(0, 1 - ct * ct)), a = fabs(d[2]) > .99999 ? 0 : sqrt(1 - d[2] * d[2]), x = d[0], y = d[1], z = d[2], cp = cos(ph), sp = sin(ph); if (a == 0) { d[0] = st * cp; d[1] = st * sp; d[2] = z > 0 ? ct : -ct; } else { d[0] = st * (x * z * cp - y * sp) / a + x * ct; d[1] = st * (y * z * cp + x * sp) / a + y * ct; d[2] = -st * cp * a + z * ct; } }

/* 返回 0。hist: [类型][直接 0 / 返回 1][nb + 1 (溢出)] 的吸收光子数; 类型 = 平板 np 种, 然后球形 ns 种。
 * esc: 顶面逸出 / 背面逸出 / 溶解染料吸收 / 未完成; ang: 首次到达片基背面的角度分布 (90 格, 片基内);
 * plate_rho: 相机压片板的漫反射率 (0 = 黑)。ntop / nbot: 片子上、下方介质的折射率 (空气 1; 浸液测量用匹配值)。sph_*: [球形种类]; sph_mu: 逆分布表 [ns][nq]。 */
int trace(int nl, const double *h, const double *n, const double *alpha, int np, const int *pl, const double *pN, const double *pD, const double *psig, const double *pt, const double *pcdf, const double *pQs, const double *pQa,
          int ns, const int *sl, const double *sph_s, const double *sph_a, const double *sph_mu, int nq, double lam, double shrink, double plate_rho, double cos0, double ntop, double nbot, long nphot, uint64_t sd, int nb, const double *edges, double *hist, double *esc, double *ang) {
    Rng r; seed(&r, sd); Plate *P = malloc(sizeof(Plate) * (np + 1)); double *z = malloc(sizeof(double) * (nl + 1)), *ext = calloc((size_t)(np + 1) * NC, sizeof(double)), *tot = calloc((size_t)nl * NC, sizeof(double)), *mx = calloc(np + 1, sizeof(double)); z[0] = 0; for (int i = 0; i < nl; i++) z[i + 1] = z[i] + h[i];
    for (int j = 0; j < np; j++) P[j] = (Plate){pl[j], pN[j], pD[j], psig[j], pt[j], pQs + j * NC, pQa + j * NC, pcdf + (size_t)j * NPSI * NQB * NPH * 2};
    for (int j = 0; j < np; j++) for (int i = 0; i < NC; i++) { double c = (double)i / (NC - 1), v = geom(&P[j], c) * (P[j].Qs[i] + P[j].Qa[i]); if (v > mx[j]) mx[j] = v; }
    for (int j = 0; j < np; j++) { double A = M_PI / 4 * P[j].D * P[j].D * exp(P[j].sig * P[j].sig); for (int i = 0; i < NC; i++) { double mu = (double)i / (NC - 1), st = sqrt(1 - mu * mu), s = 0; int nw = 64, na = 24; for (int a = 0; a < nw; a++) { double cw = (a + .5) / nw, tb = sqrt(1 - cw * cw) / cw / shrink, cb = 1 / sqrt(1 + tb * tb), sb = tb * cb; for (int b = 0; b < na; b++) { double c = fabs(mu * cb + st * sb * cos(2 * M_PI * (b + .5) / na)); s += geom(&P[j], c) * (lut(P[j].Qs, c) + lut(P[j].Qa, c)); } } ext[j * NC + i] = P[j].N / h[P[j].layer] * A * s / (nw * na); tot[P[j].layer * NC + i] += ext[j * NC + i]; } }
    for (int l = 0; l < nl; l++) for (int i = 0; i < NC; i++) tot[l * NC + i] += alpha[l];
    for (int q = 0; q < ns; q++) for (int i = 0; i < NC; i++) tot[sl[q] * NC + i] += sph_s[q] + sph_a[q];
    for (long f = 0; f < nphot; f++) {
        double x[2] = {0, 0}, zz = 0, d[3] = {sqrt(1 - cos0 * cos0), 0, cos0}, tau = -log(U(&r)); int l = 0, ret = 0, alive = 1, first = 1; long ev = 0;
        while (alive) {
            if (++ev > 200000) { esc[3]++; break; }
            double mu = fabs(d[2]), sg = lut(tot + l * NC, mu), bz = d[2] > 0 ? z[l + 1] : z[l], db = mu > 1e-12 ? (bz - zz) / d[2] : 1e30, dc = sg > 0 ? tau / sg : 1e30; if (db < 0) db = 0;
            if (dc >= db) {                                                   /* 到层边界 */
                x[0] += d[0] * db; x[1] += d[1] * db; zz = bz; tau -= db * sg; if (tau < 0) tau = 0; int m = d[2] > 0 ? l + 1 : l - 1; double n1 = n[l], n2 = m < 0 ? ntop : m >= nl ? nbot : n[m], ct = mu, R = n1 == n2 ? 0 : fresnel(mu, n1, n2, &ct);
                if (m >= nl && first) { int b = (int)(acos(mu) * 180 / M_PI); ang[b > 89 ? 89 : b]++; first = 0; }
                if (n1 == n2 && m >= 0 && m < nl) { l = m; continue; }
                if (U(&r) < R) { d[2] = -d[2]; if (m >= nl) ret = 1; continue; }
                if (m >= 0 && m < nl) { double s = n1 / n2; d[0] *= s; d[1] *= s; d[2] = d[2] > 0 ? ct : -ct; l = m; continue; }
                if (m >= nl && plate_rho > 0 && U(&r) < plate_rho) {           /* 穿出片基, 被压片板漫反射, 再折射进来 (间隙忽略; 界面反射后留在片外的部分重复碰板) */
                    double c, cb; for (;;) { c = sqrt(U(&r)); if (U(&r) >= fresnel(c, 1.0, n1, &cb)) break; if (U(&r) >= plate_rho) { c = -1; break; } } if (c < 0) { esc[1]++; break; }
                    double ph = 2 * M_PI * U(&r), sb = sqrt(1 - cb * cb); d[0] = sb * cos(ph); d[1] = sb * sin(ph); d[2] = -cb; ret = 1; continue; }
                esc[m < 0 ? 0 : 1]++; break; }
            x[0] += d[0] * dc; x[1] += d[1] * dc; zz += d[2] * dc; tau = -log(U(&r)); double w = U(&r) * sg, mi = mu; int hit = -1, kind = -1;
            for (int j = 0; j < np && kind < 0; j++) if (P[j].layer == l) { double e = lut(ext + j * NC, mi); if (w < e) { hit = j; kind = 0; } else w -= e; }
            for (int q = 0; q < ns && kind < 0; q++) if (sl[q] == l) { if (w < sph_s[q]) { hit = q; kind = 1; } else { w -= sph_s[q]; if (w < sph_a[q]) { hit = q; kind = 2; } else w -= sph_a[q]; } }
            if (kind < 0) { if (alpha[l] > 0) { esc[2]++; break; } continue; }
            int absorbed = kind == 2, col = kind == 0 ? hit : np + hit;
            if (kind == 1) { double q = U(&r) * (nq - 1); int i = (int)q; const double *m = sph_mu + (size_t)hit * nq; rotate(d, m[i] + (q - i) * (m[i + 1] - m[i]), 2 * M_PI * U(&r)); }
            if (kind == 0) {
                Plate *p = &P[hit]; double N[3], c, cs;                                      /* 取向: 按截面加权 */
                for (;;) { double cw = U(&r), tb = sqrt(1 - cw * cw) / cw / shrink, cb = 1 / sqrt(1 + tb * tb), sb = tb * cb, a = 2 * M_PI * U(&r); N[0] = sb * cos(a); N[1] = sb * sin(a); N[2] = cb; cs = d[0] * N[0] + d[1] * N[1] + d[2] * N[2]; c = fabs(cs); if (U(&r) * mx[hit] < geom(p, c) * (lut(p->Qs, c) + lut(p->Qa, c))) break; }
                double qa = lut(p->Qa, c), qs = lut(p->Qs, c); if (U(&r) * (qa + qs) < qa) absorbed = 1;
                else {
                    if (cs < 0) { N[0] = -N[0]; N[1] = -N[1]; N[2] = -N[2]; } double si, X[3], Y[3], s0 = sqrt(fmax(0, 1 - c * c));
                    if (s0 > 1e-6) for (int i = 0; i < 3; i++) X[i] = (d[i] - c * N[i]) / s0; else { double t0 = fabs(N[2]) < .9 ? 1 : 0; X[0] = t0 ? 0 : 1; X[1] = 0; X[2] = t0 ? 1 : 0; double o = X[0] * N[0] + X[2] * N[2]; for (int i = 0; i < 3; i++) X[i] -= o * N[i]; double m = sqrt(X[0] * X[0] + X[1] * X[1] + X[2] * X[2]); for (int i = 0; i < 3; i++) X[i] /= m; double ph = 2 * M_PI * U(&r), V[3] = {N[1] * X[2] - N[2] * X[1], N[2] * X[0] - N[0] * X[2], N[0] * X[1] - N[1] * X[0]}; for (int i = 0; i < 3; i++) X[i] = X[i] * cos(ph) + V[i] * sin(ph); }
                    Y[0] = N[1] * X[2] - N[2] * X[1]; Y[1] = N[2] * X[0] - N[0] * X[2]; Y[2] = N[0] * X[1] - N[1] * X[0];
                    double pn = acos(fmin(c, 1)) / (M_PI / 2) * (NPSI - 1), sx = 0, sy = 0, sz = 1; int nd = (int)pn; if (nd < NPSI - 1 && U(&r) < pn - nd) nd++; const double *C = p->cdf + (size_t)nd * NQB * NPH * 2; si = s0;
                    for (int it = 0; it < 1000; it++) { double e = U(&r); int lo = -1, hi = NQB * NPH * 2 - 1; while (hi - lo > 1) { int m = (lo + hi) / 2; if (C[m] < e) lo = m; else hi = m; } int g = hi & 1, b = (hi >> 1) % NPH, i = (hi >> 1) / NPH; double q0 = qedge(i), q1 = qedge(i + 1), q = sqrt(q0 * q0 + U(&r) * (q1 * q1 - q0 * q0)), ph = M_PI * (b + U(&r)) / NPH; if (U(&r) < .5) ph = -ph; sx = si + q * cos(ph); sy = q * sin(ph); double m = sx * sx + sy * sy; if (m < 1) { sz = g ? -sqrt(1 - m) : sqrt(1 - m); break; } sx = si; sy = 0; sz = c; }
                    for (int i = 0; i < 3; i++) { d[i] = sx * X[i] + sy * Y[i] + sz * N[i]; }
                    double m = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); for (int i = 0; i < 3; i++) d[i] /= m; } }
            if (absorbed) { double rr = sqrt(x[0] * x[0] + x[1] * x[1]); int lo = 0, hi = nb; if (rr >= edges[nb]) lo = nb; else while (hi - lo > 1) { int m = (lo + hi) / 2; if (edges[m] <= rr) lo = m; else hi = m; } hist[(size_t)(col * 2 + ret) * (nb + 1) + lo]++; break; } } }
    free(P); free(z); free(ext); free(tot); free(mx); return 0; }
