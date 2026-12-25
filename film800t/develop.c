/* 反应–扩散显影 (develop.py 的说明): 每个通道一整幅图连续存放, 内层循环走像素。REAL = float (整图) 或 double (反推配方)。 */
#include <stdlib.h>
#include <string.h>
#include <tgmath.h>
#undef I                                  /* complex.h 的虚数单位 */
#ifndef REAL
#define REAL float
#endif
typedef REAL F;

static void blur(F *restrict a, F *restrict t, int h, int w, int nk, const F *ker) {        /* 可分离卷积, 边缘取最近像素; nk = 单侧长度 */
    for (int i = 0; i < h; i++) for (int j = 0; j < w; j++) {
        F s = ker[0] * a[(long)i * w + j];
        for (int k = 1; k <= nk; k++) { int l = j - k < 0 ? 0 : j - k, r = j + k >= w ? w - 1 : j + k; s += ker[k] * (a[(long)i * w + l] + a[(long)i * w + r]); }
        t[(long)i * w + j] = s;
    }
    for (int i = 0; i < h; i++) {
        F *restrict o = a + (long)i * w; const F *c = t + (long)i * w;
        for (int j = 0; j < w; j++) o[j] = ker[0] * c[j];
        for (int k = 1; k <= nk; k++) { const F *u = t + (long)(i - k < 0 ? 0 : i - k) * w, *d = t + (long)(i + k >= h ? h - 1 : i + k) * w; for (int j = 0; j < w; j++) o[j] += ker[k] * (u[j] + d[j]); }
    }
}

void develop(int h, int w, int nl, int nc, int np, int steps, const F *S, const int *of, const F *kd, const int *pl, const int *pk, const F *pkc, const int *pi, const F *c0,
             const F *H, const F *up, const F *dn, F hs, F dq, F di, F i50, const F *gain, const F *arrive, F dt, int nk, const F *ker, F *A, F *I, F *C, F *dye) {
    long n = (long)h * w; F *src = malloc(sizeof(F) * n * nl), *K = malloc(sizeof(F) * n * nl), *Q = malloc(sizeof(F) * n * nl), *cp = malloc(sizeof(F) * n * nl), *tmp = malloc(sizeof(F) * n);
    F ab[64], bb[64], cb[64], cq[64];                                                       /* 抑制剂隐式扩散的常系数 */
    memset(A, 0, sizeof(F) * n * nc); memset(I, 0, sizeof(F) * n * nl); memset(dye, 0, sizeof(F) * n * 3);
    for (int j = 0; j < np; j++) for (long p = 0; p < n; p++) C[j * n + p] = c0[j];
    for (int l = 0; l < nl; l++) { bb[l] = 1 + dt * di * (up[l] + dn[l] + (l == 0 ? 2 / H[0] : 0)) / H[l]; ab[l] = l ? -dt * di * up[l] / H[l - 1] : 0; cb[l] = l < nl - 1 ? -dt * di * dn[l] / H[l + 1] : 0; }
    for (int l = 0; l < nl; l++) { F m = bb[l] - (l ? ab[l] * cq[l - 1] : 0); cq[l] = cb[l] / m; bb[l] = 1 / m; }
    for (int s = 0; s < steps; s++) {
        F t = (s + 1) * dt; memset(src, 0, sizeof(F) * n * nl);
        for (int j = 0; j < nc; j++) {
            int l = of[j]; F wet = (t - dt / 2 - arrive[l]) / dt + (F).5, q = 1 / (H[l] * i50), r = kd[j] * dt; wet = wet < 0 ? 0 : wet > 1 ? 1 : wet; const F *restrict Sj = S + j * n, *restrict Il = I + l * n; F *restrict Aj = A + j * n, *restrict so = src + l * n;
            for (long p = 0; p < n; p++) { F d = (Sj[p] - Aj[p]) * (1 - exp(-r * wet / (1 + Il[p] * q))); Aj[p] += d; so[p] += d / (2 * dt); }
        }
        for (long p = 0; p < n * nl; p++) K[p] = hs;
        for (int j = 0; j < np; j++) { F q = pkc[j] / H[pl[j]]; const F *restrict Cj = C + j * n; F *restrict k = K + pl[j] * n; for (long p = 0; p < n; p++) k[p] += q * Cj[p]; }
        for (int l = 0; l < nl; l++) {
            F a = -dq * up[l], c = -dq * dn[l], b0 = dq * (up[l] + dn[l]); const F *restrict k = K + l * n, *restrict so = src + l * n; F *restrict cl = cp + l * n, *restrict q = Q + l * n;
            if (!l) for (long p = 0; p < n; p++) { F m = 1 / (b0 + k[p] * H[l]); cl[p] = c * m; q[p] = so[p] * m; }
            else { const F *restrict cu = cl - n, *restrict qu = q - n; for (long p = 0; p < n; p++) { F m = 1 / (b0 + k[p] * H[l] - a * cu[p]); cl[p] = c * m; q[p] = (so[p] - a * qu[p]) * m; } }
        }
        for (int l = nl - 2; l >= 0; l--) { const F *restrict cl = cp + l * n, *restrict qd = Q + (l + 1) * n; F *restrict q = Q + l * n; for (long p = 0; p < n; p++) q[p] -= cl[p] * qd[p]; }
        for (int j = 0; j < np; j++) {
            F r = pkc[j] * dt; F *restrict Cj = C + j * n; const F *restrict q = Q + pl[j] * n;
            for (long p = 0; p < n; p++) { F u = Cj[p] * (1 - exp(-r * q[p])); Cj[p] -= u; tmp[p] = u; }
            if (pk[j] >= 0) { F g = gain[pk[j]]; F *restrict y = dye + pk[j] * n; for (long p = 0; p < n; p++) y[p] += g * tmp[p]; }
            if (pi[j]) { F *restrict i = I + pl[j] * n; for (long p = 0; p < n; p++) i[p] += tmp[p]; }
        }
        for (int l = 0; l < nl; l++) { F *restrict i = I + l * n; if (!l) for (long p = 0; p < n; p++) i[p] *= bb[0]; else { const F *restrict u = i - n; for (long p = 0; p < n; p++) i[p] = (i[p] - ab[l] * u[p]) * bb[l]; } }
        for (int l = nl - 2; l >= 0; l--) { const F *restrict d = I + (l + 1) * n; F *restrict i = I + l * n; for (long p = 0; p < n; p++) i[p] -= cq[l] * d[p]; }
        if (nk > 0) for (int l = 0; l < nl; l++) blur(I + l * n, tmp, h, w, nk, ker);
    }
    free(src); free(K); free(Q); free(cp); free(tmp);
}
