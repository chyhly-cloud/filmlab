"""T55p: 分条 (strip-wise) 管线 —— 全分辨率照片的峰值内存。与整幅计算 (image.apply_to_image 的原路径) 逐位相同。

apply_to_image 的默认路径 (grain 模式、冲印店实测影调、线阵扫描仪的原生网格、closed_form 或染料云) 在这里按行条计算:

  1. 曝光: 照片行 → 光谱曝光 → log → 三角核重采样到原生网格的行 → exp。只在渲染需要时算, 不建整幅的照片 / 原生曝光
     (黑白 closed_form 需要整幅的曝光档范围, 只存原生网格的 H 一份)。
  2. 渲染: 原生网格按条渲染 (染料云 256 行条带、closed_form 256 行条), 每条的颗粒密度与平均密度立即重采样到照片网格的行
     (稀疏矩阵按行切出, 列号平移, 存储顺序不变, 所以每个输出值的累加顺序与整幅的 resample2 相同)。
     照片网格上只存 δ = D − D̄ (每层、每 ROWS 行一块; 用完即放)。
  3. 冲印店影调与颗粒传递 (finish_lab 的 grain 模式):
     - 定光锚的整帧平均: 彩色按行顺序累加 (= numpy 沿 axis 0 的逐行求和), 黑白按 numpy 的成对求和树 (PairwiseSum);
     - 分档系综 (_mean_fix) 的分组统计: 每组的和按像素顺序累加 (np.add.at 与 np.bincount 的逐元素顺序相同);
     - 截断像素 (T55m) 本来就是稀疏的, 用同一函数;
     - 信息字段 (mean_rel_shift 的整幅平均、slope_code_per_D 的中位数) 也逐位相同: 成对求和树、精确的分层计数选择。
  4. 冲印店软件 (Noritsu): 3 抽头锐化按条 (上下各 1 行); 色度高斯的 FFT 拆成逐行 / 逐列的一维变换, 顺序与归一化同
     scipy.fft.rfft2 / irfft2 (r2c 末轴 → c2c 首轴; 逆变换 c2c 首轴 → c2r 末轴, 最后乘 1/N), 只多一份复数频谱;
     截断像素附近的补算块 (_software_patched) 与原来同一窗口、同一函数。

不满足 eligible 的情形 (full 模式、对照选项、显式银粒、反转片、Frontier、metering="average"、keep_render …) 用原来的整幅路径。
"""
import itertools
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

ENABLED = True                 # False: 一律走整幅路径 (只为对照 / 测试)
ROWS = 64                      # 照片网格的行条 (须整除 image.SOFTWARE_TILE)
SUB_ROWS = 64                  # 原生网格曝光的小块行数 (只影响速度与内存)
TRIM_EVERY = 4                 # 最后一遍里每处理这么多条就 malloc_trim 一次
EXTRA = 2                      # 渲染: 在途 + 待重采样的条带数上限 = workers + EXTRA


# ------------------------------------------------------------------ 条件 --
def eligible(ex, mode, lab, grain_density, keep_render, sc, grid, method, metering):
    """能否走分条管线 (否则走整幅路径; 两者结果逐位相同, 只是内存不同)。"""
    from . import image as I
    from .render import choose_method
    if not ENABLED or mode != "grain" or lab is None or grain_density != "film" or keep_render or metering != "fixed":
        return False
    if sc is None or grid is None or not sc.native or I.GAUSS_IMPL != "continuous":
        return False
    if sc.usm_amount > 0 and sc.usm_sigma_px >= 0.05:          # 只支持 3 抽头锐化 (Noritsu); USM 走整幅
        return False
    if sc.chroma_sigma_px >= 0.05 and sc.chroma_threshold > 0:
        return False
    if I.SOFTWARE_TILE % ROWS:
        return False
    rgb = ex.rgb
    if rgb.dtype != np.float64 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.flags.c_contiguous:
        return False
    em = ex.emulsion
    if em.path == "dye":
        return em.curve.design != "reversal"
    return choose_method(em, tuple(grid["shape_native"]), grid["px_native"], method) == "closed_form"


# ------------------------------------------------------------ 数值工具 --
def _sub_rows(A, n0, n1):
    """CSR 矩阵 A 的第 n0:n1 行, 列平移到 [k0, k1) (存储顺序不变) → (子矩阵, k0, k1)。"""
    from scipy import sparse
    s = A[n0:n1]
    k0, k1 = int(s.indices.min()), int(s.indices.max()) + 1
    sub = sparse.csr_matrix((s.data, s.indices - k0, s.indptr - s.indptr[0]), shape=(n1 - n0, k1 - k0))
    return sub, k0, k1


def _resample_rows(sub, Ax, X):
    """image.resample2 的一条: X = 输入的 [k0, k1) 行 ((k, w) 或 (k, w, C)) → 输出的对应行。"""
    if X.ndim == 2:
        return (Ax @ (sub @ X).T).T
    out = np.empty((sub.shape[0], Ax.shape[0], X.shape[2]))
    for c in range(X.shape[2]):
        out[..., c] = (Ax @ (sub @ X[..., c]).T).T
    return out


class PairwiseSum:
    """numpy 对 C 连续数组整体求和 (np.mean / np.sum, axis=None) 的成对求和树, 按顺序分块喂入, 逐位相同。
    树: n > 8 时在 n2 = n/2 − (n/2 mod 8) 处二分; 叶 (≤ LEAF 个元素) 交给 np.add.reduce (同一成对求和)。"""
    LEAF = 8192

    def __init__(self, n):
        self.n = int(n)
        self.bounds = []

        def build(a, m):
            if m <= self.LEAF:
                self.bounds.append(a)
                return len(self.bounds) - 1
            m2 = m // 2
            m2 -= m2 % 8
            return (build(a, m2), build(a + m2, m - m2))

        self.tree = build(0, self.n)
        self.bounds.append(self.n)
        self.sums = []
        self.carry = None

    def feed(self, x):
        x = np.ravel(x)
        if self.carry is not None:
            x = np.concatenate([self.carry, x]); self.carry = None
        i = 0
        while len(self.sums) < len(self.bounds) - 1:
            j = len(self.sums)
            need = self.bounds[j + 1] - self.bounds[j]
            if x.size - i < need:
                break
            self.sums.append(float(np.add.reduce(x[i:i + need])))
            i += need
        if i < x.size:
            self.carry = x[i:].copy()

    def total(self):
        assert len(self.sums) == len(self.bounds) - 1 and self.carry is None, "PairwiseSum: 数据不完整"

        def ev(t):
            return self.sums[t] if isinstance(t, int) else ev(t[0]) + ev(t[1])
        return ev(self.tree)


def _sortkey(v):
    """float64 → 保序的 uint64。"""
    b = np.ascontiguousarray(v, np.float64).ravel().view(np.uint64)
    neg = (b >> np.uint64(63)).astype(bool)
    return np.where(neg, ~b, b | np.uint64(1 << 63))


class ExactMedian:
    """np.median 的精确值 (中间一个或两个次序统计量的平均), 三遍分层计数: 前 16 位、再 16 位的直方图, 最后收集剩下的值。"""

    def __init__(self, n):
        self.n = int(n)
        k = self.n // 2
        self.ranks = [k - 1, k] if self.n % 2 == 0 else [(self.n - 1) // 2]
        self.h1 = np.zeros(1 << 16, np.int64)
        self.h2 = {}
        self.vals = {}

    @staticmethod
    def _locate(hist, rank):
        cs = np.cumsum(hist)
        b = int(np.searchsorted(cs, rank, side="right"))
        return b, rank - (int(cs[b - 1]) if b > 0 else 0)

    def feed1(self, v):
        self.h1 += np.bincount((_sortkey(v) >> np.uint64(48)).astype(np.int64), minlength=1 << 16)

    def end1(self):
        self.t1 = [self._locate(self.h1, r) for r in self.ranks]      # (16 位前缀, 前缀内的名次)
        for p, _ in self.t1:
            self.h2.setdefault(p, np.zeros(1 << 16, np.int64))

    def feed2(self, v):
        key = _sortkey(v)
        top = (key >> np.uint64(48)).astype(np.int64)
        for p, h in self.h2.items():
            sel = key[top == p]
            if sel.size:
                h += np.bincount(((sel >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.int64), minlength=1 << 16)

    def end2(self):
        self.t2 = []
        for p, r in self.t1:
            q, r2 = self._locate(self.h2[p], r)
            self.t2.append(((p << 16) | q, r2))
            self.vals.setdefault((p << 16) | q, [])
        self.h1 = self.h2 = None

    def feed3(self, v):
        key = _sortkey(v)
        top = (key >> np.uint64(32)).astype(np.int64)
        for p, lst in self.vals.items():
            sel = np.asarray(v).ravel()[top == p]
            if sel.size:
                u, c = np.unique(sel, return_counts=True)
                lst.append((u, c))

    def result(self):
        out = []
        for p, r in self.t2:
            lst = self.vals[p]
            u = np.concatenate([a for a, _ in lst]); c = np.concatenate([b for _, b in lst])
            o = np.argsort(u, kind="stable")
            u, c = u[o], c[o]
            cs = np.cumsum(c)
            out.append(u[int(np.searchsorted(cs, r, side="right"))])
        return np.mean(np.array(out, np.float64))


def gauss_rows(get_rows, put_rows, h, w, s, rows=ROWS, cols=256):
    """image._gauss(a, s) 的分条版 (逐位相同): get_rows(r0, r1) → a[r0:r1]; put_rows(r0, r1, 结果)。
    反射延拓 → 逐行 rfft → 逐列 fft → 乘 MTF → 逐列 ifft (不归一) → 逐行 irfft (不归一) → 乘 1/(H·W) → 裁掉延拓。
    与 scipy.fft.rfft2 / irfft2 (ducc0: r2c 末轴再 c2c 其余轴; c2c 其余轴再 c2r 末轴, 归一化系数乘在最后一步) 同一分解;
    每个一维变换与批量大小无关。峰值内存: 一份 (H, W/2 + 1) 的复数频谱。"""
    from scipy import fft
    pad = int(np.ceil(4 * s)) + 2
    Hp, Wp = h + 2 * pad, w + 2 * pad
    Wc = Wp // 2 + 1
    X = np.empty((Hp, Wc), complex)
    ridx = np.pad(np.arange(h), pad, mode="reflect")
    for r0 in range(0, Hp, rows):
        r1 = min(Hp, r0 + rows)
        idx = ridx[r0:r1]
        lo, hi = int(idx.min()), int(idx.max()) + 1
        blk = np.asarray(get_rows(lo, hi))[idx - lo]
        X[r0:r1] = fft.rfft(np.pad(blk, ((0, 0), (pad, pad)), mode="reflect"), axis=1, workers=-1)
    for c0 in range(0, Wc, cols):
        c1 = min(Wc, c0 + cols)
        X[:, c0:c1] = fft.fft(X[:, c0:c1], axis=0, workers=-1)
    fy = fft.fftfreq(Hp)[:, None]; fx = fft.rfftfreq(Wp)[None, :]
    for r0 in range(0, Hp, rows):
        r1 = min(Hp, r0 + rows)
        X[r0:r1] *= np.exp(-2.0 * np.pi ** 2 * s * s * (fy[r0:r1] * fy[r0:r1] + fx * fx))
    for c0 in range(0, Wc, cols):
        c1 = min(Wc, c0 + cols)
        X[:, c0:c1] = fft.ifft(X[:, c0:c1], axis=0, norm="forward", workers=-1)
    fct = 1.0 / (Hp * Wp)
    for r0 in range(pad, pad + h, rows):
        r1 = min(pad + h, r0 + rows)
        y = fft.irfft(X[r0:r1], n=Wp, axis=1, norm="forward", workers=-1)
        y *= fct
        put_rows(r0 - pad, r1 - pad, y[:, pad:pad + w])
    del X


def _release():
    """把 glibc 各 arena 的空闲内存还给系统 (逐块释放的 δ 在堆中间; 否则常驻内存远高于实际在用的)。"""
    from .render import _trim
    _trim()


def _trim_mt(nw):
    """多线程阶段之后 (每个线程有自己的 arena)。"""
    if nw > 1:
        _release()


def _imap(fn, items, nw, ahead=1):
    """有序的并行 map (线程; numpy 的逐元素运算释放 GIL), 最多 nw × ahead 个结果在途。nw = 1 时就在本线程。"""
    items = list(items)
    if nw <= 1 or len(items) <= 1:
        for it in items:
            yield fn(it)
        return
    with ThreadPoolExecutor(nw) as pool:
        futs = [pool.submit(fn, it) for it in items[:nw * ahead]]
        nxt = len(futs)
        for i in range(len(items)):
            r = futs[i].result()
            futs[i] = None
            if nxt < len(items):
                futs.append(pool.submit(fn, items[nxt])); nxt += 1
            yield r


# ---------------------------------------------------------------- 曝光 --
class _Exposure:
    """照片的线性 RGB → 原生网格的曝光 H 的任意行 (apply_to_image 的同一运算: 逐行条的光谱曝光、× scale、
    clip 1e-30、log、resample2、exp)。"""

    def __init__(self, ex, shp):
        from .image import _resample_matrix
        self.rgb, self.resp, self.scale = ex.rgb, ex.resp, ex.scale
        self.bw = ex.emulsion.film.is_bw
        h, w = self.rgb.shape[:2]
        self.shp = tuple(shp)
        self.same = self.shp == (h, w)
        if not self.same:
            self.Ay, self.Ax = _resample_matrix(h, self.shp[0]), _resample_matrix(w, self.shp[1])

    def photo_logH(self, k0, k1):
        e = self.resp(self.rgb[k0:k1])
        if self.bw:
            H = e[..., 0] * self.scale
        else:
            H = e; H *= self.scale
        del e
        np.clip(H, 1e-30, None, out=H)
        return np.log(H, out=H)

    def native_H(self, n0, n1):
        if self.same:
            lH = self.photo_logH(n0, n1)
        else:
            sub, k0, k1 = _sub_rows(self.Ay, n0, n1)
            lH = _resample_rows(sub, self.Ax, self.photo_logH(k0, k1))
        return np.exp(lH, out=lH)


# --------------------------------------------------- 原生网格 → 照片网格 --
class _ToPhoto:
    """渲染条 (原生网格的行, 任意顺序到达) → 照片网格的 ROWS 行条 (按顺序交给 sink)。
    = image._to_output_grid (resample2 of density 与 mean), 逐位相同。"""

    def __init__(self, shp_native, shp_photo, sink):
        from .image import _resample_matrix
        self.hn = shp_native[0]
        h, w = shp_photo
        self.same = tuple(shp_native) == tuple(shp_photo)
        if not self.same:
            Ay, self.Ax = _resample_matrix(shp_native[0], h), _resample_matrix(shp_native[1], w)
        self.strips = []
        for i0 in range(0, h, ROWS):
            i1 = min(h, i0 + ROWS)
            if self.same:
                self.strips.append((i0, i1, None, i0, i1))
            else:
                self.strips.append((i0, i1) + _sub_rows(Ay, i0, i1))
        self.next = 0
        self.buf = {}                                    # 原生起始行 → (D, Dm)
        self.sink = sink

    def put(self, n0, D, Dm):
        self.buf[n0] = (D, Dm)

    def _gather(self, k0, k1):
        parts = []
        r = k0
        for n0 in sorted(self.buf):
            D, Dm = self.buf[n0]
            n1 = n0 + D.shape[0]
            if n1 <= r:
                continue
            if n0 > r:
                return None                              # 缺一段 (还没渲染完)
            take = slice(r - n0, min(n1, k1) - n0)
            parts.append((D[take], Dm[take]))
            r = min(n1, k1)
            if r >= k1:
                break
        if r < k1:
            return None
        if len(parts) == 1:
            return parts[0]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def drain(self):
        while self.next < len(self.strips):
            i0, i1, sub, k0, k1 = self.strips[self.next]
            got = self._gather(k0, k1)
            if got is None:
                return
            D, Dm = got
            if not self.same:
                D, Dm = _resample_rows(sub, self.Ax, D), _resample_rows(sub, self.Ax, Dm)
            self.sink(i0, i1, D, Dm)
            self.next += 1
            lo = self.strips[self.next][3] if self.next < len(self.strips) else self.hn
            for n0 in list(self.buf):
                D, Dm = self.buf[n0]
                n1 = n0 + D.shape[0]
                if n1 <= lo:
                    del self.buf[n0]
                elif n0 < lo:                            # 只留下以后还要用的行
                    del self.buf[n0]
                    self.buf[lo] = (D[lo - n0:].copy(), Dm[lo - n0:].copy())

    def done(self):
        return self.next == len(self.strips)


def _run(jobs, nw, tp):
    """并行运行渲染条 (每个 job 返回 (原生起始行, D, Dm)), 结果交给 tp (_ToPhoto) 并按顺序输出照片行条。
    在途 + 已完成但还不能重采样的条带数 ≤ nw + EXTRA (内存上限)。"""
    jobs = list(jobs)
    if nw <= 1:
        for j in jobs:
            tp.put(*j()); tp.drain()
        return
    limit = nw + EXTRA
    trimmed = 0
    it = iter(jobs)
    with ThreadPoolExecutor(nw) as pool:
        pending = set()
        for j in itertools.islice(it, nw):
            pending.add(pool.submit(j))
        exhausted = False
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                tp.put(*f.result())
            tp.drain()
            if tp.next - trimmed >= TRIM_EVERY:            # 已交出的块释放在堆中间
                trimmed = tp.next
                _release()
            while not exhausted and len(pending) < nw and len(pending) + len(tp.buf) < limit:
                j = next(it, None)
                if j is None:
                    exhausted = True
                    break
                pending.add(pool.submit(j))
    assert tp.done()




# ------------------------------------------------------------------ 主体 --
class _Display:
    """finish_lab grain 模式里 "照片显示出来的样子" 的任意行: sRGB 输入截到 0–1; 广色域 (T55l) 在照片自己的空间里截到 0–1。"""

    def __init__(self, rgb, G):
        self.rgb, self.G = rgb, G
        self.Gi = None if G is None else np.linalg.inv(G)

    def rows(self, r0, r1):
        x = self.rgb[r0:r1]
        if self.G is None:
            return np.clip(x, 0.0, 1.0)
        y = x @ self.G.T
        np.clip(y, 0.0, 1.0, out=y)
        return y @ self.Gi.T


def _drows(dl, a0, a1):
    """按 ROWS 行分块存的照片网格数组 (dict: 块起始行 → 块) 的第 a0:a1 行。"""
    parts, r = [], a0
    while r < a1:
        b0 = (r // ROWS) * ROWS
        blk = dl[b0]
        e = min(a1, b0 + blk.shape[0])
        parts.append(blk[r - b0:e - b0])
        r = e
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _gather(dl, r, cc):
    out = np.empty(r.size)
    blk = (r // ROWS) * ROWS
    for b in np.unique(blk):
        s = blk == b
        out[s] = dl[int(b)][r[s] - b, cc[s]]
    return out


def run(ex, sc, grid, seed, method, nw, timing, lab):
    """分条管线: 原生网格的渲染 + finish_lab 的 grain 模式。返回 (输出, finish 的信息)。"""
    from . import dye, silver
    from . import image as I
    from .labtone import tone
    from .render import DYE_BAND_ROWS, STRIP_ROWS, _SilverGaussian, _trim, choose_method
    em = ex.emulsion
    bw = em.film.is_bw
    L = 1 if bw else 3
    h, w = ex.rgb.shape[:2]
    shp = tuple(grid["shape_native"])
    pxn = grid["px_native"]
    hn = shp[0]
    expo = _Exposure(ex, shp)
    disp = _Display(ex.rgb, ex.gamut)
    want_clip = I.CLIP_ANCHOR != "off"

    # ---- 照片网格的接收端: δ (分块)、定光锚的整帧平均、截断像素的 D̄ (稀疏) ----
    delta = [dict() for _ in range(L)]
    anchor = [PairwiseSum(h * w) if bw else np.zeros(3)]
    sites = [dict(hi=[], lo=[]) for _ in range(L)]

    def site_masks(i0, i1):
        rd = disp.rows(i0, i1)
        if not bw:
            return [(rd[..., c] >= I._V_HI, rd[..., c] <= I._V_LO) for c in range(3)]
        if ex.gamut is None and not ((rd.min(-1) >= 0.99).any() or (rd.max(-1) <= 1e-6).any()):
            return [None]                                   # 亮度到不了 255 / 0 (sRGB 输入, 通道在 0–1 内)
        Yd = rd @ I.LUMA_709
        code = 255.0 * I.srgb_encode(Yd if ex.gamut is None else np.minimum(Yd, 1.0))
        return [(code >= 255.0 - I.CLIP_CODE_TOL, code <= I.CLIP_CODE_TOL)]

    def sink(i0, i1, D, Dm):
        D3 = D.reshape(i1 - i0, w, L); Dm3 = Dm.reshape(i1 - i0, w, L)
        for c in range(L):
            d = np.array(D3[..., c])                        # δ = D − D̄ (finish_lab: delta = D; delta -= Dm)
            d -= Dm3[..., c]
            delta[c][i0] = d
        if bw:
            anchor[0].feed(Dm3)
        else:                                               # = Dm.reshape(-1, 3).sum(0) 的逐行顺序
            anchor[0] = np.concatenate([anchor[0][None], Dm3.reshape(-1, 3)]).sum(0)
        if want_clip:
            for c, mk in enumerate(site_masks(i0, i1)):
                if mk is None:
                    continue
                for side, msk in zip(("hi", "lo"), mk):
                    r, cc = np.nonzero(msk)
                    if r.size:                              # 行列号用 int32 存 (只作下标, 值不变)
                        sites[c][side].append(((r + i0).astype(np.int32), cc.astype(np.int32), Dm3[..., c][r, cc]))

    tp = _ToPhoto(shp, (h, w), sink)
    sp = em.spec
    sg = Hn = None
    if em.path == "dye":
        rev = em.curve.design == "reversal"
        sig = max(float(np.max(dye.cloud_sigma_um(sp, c))) for c in range(3)) / pxn
        margin = int(np.ceil(4 * sig)) if sig > 0.3 else 0

        def mean_rows(a0, a1, out=None):                   # 原生网格第 a0:a1 行的平均密度 (曝光按小块算)
            out = np.empty((a1 - a0, shp[1], 3)) if out is None else out
            for s0 in range(a0, a1, SUB_ROWS):
                s1 = min(a1, s0 + SUB_ROWS)
                out[s0 - a0:s1 - a0] = em.mean_density(expo.native_H(s0, s1))
            return out

        def band(bi):                                       # = render._render_dye 的一个条带 (同一随机数流)
            r0 = bi * DYE_BAND_ROWS
            r1 = min(hn, r0 + DYE_BAND_ROWS)
            a0, a1 = max(0, r0 - margin), min(hn, r1 + margin)
            tgt = mean_rows(a0, a1)
            dye.apply_dye_grain(sp, tgt, pxn, np.random.default_rng([int(seed) & 0xFFFFFFFF, bi, 7]), reversal=rev, strength=1.0)
            D = tgt[r0 - a0:r1 - a0] if a0 == r0 and a1 == r1 else tgt[r0 - a0:r1 - a0].copy()
            del tgt
            return r0, D, mean_rows(r0, r1)                 # D̄ 重算 (逐行的同一运算), 不在显影时多占一份

        jobs = [lambda bi=bi: band(bi) for bi in range(len(range(0, hn, DYE_BAND_ROWS)))]
    else:
        Hn = np.empty(shp)

        def hrows(r0):
            Hn[r0:r0 + SUB_ROWS] = expo.native_H(r0, min(hn, r0 + SUB_ROWS))
        for _ in _imap(hrows, range(0, hn, SUB_ROWS), nw):
            pass
        sg = _SilverGaussian(sp, Hn, pxn, seed, 0.0)
        dscale = silver.density_scale(sp)

        def strip(r0):                                      # = render(): D = −log10 T · 漫射系数, mean = 特性曲线
            Hs = Hn[r0:r0 + STRIP_ROWS]
            D = -np.log10(np.clip(sg.strip(Hs, r0), 1e-12, None)) * dscale
            return r0, D, em.mean_density(Hs)

        jobs = [lambda r0=r0: strip(r0) for r0 in range(0, hn, STRIP_ROWS)]
    _run(jobs, nw, tp)
    del tp, jobs, sg, Hn
    if nw > 1:
        _trim()
    res, info = _finish(ex, sc, grid, tone(lab, "bw" if bw else "colour"), timing, lab, delta, anchor[0], sites, want_clip,
                        disp, nw)
    info["method"] = choose_method(em, shp, pxn, method)
    return res, info


def _finish(ex, sc, grid, T, timing, lab, delta, anchor, sites, want_clip, disp, nw):
    """finish_lab 的 grain 模式 (film 底片、照片的印片位置, T55j; 截断像素, T55m), 分条, 逐位相同。"""
    from . import image as I
    em = ex.emulsion
    bw = em.film.is_bw
    L = 1 if bw else 3
    h, w = ex.rgb.shape[:2]
    N = h * w
    G = ex.gamut
    strips = [(i0, min(h, i0 + ROWS)) for i0 in range(0, h, ROWS)]
    info = dict(mode="grain", lab=lab, method=None, scanner=sc.name, lab_px=None)
    m = I.lab_anchor(ex, None, timing, g=(np.array([anchor.total()]) / N) if bw else anchor / N)
    mc = I.clip_anchor(ex, m)
    info["clip_anchor"] = dict(kind=I.CLIP_ANCHOR, D=None if mc is None else mc.tolist())
    clip = None
    if mc is not None and want_clip:                       # = image._clip_sites: (行, 列, u_film = D̄ − m_c), 行优先
        clip = []
        for c in range(L):
            cs = {}
            for side in ("hi", "lo"):
                lst = sites[c][side]
                if lst:
                    r = np.concatenate([a for a, _, _ in lst]); cc = np.concatenate([b for _, b, _ in lst])
                    dm = np.concatenate([x for _, _, x in lst])
                else:
                    r, cc, dm = np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0)
                lst.clear()
                dm -= mc[c]
                cs[side] = (r, cc, dm)
            clip.append(cs)
    info["grain_density"] = "film"; info["print_position"] = "photo"
    info["anchor_D"] = np.asarray(m).tolist(); info["timing"] = timing
    dec = lambda c: I.srgb_decode(np.clip(c, 0.0, 255.0) / 255.0)

    def u_of(c, rd):                                        # 照片的印片位置 u_p (finish_lab 的同一运算)
        if bw:
            Yd = rd @ I.LUMA_709
            return T[0].u_of(255.0 * I.srgb_encode(Yd if G is None else np.minimum(Yd, 1.0)))
        x = rd[..., c]
        return T[c].u_of(255.0 * I.srgb_encode(x if G is None else np.minimum(x, 1.0)))

    def g(c, x):
        return dec(T[c].code_of(x))

    stats, changed, clip_info = [], [], []
    medians = [ExactMedian(N) for _ in range(L)]
    for c in range(L):
        dl, med = delta[c], medians[c]
        # 第 1 遍: 分档 k = floor(u / 0.02) 的直方图 (整数计数, 合并与顺序无关); k 暂存为 int32
        kst, cnt, off = {}, None, None

        def p1(st, c=c):
            u = u_of(c, disp.rows(*st))
            return st[0], np.floor(u / I.MEAN_FIX_BIN).astype(np.int64), T[c].slope(u)
        for i0, k, sl in _imap(p1, strips, nw):
            med.feed1(sl)
            lo, hi = int(k.min()), int(k.max())
            if off is None:
                off, cnt = lo, np.zeros(hi - lo + 1, np.int64)
            if lo < off:
                cnt = np.concatenate([np.zeros(off - lo, np.int64), cnt]); off = lo
            if hi - off + 1 > cnt.size:
                cnt = np.concatenate([cnt, np.zeros(hi - off + 1 - cnt.size, np.int64)])
            cnt[lo - off:hi - off + 1] += np.bincount((k - lo).ravel(), minlength=hi - lo + 1)
            kst[i0] = k.astype(np.int32)
        med.end1()
        _trim_mt(nw)
        kmin, Nb = off, cnt.astype(float)
        grp = np.zeros(Nb.size, np.int64); gi, acc = 0, 0.0         # = _mean_fix 的分档合并规则
        nz = np.nonzero(Nb)[0]
        for j in nz:
            grp[j] = gi; acc += Nb[j]
            if acc >= I.EXP_BIAS_MIN:
                gi, acc = gi + 1, 0.0
        if acc > 0 and gi > 0:
            grp[nz[grp[nz] == gi]] = gi - 1
        ng = int(grp[nz].max()) + 1
        GN = np.zeros(ng); np.add.at(GN, grp[nz], Nb[nz])
        # 第 2 遍: 每组 δ 的和 (按像素顺序累加, = np.bincount(weights=…))
        accD = np.zeros(ng)
        for i0, _ in strips:
            np.add.at(accD, grp[kst[i0] - kmin].ravel(), dl[i0].ravel())
        Ed = accD / GN
        # 第 3 遍: 每组 r = g(u + δ) / g(u + E[δ]) 的和; 截断像素上的 u_p
        cs = clip[c] if clip is not None else None
        su = srow = None
        if cs is not None:
            su = {side: np.empty(cs[side][0].size) for side in cs}
            srow = {side: np.searchsorted(cs[side][0], [s[0] for s in strips] + [h]) for side in cs}

        def p3(st, c=c):
            i0, i1 = st
            u = u_of(c, disp.rows(i0, i1))
            gidx = grp[kst[i0] - kmin]
            t = g(c, u.ravel() + Ed[gidx.ravel()])
            y1 = g(c, u + dl[i0])
            return gidx, np.where(t > I.EPS, y1.ravel() / np.maximum(t, I.EPS), 1.0), u, T[c].slope(u)
        accR = np.zeros(ng)
        for si, (gidx, r, u, sl) in enumerate(_imap(p3, strips, nw)):
            np.add.at(accR, gidx.ravel(), r)
            med.feed2(sl)
            if cs is not None:
                i0 = strips[si][0]
                for side in cs:
                    a, b = srow[side][si], srow[side][si + 1]
                    if b > a:
                        su[side][a:b] = u[cs[side][0][a:b] - i0, cs[side][1][a:b]]
        med.end2()
        del kst
        _trim_mt(nw)
        R = accR / GN
        Rd = np.where(R > 0, R, 1.0)
        stats.append((kmin, grp, Rd))
        # 截断像素 (T55m; = image._clipped_factor, 只在这些稀疏像素上)
        ch = None
        if cs is not None:
            gf = lambda x, c=c: g(c, x)
            parts, cnt_ = [], {}
            for side, (r, cc, uf) in cs.items():
                cnt_[f"n_{side}"] = int(r.size)
                if r.size == 0:
                    cnt_[f"changed_{side}"] = 0
                    continue
                up = su[side]
                sel = uf > up if side == "hi" else uf < up
                cnt_[f"moved_{side}"] = int(sel.sum())
                cnt_[f"changed_{side}"] = 0
                if not sel.any():
                    continue
                r_, cc_, uu, ups = r[sel], cc[sel], uf[sel], up[sel]
                dd = _gather(dl, r_, cc_)
                y1 = I._mean_fix(gf(uu + dd), uu, dd, gf)
                y0 = gf(uu)
                new = np.where(y0 > I.EPS, y1 / np.maximum(y0, I.EPS), 1.0)
                gid = grp[np.floor(ups / I.MEAN_FIX_BIN).astype(np.int64) - kmin]   # 这些像素原来的 fc (同一逐元素运算)
                y1o, y0o = gf(ups + dd) / Rd[gid], gf(ups)
                old = np.where(y0o > I.EPS, y1o / np.maximum(y0o, I.EPS), 1.0)
                chm = new != old
                cnt_[f"changed_{side}"] = int(chm.sum())
                if chm.any():
                    parts.append((r_[chm], cc_[chm], new[chm], old[chm]))
            clip_info.append(cnt_)
            if parts:
                r_, cc_, nw_, od_ = (np.concatenate([p[i] for p in parts]) for i in range(4))
                o = np.lexsort((cc_, r_))                    # 行优先 (分条查找用)
                ch = (r_[o], cc_[o], nw_[o], od_[o])
        changed.append(ch)
        if clip is not None:
            clip[c] = su = cs = None
    if clip is not None:
        info["clipped"] = clip_info

    def fc_rows(c, a0, a1, rd):
        """第 a0:a1 行的颗粒因子 fc (含截断像素的新值) 与 u_p。"""
        kmin, grp, Rd = stats[c]
        u = u_of(c, rd)
        gidx = grp[np.floor(u / I.MEAN_FIX_BIN).astype(np.int64) - kmin]
        y1 = g(c, u + _drows(delta[c], a0, a1)) / Rd[gidx]
        y0 = g(c, u)
        fc = np.where(y0 > I.EPS, y1 / np.maximum(y0, I.EPS), 1.0)
        ch = changed[c]
        if ch is not None:
            a, b = np.searchsorted(ch[0], [a0, a1])
            if b > a:
                fc[ch[0][a:b] - a0, ch[1][a:b]] = ch[2][a:b]
        return fc, u

    out = np.empty((h, w, 3))
    pws = [PairwiseSum(N) for _ in range(L)]
    if bw:
        res = _final_bw(ex, sc, grid["ccd_axis"], T, delta, disp, strips, nw, fc_rows, out, pws[0], medians[0], info)
    else:
        res = _final_colour(ex, sc, grid["ccd_axis"], T, delta, disp, strips, nw, fc_rows, out, pws, medians, changed)
    info["slope_code_per_D"] = [float(md.result()) for md in medians]
    if bw:                                                  # 键的顺序同 finish_lab
        info["desaturated_fraction"] = info.pop("desaturated_fraction")
    info["mean_rel_shift"] = [p.total() / N - 1.0 for p in pws]
    return res, info


def _final_bw(ex, sc, ccd, T, delta, disp, strips, nw, fc_rows, out, pw, med, info):
    """黑白 (finish_lab): 中性因子 k、冲印店的 3 抽头锐化 (亮度的编码差; 上下各 1 行)、超白去饱和 (T55c)。
    截断像素的补算 (_software_patched) 对纯 3 抽头锐化就是对新值整幅锐化: 补算块内的像素离窗边 ≥ 4 行, 块外的像素
    3 × 3 邻域里没有改过的值。"""
    from . import image as I
    h = ex.rgb.shape[0]
    G = ex.gamut
    halo = 1 if (sc.sharpen_kx or sc.sharpen_ky) else 0

    def blk(st):
        i0, i1 = st
        a0, a1 = max(0, i0 - halo), min(h, i1 + halo)
        rd = disp.rows(a0, a1)
        k, u = fc_rows(0, a0, a1, rd)
        core = slice(i0 - a0, i1 - a0)
        fc_core, sl = k[core].copy(), T[0].slope(u[core])
        Yl = rd @ I.LUMA_709
        Yp = np.clip(Yl * k, 0.0, 1.0)
        e0 = I.srgb_encode(Yl)
        dY = I._sharpen3(I.srgb_encode(Yp) - e0, sc.sharpen_kx, sc.sharpen_ky, ccd)
        Yp = np.clip(I.srgb_decode(np.clip(e0 + dY, 0.0, 1.0)), 0.0, 1.0)
        k = np.where(Yl > I.EPS, Yp / np.maximum(Yl, I.EPS), 1.0)
        o = rd[core] * k[core][..., None]
        Yp = Yp[core]
        mx = o.max(-1) if G is None else (o @ G.T).max(-1)
        over = mx > 1.0
        if over.any():
            t = np.clip((1.0 - Yp[over]) / np.maximum(mx[over] - Yp[over], I.EPS), 0.0, 1.0)
            o[over] = Yp[over][:, None] + t[:, None] * (o[over] - Yp[over][:, None])
        return o, fc_core, sl, int(over.sum())

    n_over = 0
    for si, (o, fc, sl, no) in enumerate(_imap(blk, strips, nw)):
        i0, i1 = strips[si]
        out[i0:i1] = o
        pw.feed(fc)
        med.feed3(sl)
        n_over += no
        if si > 0:                                          # 上一块: 本条 (已完成) 是最后一个用到它的
            delta[0].pop(strips[si - 1][0], None)
            if si % TRIM_EVERY == 0:                        # 释放的 δ 块在堆中间, 要 trim 才还给系统
                _release()
    delta[0].clear()
    info["desaturated_fraction"] = float(n_over / (out.shape[0] * out.shape[1]))
    return out[..., 0] if ex.mono_input else out


def _final_colour(ex, sc, ccd, T, delta, disp, strips, nw, fc_rows, out, pws, meds, changed):
    """彩色 (finish_lab): 每层 f_c 乘到对应通道; 冲印店软件作用于编码差 (亮度 3 抽头锐化、色度高斯);
    截断像素附近按原来的块 (_software_patched 的窗口与函数) 用新值补算。"""
    from . import image as I
    from scipy.ndimage import maximum_filter
    h, w = ex.rgb.shape[:2]
    G = ex.gamut
    enc, dec_ = (I.srgb_encode, I.srgb_decode) if G is None else (I._encode_signed, I._decode_signed)
    S = I.SOFTWARE_TILE
    # 改了的像素 (任一通道) → 作用范围与补算块
    patch_rows, infl, P = {}, None, 0
    if any(x is not None for x in changed):
        M = np.zeros((h, w), np.uint8)
        for ch in changed:
            if ch is not None:
                M[ch[0], ch[1]] = 1
        R = I._software_radius(sc, False)
        infl = (maximum_filter(M, size=2 * R + 1, mode="constant") if R > 0 else M).astype(bool)
        del M
        P = 2 * R + 2
        for y0 in range(0, h, S):
            xs = [x0 for x0 in range(0, w, S) if infl[y0:y0 + S, x0:x0 + S].any()]
            if xs:
                patch_rows[y0] = xs

    def c1(st):
        i0, i1 = st
        rd = disp.rows(i0, i1)
        o = np.empty_like(rd)
        fcs, sls = [], []
        for c in range(3):
            fc, u = fc_rows(c, i0, i1, rd)
            o[..., c] = rd[..., c] * fc
            fcs.append(fc); sls.append(T[c].slope(u))
        ev = enc(rd)
        d = enc(o)
        del o
        d -= ev
        dnew = d.copy() if patch_rows else None
        for c, ch in enumerate(changed):                    # 整幅那一遍: 改了的通道用原来的值 (d_old)
            if ch is None:
                continue
            a, b = np.searchsorted(ch[0], [i0, i1])
            if b > a:
                r_, c_ = ch[0][a:b] - i0, ch[1][a:b]
                d[r_, c_, c] = enc(rd[r_, c_, c] * ch[3][a:b]) - ev[r_, c_, c]
        return d @ I._YCC.T, dnew, fcs, sls

    patches = {}
    rolling = []                                            # 补算窗口所需的 d_new 行 (滚动)
    pending = sorted(patch_rows)

    def do_patches(upto):
        while pending and min(h, pending[0] + S + P) <= upto:
            y0 = pending.pop(0)
            wy0, wy1 = max(0, y0 - P), min(h, y0 + S + P)
            win = np.concatenate([d[max(0, wy0 - r0):wy1 - r0] for r0, d in rolling if r0 < wy1 and r0 + d.shape[0] > wy0])
            for x0 in patch_rows[y0]:
                tm = infl[y0:y0 + S, x0:x0 + S]
                wx0 = max(0, x0 - P)
                sub = I._software(win[:, wx0:min(w, x0 + S + P)].copy(), sc, False, ccd)
                bl = sub[y0 - wy0:y0 - wy0 + tm.shape[0], x0 - wx0:x0 - wx0 + tm.shape[1]]
                patches.setdefault(y0, []).append((x0, tm, bl[tm]))
            keep = pending[0] - P if pending else h
            rolling[:] = [(r0, d) for r0, d in rolling if r0 + d.shape[0] > keep]

    for si, (ycc, dnew, fcs, sls) in enumerate(_imap(c1, strips, nw)):
        i0, i1 = strips[si]
        out[i0:i1] = ycc
        for c in range(3):
            pws[c].feed(fcs[c]); meds[c].feed3(sls[c])
            delta[c].pop(i0, None)
        if si % TRIM_EVERY == TRIM_EVERY - 1:               # 释放的 δ 块在堆中间, 要 trim 才还给系统
            _release()
        if patch_rows:
            rolling.append((i0, dnew))
            do_patches(i1)
    assert not pending
    rolling.clear()
    _trim_mt(nw)
    if sc.chroma_sigma_px >= 0.05:                          # 色度高斯 (分条 FFT; 结果写回原处)
        for k in (1, 2):
            def put(r0, r1, y, k=k):
                out[r0:r1, :, k] = y
            gauss_rows(lambda r0, r1, k=k: out[r0:r1, :, k], put, h, w, sc.chroma_sigma_px)
    halo = 1 if (sc.sharpen_kx or sc.sharpen_ky) else 0
    edges = {}                                              # 亮度锐化要的上下邻行 (之后这些行会被覆盖)
    if halo:
        for i0, i1 in strips:
            if i0 > 0:
                edges[i0 - 1] = out[i0 - 1, :, 0].copy()
            if i1 < h:
                edges[i1] = out[i1, :, 0].copy()
    Mi = np.linalg.inv(I._YCC).T

    def fin(st):
        i0, i1 = st
        ycc = out[i0:i1].copy()
        if halo:
            top = 1 if i0 > 0 else 0
            parts = ([edges[i0 - 1][None]] if top else []) + [ycc[..., 0]] + ([edges[i1][None]] if i1 < h else [])
            Ys = I._sharpen3(np.concatenate(parts), sc.sharpen_kx, sc.sharpen_ky, ccd)
            ycc[..., 0] = Ys[top:top + (i1 - i0)]
        d = ycc @ Mi
        y0 = (i0 // S) * S
        for x0, tm, vals in patches.get(y0, ()):
            sub = tm[i0 - y0:i1 - y0]
            if sub.any():
                nb = int(np.count_nonzero(tm[:i0 - y0]))
                d[:, x0:x0 + tm.shape[1]][sub] = vals[nb:nb + int(np.count_nonzero(sub))]
        d += enc(disp.rows(i0, i1))
        if G is None:
            np.clip(d, 0.0, 1.0, out=d)
        return dec_(d)

    for si, o in enumerate(_imap(fin, strips, nw)):
        i0, i1 = strips[si]
        out[i0:i1] = o
    return out
