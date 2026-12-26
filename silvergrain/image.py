"""给任意照片加银盐颗粒: apply_to_image。每一步都是有物理定义的步骤 (见 README "apply_to_image 的物理定义")。

  0. 读入: sRGB 编码的 8 / 16 位 JPEG / PNG / TIFF, 或线性浮点数组; 彩色或单色; 任意尺寸与长宽比。
  1. 几何: 画幅 (默认 35 mm) 长边对图像长边 → 每像素的胶片边长 px_um = 画幅长边 × 1000 / 图像长边像素数
     (output_px 给定时, 先在线性光里按面积平均缩到该长边, 即以输出像素为扫描孔径)。
  2. 曝光: 线性值当作景物反射率 (中灰 0.18), 经 RGB → 光谱上采样、设计光源、可选 Wratten 滤镜, 按胶片每层自己的光谱感光度
     积分 (spectra.layer_response; 黑白 = 全色一条), 中性灰 0.18 落在 H = 10/EI (ISO 测光约定: 18% 灰卡的曝光;
     净密度 0.1 处 H = 0.8/EI, 所以中灰在速度点之上 log10(12.5) = 1.10), 再乘 2^EV (曝光补偿)。
  3. 底片: 该片 (+ 显影液, 颗粒粗细 k) 的晶体模型给出平均密度 (闭式特性曲线) 与逐像素颗粒密度 (render)。
  T55b 起, 两种模式都经冲印店的实测影调 (lab="rpl_noritsu", labtone.py; data/lab_tone.json): 输出码值 = T(D − D_锚),
  T 由 RPL Noritsu 扫描与同一底片翻拍的配准实测 (黑白 T51b 14 帧, 彩色 T54 31 帧每通道)。lab=None 为 T55 的旧做法 (finish)。
  4a. mode="full" (整卷胶片): 光谱曝光 → 该片的特性曲线 + 颗粒 → 底片密度 D → (可选扫描光学) → 冲印店定光 + 影调 → 码值。
        定光 timing="auto" (默认): 冲印店在无颗粒密度上自动定光 (同 filmlab T47 的预扫), 整帧平均密度 → 码值 118;
        彩色片每通道各自定光 (= 冲印店的自动色彩平衡)。timing="fixed": 测光中灰的密度 → 码值 118 (曝光补偿可见)。
        反转片: 正片透射率 10^−(D − D_min) (没有冲印店影调)。
  4b. mode="grain" (只加颗粒, 默认): 输出仍是这张照片 (影调、颜色), 只加物理颗粒。T55d 起的定义 (grain_density="film"):
        · 底片: 与 full 模式同一张底片 —— 该片自己的光谱曝光 H (步骤 2: RGB → 光谱 → 该片光谱感光度, 可选 Wratten 滤镜,
          18% 灰 = 10/EI × 2^EV) → 该片的特性曲线 → 平均密度 D̄ 与逐像素颗粒密度 D_px, δ = D_px − D̄。
        · 颗粒强度 (T55j): 起伏 δ 属于底片; 印片的传递属于这一点在相纸上的位置, grain 模式里就是照片显示出来的影调:
          u_p = T⁻¹(照片码值) (彩色每通道, 黑白用 BT.709 亮度), 输出 T(u_p + δ), 相对亮度因子 f = lin(T(u_p + δ)) / lin(T(u_p))
          (二阶平均偏移按同一 u 的系综扣除, 只剩 −log⟨T⟩)。T55d 在该片自己印出的位置 u = D̄ − m 传递: 该片把一点印得比照片
          暗得多时 (Tri-X 上的深红、Portra 的 G/B 层在红花上), f 在 0 与数倍之间摆动, 乘到中间调的照片上就是胡椒点。
        · 输出 = 照片 × f: 黑白 = 中性因子 (T55c 的保色相方法: 三通道同一 f, 某通道会超过正像白时把色度向白收);
          彩色负片 = 每层自己的 f_c 乘到对应通道 (每层的曝光来自该层光谱感光度, 同一原理); 反转片 f = 10^−δ。
        · 与 full 模式一致: 该片印出的影调与照片相同时 (u_p = D̄ − m), f 与 full 模式这一点的相对起伏逐点相同 (测试
          test_grain_mode_equals_full_mode_fluctuation); 其他地方颗粒按照片的影调传递。
        · 照片的码值不再参与密度 (T55b/c 用照片亮度的码值经冲印店影调反推密度: grain_density="photo", 只为对照)。
          所以蓝色背景按全色片对蓝光的实际曝光决定颗粒, 加滤镜 (例如 Wratten 25) 会改变底片各处的密度与颗粒, 照片影调不变。
        照片按显示出来的样子处理: 线性值 > 1 (HDR 输入) 截到 1; 全黑的像素保持黑 (相对因子作用于 0)。
  5. 冲印店扫描 (scanner="auto" = 与 lab 同一家; None 关闭)。
     Noritsu HS-1800 (T55e, 线阵 CCD 采样链; scan_grid / _to_output_grid / _sharpen3):
       · 底片渲染在 CCD 的原生网格上 (原生间距 = 横跨片带的画面尺寸 / CCD 线数: 135 为 24 mm / 4492, 120 为 56 mm / 4824;
         像素孔径 = 原生像素, 扫描光学 σ = 0), 照片的曝光 H 先插值到原生网格;
       · 冲印店软件把原生扫描按这张照片的像素数缩小 (三角核按倍数拉宽 = 带抗混叠的双线性; 在密度域做), 照片更细时线性放大;
       · 输出像素上的可分离 3 抽头锐化 (输送方向 kx, CCD 方向 ky; 编码后的亮度上)。
       mode="grain" 时锐化作用于编码后的 (输出 − 照片) 差 (小信号线性化)。
     Frontier (T51): 光学高斯 σ (输出像素, 透射率上)、传感器孔径 (冲印店像素间距按画幅长边 / 36 换算, 比渲染像素大 1.2 倍
     以上时加方盒)、亮度 USM、色度降噪 (彩色)。
  6. 输出: 线性 sRGB (浮点) 与 sRGB 编码 8 / 16 位。不加输出端噪声, 不做调色。
"""
import time
from dataclasses import dataclass, field

import numpy as np

from . import database as db
from .emulsion import derive
from .films import film as _film
from .formats import format_long_mm
from .emulsion import silver_curve_table
from .render import render
from .spectra import layer_response

LN10 = np.log(10.0)
GREY = 0.18
_YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


# ---------------------------------------------------------------- 读写 --
def srgb_encode(lin):
    x = np.clip(np.asarray(lin, float), 0.0, None)
    if np.ndim(x) == 0:
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    lo = x <= 0.0031308
    out = np.power(x, 1 / 2.4)                   # 逐步原位计算 (同一公式; 24 MP 彩色的峰值内存)
    out *= 1.055
    out -= 0.055
    out[lo] = 12.92 * x[lo]
    return out


def srgb_decode(v):
    v = np.clip(np.asarray(v, float), 0.0, None)
    if np.ndim(v) == 0:
        return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))
    lo = v <= 0.04045
    out = v + 0.055
    out /= 1.055
    np.power(out, 2.4, out=out)
    out[lo] = v[lo] / 12.92
    return out


def _is_path(src):
    return isinstance(src, (str, bytes)) or hasattr(src, "__fspath__")


def _encode_signed(lin):
    """sRGB 编码的奇延拓 (扩展 sRGB: sign(x)·enc(|x|)); 0–1 内与 srgb_encode 相同。"""
    out = srgb_encode(np.abs(lin))
    return np.copysign(out, lin, out=out)


def _decode_signed(v):
    out = srgb_decode(np.abs(v))
    return np.copysign(out, v, out=out)


def load_image(src, encoding="auto", _own=False, _status=None):
    """路径 / photo.Photo / 数组 → (线性浮点 (h, w, 3) 或 (h, w), 说明)。
    文件 (T55l): photo.read_photo —— EXIF 方向转正, ICC / EXIF ColorSpace / nclx 的色彩空间换到工作空间 (线性 sRGB 原色,
    广色域的颜色不截断), 位深按数据类型, 透明度另存; HEIC (pillow-heif)、16 位 PNG (imagecodecs)、TIFF (tifffile)、RAW (rawpy)。
    sRGB (或没有配置) 的文件与 T55k 逐位相同。
    数组: 整数按 sRGB 编码解码 (uint8 → 255, uint16 → 65535; 其他整数类型按最大值猜 8 / 16 位); 浮点 encoding="auto" 时当作
    线性 (encoding="srgb" 则先解码)。
    _status (T55p, 内部): 给一个 dict 时, 调用者自己的 C 连续 float64 数组 / Photo 像素不复制 (返回的就是它, 只读),
    _status["own"] 记下返回的数组是否归本次调用所有 (可以原位改写)。"""
    from .photo import Photo, read_photo
    nocopy = _status is not None
    own = True
    if _is_path(src):
        src, _own = read_photo(src), True
    if isinstance(src, Photo):                                  # 调用者自己的 Photo: 复制 (之后的步骤会原位改写), 除非 transfer
        if src.linear is None:
            raise ValueError("这个 Photo 的像素已经交给过 apply_to_image (transfer=True)")
        if _own or src.transfer:
            lin = src.linear
        elif nocopy:                                            # T55p: 只读使用, 不复制
            lin, own = src.linear, False
        else:
            lin = src.linear.copy()
        meta = src.meta()
        if src.transfer:
            src.linear = None
    else:
        meta = {}
        arr = np.asarray(src)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        if arr.dtype.kind in "ui":
            if arr.dtype == np.uint8 or arr.dtype == np.uint16:       # T55l: 按数据类型 (暗的 16 位图不再被当成 8 位)
                mx = 255.0 if arr.dtype == np.uint8 else 65535.0
            else:
                mx = 65535.0 if arr.dtype.itemsize >= 2 and arr.max() > 255 else 255.0
            meta.update(bits=16 if mx > 255 else 8, encoding="srgb")
            lin = srgb_decode(arr.astype(np.float64) / mx)
        else:
            if encoding == "srgb":
                lin = srgb_decode(arr.astype(np.float64)); meta["encoding"] = "srgb"
            else:
                if nocopy and arr.dtype == np.float64 and arr.flags.c_contiguous:   # T55p: 与 astype 的副本逐位相同, 只读使用
                    lin, own = arr, False
                else:
                    lin = arr.astype(np.float64)
                meta["encoding"] = "linear"
    if lin.ndim == 3 and _allclose_rows(lin[..., 0], lin[..., 1]) and _allclose_rows(lin[..., 1], lin[..., 2]):
        meta["mono_content"] = True
    meta["mono"] = lin.ndim == 2
    if _status is not None:
        _status["own"] = own
    return lin, meta


def _allclose_rows(a, b, rows=256):
    """np.allclose(a, b), 按行条 (逐元素判断, 结果相同; T55p: 不建整幅的临时数组)。"""
    return all(np.allclose(a[r0:r0 + rows], b[r0:r0 + rows]) for r0 in range(0, a.shape[0], rows))


def save_image(path, lin, bits=8, photo=None, mode="grain", params=None):
    """线性 → 文件。photo = None (默认): sRGB 编码, 8 位 JPEG / PNG (Pillow, 与 T55k 相同), 16 位 PNG / TIFF。
    photo (T55l, photo.Photo): 按输入的色彩空间 / ICC / EXIF / 透明度写回 (photo.write_photo; grain 模式写回输入的空间,
    full 模式写 sRGB)。params: 记录到 ImageDescription 的参数。"""
    if photo is None and params is None and bits == 8:
        from PIL import Image
        from .photo import _quantize
        a = _quantize(lin, None, "grain", 8)[0]                 # = round(srgb_encode(clip(lin, 0, 1)) · 255), 按行条
        kw = dict(quality=95) if str(path).lower().endswith((".jpg", ".jpeg")) else {}
        Image.fromarray(a).save(path, **kw)
        return
    from .photo import write_photo
    write_photo(path, lin, photo, bits, mode, params)


def resize_long(lin, long_px):
    """线性光里按面积平均 (方盒) 缩放到长边 long_px (输出像素 = 扫描孔径)。"""
    from PIL import Image
    h, w = lin.shape[:2]
    k = long_px / max(h, w)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    def one(c):
        return np.asarray(Image.fromarray(np.asarray(c, np.float32), "F").resize(size, Image.BOX), np.float64)
    return one(lin) if lin.ndim == 2 else np.stack([one(lin[..., c]) for c in range(lin.shape[2])], -1)


def phone_size(enc_or_lin, long_px=1200, encoded=True):
    """手机尺寸预览 (T52 的约定): 编码后的整张用 Lanczos 缩到长边 1200。"""
    from PIL import Image
    v = enc_or_lin if encoded else srgb_encode(enc_or_lin)
    h, w = v.shape[:2]
    k = long_px / max(h, w)
    size = (round(w * k), round(h * k))
    def one(c):
        return np.asarray(Image.fromarray(np.asarray(c, np.float32), "F").resize(size, Image.LANCZOS), np.float64)
    return one(v) if v.ndim == 2 else np.stack([one(v[..., c]) for c in range(v.shape[2])], -1)


# --------------------------------------------------------- 曲线的斜率 --
def _curve_tables(em):
    """每层 (log10 H 表, 平均密度表, 斜率表, 速度点斜率)。"""
    out = []
    if em.path == "silver":
        lh, Dt = silver_curve_table(em.spec)
        layers = [(lh, Dt)]
    else:
        Hx = em.exposure_axis()
        D = em.curve.density_curves
        layers = [(np.log10(Hx[:, c]), D[:, c]) for c in range(3)]
    for lh, Dt in layers:
        g = np.gradient(Dt, lh)
        rev = Dt[0] > Dt[-1]
        net = (Dt.max() - Dt) if rev else (Dt - Dt.min())
        mono = np.maximum.accumulate(net[::-1])[::-1] if rev else np.maximum.accumulate(net)
        o = np.argsort(mono, kind="stable")
        lh_s = float(np.interp(0.1, mono[o], lh[o]))
        out.append((lh, Dt, g, float(np.interp(lh_s, lh, g))))
    return out


def _slope_at(tab, logH):
    lh, Dt, g, gs = tab
    gl = np.interp(logH, lh, g)
    return np.sign(gs) * np.maximum(np.abs(gl), abs(gs)), gl


def _avg_gradient(tab, logH_grey, stops=2.0):
    lh, Dt, _, _ = tab
    d = stops * np.log10(2.0)
    return float((np.interp(logH_grey + d, lh, Dt) - np.interp(logH_grey - d, lh, Dt)) / (2 * d))


EXP_BIAS_BIN = 0.05            # 系综按 log10 H 分档的宽度
EXP_BIAS_MIN = 256             # 每档至少的像素数 (不足时与相邻档合并)


def _exp_bias(x, logH):
    """x = δ/γ (输出的 log10 起伏) 在同一曝光下的系综: b(H) = log10 E[10^x | H] − E[x | H] (指数映射的 Jensen 项, ≥ 0)。
    v' = v·10^(x − b) 的期望 = v·10^E[x|H]: 只剩物理的 −log⟨T⟩ (E[x] = E[δ]/γ > 0), 与一阶线性传递的平均相同, 但恒为正。
    按 log10 H 分档 (0.05) 在整幅图上取同一曝光的全部像素 (不是空间邻域: 没有边缘光晕); 像素少的档与相邻档合并。"""
    k = np.floor(logH / EXP_BIAS_BIN).astype(np.int64)
    k0 = int(k.min())
    idx = (k - k0).ravel()
    n = int(idx.max()) + 1
    N = np.bincount(idx, minlength=n).astype(float)
    S0 = np.bincount(idx, weights=x.ravel(), minlength=n)
    m = float(np.max(x)) if x.size else 0.0
    S1 = np.bincount(idx, weights=np.exp(np.log(10.0) * (x.ravel() - m)), minlength=n)
    grp = np.zeros(n, np.int64)                           # 相邻的非空档依次合并成组, 每组 ≥ EXP_BIAS_MIN 像素
    g, acc = 0, 0.0
    nz = np.nonzero(N)[0]
    for j in nz:
        grp[j] = g
        acc += N[j]
        if acc >= EXP_BIAS_MIN:
            g, acc = g + 1, 0.0
    if acc > 0 and g > 0:                                 # 末尾不足的一组并入前一组
        grp[nz[grp[nz] == g]] = g - 1
    ng = int(grp[nz].max()) + 1 if len(nz) else 1
    GN = np.bincount(grp[nz], weights=N[nz], minlength=ng)
    G0 = np.bincount(grp[nz], weights=S0[nz], minlength=ng)
    G1 = np.bincount(grp[nz], weights=S1[nz], minlength=ng)
    bg = (np.log(G1 / np.maximum(GN, 1)) / np.log(10.0) + m) - G0 / np.maximum(GN, 1)
    b = np.zeros(n)
    b[nz] = bg[grp[nz]]
    return b[idx].reshape(x.shape)


# ---------------------------------------------------------- 冲印店扫描 --
@dataclass(frozen=True)
class Scanner:
    name: str
    pitch_um: float
    optics_px: float
    usm_sigma_px: float
    usm_amount: float
    usm_threshold: float
    chroma_sigma_px: float
    chroma_threshold: float
    source: str = ""
    optics_px_t51: float | None = None      # T51 原拟合值 (细像素连续高斯 + 方盒的口径), 只作记录
    # T55e: 线阵 CCD 扫描仪的采样链 (native 不为 None 时启用, 见 scan_grid / _to_output_grid / _sharpen3):
    native: dict | None = None              # 每种片幅 (135 / 120) 横跨片带方向的画面尺寸 (mm) 与该方向的 CCD 采样线数
    resample: str | None = None             # 原生采样 → 输出尺寸: "triangle" (按缩小倍数拉宽的三角核 = 带抗混叠的双线性)
    sharpen_kx: float = 0.0                 # 输出像素上的可分离 3 抽头锐化 [−k, 1 + 2k, −k]: x = 片带输送方向
    sharpen_ky: float = 0.0                 #                                                 y = CCD 线阵方向
    optics_um: float = 0.0                  # 扫描光学的高斯 σ (µm, 胶片面; T55e 拟合为 0)
    t51: dict | None = None                 # 被取代的 T51 / T55c 参数 (只作记录)
    chroma_source: str = ""                 # T55i: 色度平滑 (chroma_sigma_px) 的来源与拟合记录


def get_scanner(key):
    if key is None or isinstance(key, Scanner):
        return key
    return Scanner(**db.scanners()["labs"][key])


GAUGE_120 = ("645", "6x6", "6x7", "6x9", "4x5")


def film_gauge(fmt):
    """画幅 → 片带: "120" (中画幅; 4x5 页片按 120 的扫描光学近似) / "135" (35 mm 片带上的画幅, 以及 110 / 126 / APS 的近似)。"""
    if isinstance(fmt, str):
        return "120" if fmt in GAUGE_120 else "135"
    return "120" if float(fmt) > 45.0 else "135"


SCAN_S_MAX = 4.0                # 原生网格最多比输出细 4 倍 (更粗的输出: 三角核宽 ≥ 8 个原生像素, 原生方盒的细节已被平均掉,
                                #   改在 输出间距 / 4 上渲染)
SCAN_MAX_PIXELS = 26e6          # 原生网格最多 2600 万像素 (内存: 24 MP 彩色 grain 模式在 9 GB 内); 超过时渲染间距略大于 CCD 间距


def scan_grid(shape, px_um, fmt, sc, gauge=None):
    """线阵 CCD 扫描仪 (sc.native) 的原生采样网格: 原生间距 = 横跨片带方向的画面尺寸 / CCD 线数 (HS-1800: 135 为 24 mm / 4492,
    120 为 56 mm / 4824; 两个方向同一间距)。冲印店输出 = 按这张照片的像素数订的扫描 (输出间距 = 渲染像素 px_um),
    缩小倍数 s = px_um / 原生间距 (s < 1: 照片比扫描仪能分辨的更细, 原生扫描再放大)。渲染在原生网格上 (像素孔径 = 原生像素)。
    s > SCAN_S_MAX 或像素过多时在 px_um / s_max 上渲染 (见 SCAN_S_MAX)。
    返回 dict(shape_native, px_native, s, native_pitch_um, ccd_axis, gauge) 或 None (该扫描仪没有原生采样模型)。
    ccd_axis: 图像里 CCD 线阵的方向 (0 = 竖直, 1 = 水平) —— 物理长度最接近横跨片带尺寸的那一边。"""
    if sc is None or not sc.native:
        return None
    gauge = gauge or film_gauge(fmt)
    g = sc.native[gauge]
    p_n = float(g["across_mm"]) * 1000.0 / float(g["lines"])
    h, w = shape[:2]
    s = min(px_um / p_n, SCAN_S_MAX, np.sqrt(SCAN_MAX_PIXELS / (h * w)))
    s = max(s, min(px_um / p_n, 1.0))
    if abs(s - 1.0) < 0.02:
        nh, nw, p = h, w, px_um
    else:
        nh, nw = max(int(round(h * s)), 2), max(int(round(w * s)), 2)
        p = px_um * h / nh
    ccd = 0 if abs(h * px_um / 1000.0 - g["across_mm"]) <= abs(w * px_um / 1000.0 - g["across_mm"]) else 1
    return dict(shape_native=(nh, nw), px_native=p, s=float(px_um / p), native_pitch_um=p_n, ccd_axis=ccd, gauge=gauge)


def _resample_matrix(n_in, n_out):
    """一维重采样矩阵 (n_out × n_in, 稀疏): 输出像素 j 的中心在输入坐标 (j + 0.5)·s − 0.5, s = n_in / n_out。
    缩小 (s > 1): 三角核按 s 拉宽 (半宽 s 个输入像素, = 带抗混叠的双线性, PIL 的 BILINEAR); 放大: 普通线性插值。
    边界按最近像素延拓。"""
    from scipy import sparse
    s = n_in / n_out
    w = max(s, 1.0)
    xc = (np.arange(n_out) + 0.5) * s - 0.5
    k = int(np.ceil(w)) + 1
    i0 = np.floor(xc - w).astype(np.int64) + 1
    idx = i0[:, None] + np.arange(2 * k + 1)[None, :]
    wt = np.clip(1.0 - np.abs(xc[:, None] - idx) / w, 0.0, None)
    idx = np.clip(idx, 0, n_in - 1)
    wt = wt / wt.sum(1, keepdims=True)
    rows = np.repeat(np.arange(n_out), idx.shape[1])
    return sparse.csr_matrix((wt.ravel(), (rows, idx.ravel())), shape=(n_out, n_in))


def resample2(a, shape_out):
    """(h, w[, c]) → shape_out 的可分离三角核重采样 (_resample_matrix)。"""
    h, w = a.shape[:2]
    H, W = shape_out
    if (h, w) == (H, W):
        return a
    Ay, Ax = _resample_matrix(h, H), _resample_matrix(w, W)
    flat = a.reshape(h, w, -1)
    out = np.empty((H, W, flat.shape[2]))
    for c in range(flat.shape[2]):
        out[..., c] = (Ax @ (Ay @ flat[..., c]).T).T
    return out.reshape((H, W) + a.shape[2:])


def _to_output_grid(rr, shape_native, shape_out, layers, exposure=True):
    """原生网格上的底片 (RenderResult) → 输出网格: 冲印店软件在处理后的 (对数 / 码值) 图像上缩放, 这里在密度域做
    (冲印店影调在小信号上对密度近乎线性; 与 T55e 的拟合同一口径)。平均密度、曝光 (取对数) 同样重采样。"""
    from .render import RenderResult
    shp = tuple(shape_native) + (layers,)
    D = resample2(np.asarray(rr.density, float).reshape(shp), shape_out)
    rr.density = None                                    # 原生数组用完即放 (24 MP 彩色的峰值内存)
    Dm = resample2(np.asarray(rr.mean, float).reshape(shp), shape_out)
    rr.mean = None
    sq = (lambda a: a[..., 0]) if layers == 1 else (lambda a: a)
    if not exposure:                                     # T55k: 冲印店影调的两种模式都不用曝光, 不重采样 (省一份原生数组)
        rr.exposure = None
        return RenderResult(sq(D), sq(Dm), None, rr.px_um, rr.method, rr.base_density)
    lH = np.log(np.clip(np.asarray(rr.exposure, float).reshape(shp), 1e-30, None))
    rr.exposure = None
    lH = resample2(lH, shape_out)
    return RenderResult(sq(D), sq(Dm), sq(np.exp(lH, out=lH)), rr.px_um, rr.method, rr.base_density)


GAUSS_IMPL = "continuous"      # "discrete" = scipy gaussian_filter (filmlab 引擎的做法; 只为对照, 见 validation.realscan)


def _gauss(a, s):
    """连续高斯点扩散 (σ = s 像素) 在像素网格上的作用: 频域乘 MTF exp(−2π² s² f²) (反射延拓 + FFT)。
    T51 的器件参数 (光学 σ_o、USM 半径) 是按连续传递函数 U(f) 定的; σ < 1 像素时离散采样的高斯核
    (scipy gaussian_filter) 几乎是恒等 (σ 0.35 像素时邻点权重 0.017), 与测得的传递不符, 所以这里在频域做。"""
    if s < 0.05:
        return a
    if GAUSS_IMPL == "discrete":
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(a, s, mode="reflect")
    from scipy import fft
    pad = int(np.ceil(4 * s)) + 2
    b = np.pad(a, pad, mode="reflect")
    fy = fft.fftfreq(b.shape[0])[:, None]; fx = fft.rfftfreq(b.shape[1])[None, :]
    G = np.exp(-2.0 * np.pi ** 2 * s * s * (fy * fy + fx * fx))
    out = fft.irfft2(fft.rfft2(b, workers=-1) * G, s=b.shape, workers=-1)
    return out[pad:pad + a.shape[0], pad:pad + a.shape[1]]


def _sharpen3(Y, kx, ky, ccd_axis=0):
    """可分离 3 抽头锐化 (输出像素): 输送方向 [−kx, 1 + 2kx, −kx], CCD 线阵方向 [−ky, 1 + 2ky, −ky] (直流增益 1)。
    ccd_axis: 图像里 CCD 线阵的方向 (0 = 竖直)。"""
    ka = {ccd_axis: ky, 1 - ccd_axis: kx}
    for ax in (0, 1):
        k = ka[ax]
        if k == 0:
            continue
        P = np.pad(Y, [(1, 1) if a == ax else (0, 0) for a in range(Y.ndim)], mode="edge")
        lo = P[:-2] if ax == 0 else P[:, :-2]
        hi = P[2:] if ax == 0 else P[:, 2:]
        Y = (1 + 2 * k) * Y - k * (lo + hi)
    return Y


def _usm(Y, sc, ccd_axis=0):
    if sc.sharpen_kx or sc.sharpen_ky:
        Y = _sharpen3(Y, sc.sharpen_kx, sc.sharpen_ky, ccd_axis)
    if sc.usm_amount <= 0 or sc.usm_sigma_px < 0.05:
        return Y
    d = Y - _gauss(Y, sc.usm_sigma_px)
    if sc.usm_threshold > 0:
        t = sc.usm_threshold / 255.0
        d = d * (1.0 - np.exp(-(d / t) ** 2))
    return Y + sc.usm_amount * d


def _box(a, k):
    from scipy.ndimage import uniform_filter
    return uniform_filter(a, k, mode="reflect") if k > 1.2 else a


def _software_consume(box, sc, mono, ccd_axis=0):
    """T55k: 同 _software, 但输入放在列表里交出 (调用者不再持有), 用完即放。"""
    enc = box.pop()
    return _software(enc, sc, mono, ccd_axis)


def _software(enc, sc, mono, ccd_axis=0):
    """冲印店软件 (编码后的输出上; BT.601 亮度 / 色度): 亮度锐化 (USM 或 T55e 的可分离 3 抽头), 色度降噪 (彩色)。"""
    if mono or enc.ndim == 2:
        Y = enc if enc.ndim == 2 else enc.mean(-1)
        Y = _usm(Y, sc, ccd_axis)
        return Y if enc.ndim == 2 else np.repeat(Y[..., None], 3, -1)
    ycc = enc @ _YCC.T
    del enc                                                   # T55k: 调用者传入的临时数组在这里即可释放
    ycc[..., 0] = _usm(ycc[..., 0], sc, ccd_axis)
    if sc.chroma_sigma_px >= 0.05:
        for k in (1, 2):
            low = _gauss(ycc[..., k], sc.chroma_sigma_px)
            if sc.chroma_threshold > 0:
                d = ycc[..., k] - low
                ycc[..., k] = low + d * (1.0 - np.exp(-(d / (sc.chroma_threshold / 255.0)) ** 2))
            else:
                ycc[..., k] = low
    return ycc @ np.linalg.inv(_YCC).T


# ----------------------------------------------------------------- 主函数 --
@dataclass
class GrainImage:
    linear: np.ndarray          # 线性 sRGB 输出 (h, w, 3) 或 (h, w)
    info: dict = field(default_factory=dict)
    render: object = None       # render.RenderResult (底片面)
    source: object = None       # T55l: 输入文件的 photo.Photo (不含像素): 色彩空间、ICC、EXIF、透明度; 数组输入为 None
    params: dict = None         # T55l: apply_to_image 的参数 (写进输出文件的说明)

    @property
    def encoded(self):
        """sRGB 编码 (0–1)。广色域输入的 sRGB 之外的颜色在这里被截断; 文件请用 save (写回输入的色彩空间)。"""
        return srgb_encode(np.clip(self.linear, 0, 1))

    def save(self, path, bits=8):
        """写文件。数组输入: sRGB (同 T55k)。文件输入 (T55l): grain 模式写回输入的色彩空间并嵌入它的 ICC, full 模式写 sRGB;
        EXIF 保留 (方向置 1), 透明度在 PNG / TIFF / WebP 里保留, ImageDescription 记录参数。"""
        if self.source is None:
            save_image(path, self.linear, bits)
        else:
            save_image(path, self.linear, bits, photo=self.source, mode=self.info.get("mode", "grain"), params=self.params)


@dataclass
class Exposure:
    """apply_to_image 的前半: 照片 → 胶片上的曝光。"""
    rgb: np.ndarray             # 线性照片 (h, w, 3)
    H: np.ndarray               # 每像素曝光 (lux·s): 黑白 (h, w), 彩色 (h, w, 3)
    px_um: float
    emulsion: object
    format: object
    mono_input: bool
    info: dict
    source: object = None       # T55l: 输入文件的 photo.Photo (不含像素)
    gamut: np.ndarray = None    # T55l: 工作空间 → 照片自己色彩空间的线性矩阵 (广色域输入; None = sRGB, 原路径)
    resp: object = None         # T55p: 线性 RGB → 每层相对曝光 (spectra.layer_response)
    scale: float = None         # T55p: 相对曝光 → H (lux·s) 的倍数
    own: bool = True            # T55p: rgb 归本次调用所有 (False: 调用者的数组, 只读)


def expose(image, film="kodak_trix_400", developer=None, grain_scale=1.0, format="35mm", output_px=None, exposure_ev=0.0,
           metering="fixed", filter=None, filter_compensate=True, encoding="auto", _lazy=False):
    """步骤 0–2: 读入、几何、曝光 (见模块说明)。
    _lazy (T55p, 内部): 不复制调用者的数组; metering="fixed" 时不算整幅曝光 (ex.H = None, 由分条管线按行条计算)。"""
    from .photo import Photo, read_photo
    photo = read_photo(image) if _is_path(image) else image if isinstance(image, Photo) else None
    st = {} if _lazy else None
    lin, meta = load_image(photo if photo is not None else image, encoding, _own=_is_path(image), _status=st)
    own = True if st is None else st["own"]
    source = photo.without_pixels() if photo is not None else None
    del photo
    if output_px is not None and output_px != max(lin.shape[:2]):
        lin, own = resize_long(lin, int(output_px)), True
    mono_in = lin.ndim == 2
    rgb = np.repeat(lin[..., None], 3, -1) if mono_in else lin
    own = own or mono_in
    del lin
    h, w = rgb.shape[:2]
    px_um = format_long_mm(format) * 1000.0 / max(h, w)
    f = _film(film)
    em = derive(f, developer, grain_scale)
    resp, rinfo = layer_response(f, filter, filter_compensate)
    E = None
    if not (_lazy and metering == "fixed"):
        E = _relative_exposure(rgb, resp)
    if metering == "average":
        key = float(np.exp(np.mean(np.log(np.clip(E.mean(-1), 1e-4, None)))))
    elif metering == "fixed":
        key = GREY
    else:
        raise ValueError("metering: 'fixed' / 'average'")
    H_grey = 10.0 / f.ei                                  # 18% 灰的曝光 (lux·s)
    scale = H_grey / key * 2.0 ** float(exposure_ev)
    H = None
    if E is not None:
        if f.is_bw:
            H = E[..., 0] * scale
        else:                                             # T55k: 原位 (同一逐元素乘法)
            H = E; H *= scale
        del E
    # T55m: 照片的中灰 (线性 0.18 = 码值 118) 在该片上的曝光 (每层; 含滤镜、测光与曝光补偿): grain 模式里该片的印片位置以它为锚
    H_photo_grey = (resp(np.full((1, 1, 3), GREY))[0, 0] * scale).tolist()
    info = dict(film=f.key, film_name=f.name, developer=em.developer.key, grain_scale=em.grain_scale, format=format,
                px_um=px_um, shape=(h, w), exposure_ev=exposure_ev, metering=metering, metering_key=key, H_grey_lux_s=H_grey,
                filter=rinfo, emulsion=em.describe(), mono_input=mono_in, input=meta, H_photo_grey=H_photo_grey)
    gamut = source.output_matrix("grain") if (source is not None and source.wide and not mono_in) else None
    return Exposure(rgb, H, px_um, em, format, mono_in, info, source, gamut, resp, scale, own)


def _relative_exposure(rgb, resp):
    """(h, w, k) 相对曝光 (中灰 0.18); T55k: 按行条计算 (逐像素, 结果相同)。"""
    E = None
    h = rgb.shape[0]
    for r0 in range(0, h, EXPOSE_ROWS):
        e = resp(rgb[r0:r0 + EXPOSE_ROWS])
        if E is None:
            E = np.empty((h,) + rgb.shape[1:2] + e.shape[2:])
        E[r0:r0 + EXPOSE_ROWS] = e
        del e
    return E


def _full_exposure(ex):
    """T55p: 惰性的 Exposure (expose(_lazy=True)) 补算整幅曝光 H (= expose 的同一运算)。"""
    E = _relative_exposure(ex.rgb, ex.resp)
    if ex.emulsion.film.is_bw:
        H = E[..., 0] * ex.scale
    else:
        H = E; H *= ex.scale
    return H


def finish(ex, rr, mode="grain", scanner_key=None):
    """步骤 4–5: 底片 (render 的结果) → 输出 (mode "grain" / "full"; 可选冲印店扫描)。返回 (线性输出, 信息)。"""
    em, rgb = ex.emulsion, ex.rgb
    f = em.film
    h, w = rgb.shape[:2]
    tabs = _curve_tables(em)
    sc = get_scanner(scanner_key)
    grid = ex.info.get("scan_grid")
    ccd = grid["ccd_axis"] if grid else 0
    lab_px = None if (sc is None or grid or sc.native) else sc.pitch_um * format_long_mm(ex.format) / 36.0 / ex.px_um   # 冲印店像素间距 / 渲染像素
    layers = 1 if f.is_bw else 3
    D = rr.density.reshape(h, w, layers)
    Dm = rr.mean.reshape(h, w, layers)
    logH = np.log10(np.clip(rr.exposure.reshape(h, w, layers), 1e-30, None))
    lgrey = np.log10(ex.info["H_grey_lux_s"])
    info = dict(mode=mode, method=rr.method, scanner=None if sc is None else sc.name, lab_px=lab_px)
    if mode == "full":
        out = np.empty((h, w, layers))
        info["scan"] = []
        for c in range(layers):
            Dc = D[..., c]
            if lab_px is not None:                              # 扫描光学 (透射率上) + 孔径 (T51 的口径)
                T = _box(_gauss(10.0 ** -Dc, sc.optics_px), lab_px)
                Dc = -np.log10(np.clip(T, 1e-12, None))
            tab = tabs[c]
            if em.path == "dye" and em.curve.design == "reversal":
                dmin = float(tab[1].min())
                out[..., c] = 10.0 ** -(Dc - dmin)
                info["scan"].append(dict(kind="reversal_transmittance", D_min=dmin))
            else:
                Dg = float(np.interp(lgrey, tab[0], tab[1]))
                gbar = _avg_gradient(tab, lgrey)
                out[..., c] = GREY * 10.0 ** ((Dc - Dg) / gbar)
                info["scan"].append(dict(kind="negative_inversion", D_grey=Dg, gamma_bar=gbar))
        res = np.repeat(out, 3, -1) if layers == 1 else out
        if sc is not None:
            res = srgb_decode(_software(srgb_encode(res), sc, mono=f.is_bw, ccd_axis=ccd))
        if ex.mono_input and layers == 1:
            res = res[..., 0]
    elif mode == "grain":
        lg10 = np.empty((h, w, layers))                    # 输出的 log10 相对起伏 δ/γ_eff
        info["slopes"] = []
        for c in range(layers):
            g_eff, _ = _slope_at(tabs[c], logH[..., c])
            lg10[..., c] = (D[..., c] - Dm[..., c]) / g_eff
            info["slopes"].append(dict(gamma_speed_point=tabs[c][3], gamma_grey=float(np.interp(lgrey, tabs[c][0], tabs[c][2]))))
        if lab_px is not None:
            for c in range(layers):
                lg10[..., c] = _box(_gauss(lg10[..., c], sc.optics_px), lab_px)
        for c in range(layers):                            # 指数映射的二阶偏移按同一曝光的系综扣除 (见模块说明)
            lg10[..., c] -= _exp_bias(lg10[..., c], logH[..., c])
        fac = 10.0 ** lg10
        del lg10
        info["mean_rel_shift"] = [float(np.mean(fac[..., c]) - 1.0) for c in range(layers)]
        o = rgb * fac                                      # 黑白: 三通道同一相对起伏 (亮度); 彩色: 每层进对应通道
        del fac
        if sc is not None:
            ev = srgb_encode(rgb)
            o = srgb_decode(ev + _software(srgb_encode(o) - ev, sc, mono=f.is_bw, ccd_axis=ccd))
        res = o[..., 0] if (ex.mono_input and layers == 1) else o
    else:
        raise ValueError("mode: 'grain' / 'full'")
    return res, info


LAB_SCANNER = {"rpl_noritsu": "noritsu_rpl", "rpl_noritsu_t55b": "noritsu_rpl"}   # 冲印店影调 → 同一家冲印店的空间传递 (scanners.json)
LUMA_709 = np.array([0.2126, 0.7152, 0.0722])          # 线性 sRGB 的亮度 (黑白颗粒的密度由它定)
LUMA_601 = np.array([0.299, 0.587, 0.114])           # T55j: 彩色自动定光的曝光加权 (冲印店按亮度定曝光)
MEAN_FIX_BIN = 0.02            # 平均修正按 u (底片密度, 相对锚点) 分档的宽度
EPS = 1e-6


def lab_grain_exposure(ex, lab="rpl_noritsu"):
    """grain 模式 (T55b): 照片码值 → 冲印店影调的反函数 → 底片密度 D → 该片特性曲线的反函数 → 曝光 H。
    黑白: 照片的线性亮度 Y (BT.709) 的码值走黑白影调; 彩色负片: 每通道码值走该通道的影调; 反转片: 正片透射率 v = 10^−(D − D_min)。
    锚点: 照片码值 118 (sRGB 中灰) ↔ 该片在测光中灰 (H = 10/EI × 2^EV) 的平均密度。返回 (H, 辅助量 dict)。"""
    from .labtone import tone
    from .render import exposure_from_density
    em, rgb = ex.emulsion, ex.rgb
    f = em.film
    H_ref = ex.info["H_grey_lux_s"] * 2.0 ** float(ex.info["exposure_ev"])
    if f.is_bw:
        (T,) = tone(lab, "bw")
        Y = rgb @ LUMA_709
        code = 255.0 * srgb_encode(np.clip(Y, 0.0, 1.0))
        u = T.u_of(code)
        D_ref = float(em.mean_density(H_ref))
        H = exposure_from_density(em, D_ref + u)
        return H, dict(kind="bw", tones=(T,), u=u[..., None], base=np.clip(Y, 0, 1)[..., None], D_ref=[D_ref], Y=np.clip(Y, 0, 1))
    if em.curve.design == "reversal":
        Dmin = em.curve.density_curves.min(0)
        D = Dmin[None, None, :] - np.log10(np.clip(rgb, 1e-4, 1.0))
        return exposure_from_density(em, D), dict(kind="reversal", tones=None, D_min=Dmin.tolist())
    T3 = tone(lab, "colour")
    code = 255.0 * srgb_encode(np.clip(rgb, 0.0, 1.0))
    u = np.stack([T3[c].u_of(code[..., c]) for c in range(3)], -1)
    D_ref = em.mean_density(np.full(3, H_ref))
    H = exposure_from_density(em, D_ref[None, None, :] + u)
    return H, dict(kind="colour", tones=T3, u=u, base=np.clip(rgb, 0, 1), D_ref=np.asarray(D_ref).tolist())


def film_grain_exposure(ex, lab="rpl_noritsu"):
    """T55j 的备选 (grain_density="lab_negative", 只为对照; 默认 "film" 用该片自己的光谱曝光):
    grain 模式的底片 = "这家冲印店印成这张照片的那张底片, 带上该片自己的颜色响应"。
    每点的平均密度 D_eff = D_照片 + (D_该片 − D_中性):
      · D_照片 = 照片码值经冲印店影调反推的密度 (锚点: 码值 118 ↔ 该片测光中灰的密度; 同 lab_grain_exposure);
      · D_该片 = 该片自己的光谱曝光 (RGB → 光谱 → 该片光谱感光度, 可选 Wratten) 的密度;
      · D_中性 = 同一亮度 (黑白: BT.709 Y; 彩色: 该通道值) 的中性灰在该片上的密度。
    中性像素 D_eff = D_照片 (印出来就是照片的影调); 有颜色的像素按该片对颜色的实际感光偏离 (例: 红滤镜下蓝天变薄)。
    返回曝光 H (反求该片特性曲线) 与 D_eff。反转片不经冲印店影调, 用该片自己的曝光。"""
    from .render import exposure_from_density
    em = ex.emulsion
    if em.path == "dye" and em.curve.design == "reversal":
        return ex.H, None
    Hp, aux = lab_grain_exposure(ex, lab)
    H_ref = ex.info["H_grey_lux_s"] * 2.0 ** float(ex.info["exposure_ev"])
    rgb = np.clip(ex.rgb, 0.0, 1.0)
    Dp = em.mean_density(Hp)
    Df = em.mean_density(ex.H)
    if em.film.is_bw:
        Dn = em.mean_density(H_ref * np.maximum(rgb @ LUMA_709, 1e-6) / GREY)
    else:
        Dn = em.mean_density(H_ref * np.maximum(rgb, 1e-6) / GREY)
    De = Dp + (Df - Dn)
    return exposure_from_density(em, De), De


class _LazyU:
    """T55k: 彩色 grain 模式每通道的照片影调位置 u_p, 按通道现算 (aux["u"][..., c] 的同一结果)。"""
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, key):
        return self.fn(key[-1])


def _mean_fix(y1, b, delta, g):
    """二阶 (影调曲率 / 指数映射) 的平均偏移按同一底片密度的系综扣除: 在 b (u, 或反转片的密度) 的每档 (0.02) 内,
    期望 E[y1 | b] 改成 g(b + E[δ | b]) —— 只剩物理的 −log⟨T⟩ (E[δ] > 0) 经影调的传递。与 _exp_bias 同一分档合并规则。"""
    k = np.floor(b / MEAN_FIX_BIN).astype(np.int64)
    idx = (k - k.min()).ravel()
    del k
    if idx.max() < 2 ** 31:                                   # T55k: 档号用 int32 (同一数值, 省内存)
        idx = idx.astype(np.int32)
    n = int(idx.max()) + 1
    N = np.bincount(idx, minlength=n).astype(float)
    grp = np.zeros(n, np.int64); gi, acc = 0, 0.0
    nz = np.nonzero(N)[0]
    for j in nz:
        grp[j] = gi; acc += N[j]
        if acc >= EXP_BIAS_MIN:
            gi, acc = gi + 1, 0.0
    if acc > 0 and gi > 0:
        grp[nz[grp[nz] == gi]] = gi - 1
    gidx = grp.astype(idx.dtype)[idx]
    del idx
    ng = int(gidx.max()) + 1
    GN = np.bincount(gidx, minlength=ng).astype(float)
    Ed = np.bincount(gidx, weights=delta.ravel(), minlength=ng) / GN
    t = g(b.ravel() + Ed[gidx])
    r = np.where(t > EPS, y1.ravel() / np.maximum(t, EPS), 1.0)
    R = np.bincount(gidx, weights=r, minlength=ng) / GN
    return y1 / np.where(R > 0, R, 1.0)[gidx].reshape(y1.shape)


# T55m: 被截断的照片通道。码值 ≥ 255 − tol (8 位 255、16 位 65535、截到显示范围后 ≥ 1 的线性值) 或 ≤ tol 时, 照片只说明
# "至少这么亮" / "至多这么暗"。与显示影调一致的印片位置不是一个点, 而是半直线 u ≥ T⁻¹(255) (或 u ≤ T⁻¹(0))。
CLIP_CODE_TOL = 1e-6
_V_HI = float(srgb_decode((255.0 - CLIP_CODE_TOL) / 255.0))
_V_LO = float(srgb_decode(CLIP_CODE_TOL / 255.0))


def _clip_sites(hi, lo, Dm_c, m_c):
    """T55m: 被截断的像素 (行, 列) 与该片自己的印片位置 u_film = D̄ − m (只存这些像素; 稀疏)。"""
    out = {}
    for side, mask in (("hi", hi), ("lo", lo)):
        r, cc = np.nonzero(mask)
        out[side] = (r, cc, Dm_c[r, cc] - m_c)
    return out


CLIP_ANCHOR = "photo"          # T55m: "photo" (默认) / "lab" (冲印店定光的锚 m = lab_anchor, 即 T55d 的印片位置; 只为对照) /
                               #   "off" (不处理截断, = T55j–T55l; 只为对照)


def clip_anchor(ex, m_lab):
    """T55m: 截断像素上该片印片位置 u_film = D̄ − m_c 的锚 (每层)。"photo": 照片的中灰 (线性 0.18, 码值 118, u_p = 0) 在该片上的
    平均密度 —— 该片的密度轴与照片的影调轴在同一点对齐 (含滤镜、测光、曝光补偿), 不随画面内容与定光变。"lab": 冲印店定光的锚
    (T55d 的印片位置; 自动定光时随整帧平均变, 例如大片过曝的画面把锚推高、该片把亮部印暗)。"""
    if CLIP_ANCHOR == "lab":
        return np.atleast_1d(np.asarray(m_lab, float))
    if CLIP_ANCHOR == "off":
        return None
    if CLIP_ANCHOR != "photo":
        raise ValueError("CLIP_ANCHOR: 'photo' / 'lab' / 'off'")
    Hg = np.asarray(ex.info["H_photo_grey"], float)
    em = ex.emulsion
    return np.atleast_1d(np.asarray(em.mean_density(Hg[0] if em.film.is_bw else Hg), float))


def _clipped_factor(fc, u, delta, g, sites):
    """T55m: 被截断的通道, 印片位置取 "与照片显示影调一致的位置里离该片自己的印片位置最近的一个":
    白端 u = max(u_p, u_film), 黑端 u = min(u_p, u_film) (负片: u 越大印得越亮)。只改 u_film 在一致区间之内的像素
    (该片自己就把它印成纸白 / 纸黑); 其余像素与 T55j 逐位相同。平均修正按这些像素自己的系综 (同 _mean_fix)。
    原位改 fc, 返回 (行, 列, 原来的 fc) 与计数。"""
    rs, cs, old, cnt = [], [], [], {}
    for side, (r, cc, uf) in sites.items():
        cnt[f"n_{side}"] = int(r.size)
        if r.size == 0:
            cnt[f"changed_{side}"] = 0
            continue
        up = u[r, cc]
        sel = uf > up if side == "hi" else uf < up
        cnt[f"moved_{side}"] = int(sel.sum())
        cnt[f"changed_{side}"] = 0
        if not sel.any():
            continue
        r, cc, uu = r[sel], cc[sel], uf[sel]
        dd = delta[r, cc]
        y1 = _mean_fix(g(uu + dd), uu, dd, g)
        y0 = g(uu)
        new = np.where(y0 > EPS, y1 / np.maximum(y0, EPS), 1.0)
        o = fc[r, cc]
        ch = new != o                                    # 黑端: g(u ≤ T⁻¹(0)) = 0, 因子本来就是 1, 不变
        cnt[f"changed_{side}"] = int(ch.sum())
        if not ch.any():
            continue
        rs.append(r[ch]); cs.append(cc[ch]); old.append(o[ch])
        fc[r[ch], cc[ch]] = new[ch]
    if not rs:
        return None, cnt
    return (np.concatenate(rs), np.concatenate(cs), np.concatenate(old)), cnt


def _software_radius(sc, mono):
    """T55m: 冲印店软件的作用半径 (输出像素, 切比雪夫距离): 3 抽头锐化 1, 高斯 (USM / 色度) 8σ (尾巴 < e^−32)。"""
    R = 1 if (sc.sharpen_kx or sc.sharpen_ky) else 0
    s = sc.usm_sigma_px if (sc.usm_amount > 0 and sc.usm_sigma_px >= 0.05) else 0.0
    if not mono and sc.chroma_sigma_px >= 0.05:
        s = max(s, sc.chroma_sigma_px)
    return R + int(np.ceil(8.0 * s))


SOFTWARE_TILE = 256            # T55m: 截断像素附近重算冲印店软件的块大小 (只影响速度)


def _software_patched(d, rc, d_old, sc, mono, ccd_axis=0):
    """T55m: 冲印店软件作用于 d (编码差, 已含截断像素的新值)。rc = (行, 列) 是改了的像素, d_old 是它们原来的值。
    整幅先按原来的值计算 (与 T55j–T55l 逐位相同), 再在改了的像素的作用半径之内, 按分块 (外加 2 倍半径的边) 用新值重算
    覆盖。作用半径之外的像素逐位不变 (8σ 之外高斯的尾巴 < e^−32, 忽略)。"""
    if rc is None or rc[0].size == 0:
        return _software_consume([d], sc, mono, ccd_axis)
    from scipy.ndimage import maximum_filter
    r, cc = rc
    new = d[r, cc].copy()
    d[r, cc] = d_old
    out = _software(d, sc, mono, ccd_axis)
    d[r, cc] = new
    del new
    R = _software_radius(sc, mono)
    h, w = d.shape[:2]
    infl = np.zeros((h, w), np.uint8)
    infl[r, cc] = 1
    if R > 0:
        infl = maximum_filter(infl, size=2 * R + 1, mode="constant")
    infl = infl.astype(bool)
    P, S = 2 * R + 2, SOFTWARE_TILE
    for y0 in range(0, h, S):
        for x0 in range(0, w, S):
            tm = infl[y0:y0 + S, x0:x0 + S]
            if not tm.any():
                continue
            wy0, wx0 = max(0, y0 - P), max(0, x0 - P)
            sub = _software(d[wy0:min(h, y0 + S + P), wx0:min(w, x0 + S + P)].copy(), sc, mono, ccd_axis)
            blk = sub[y0 - wy0:y0 - wy0 + tm.shape[0], x0 - wx0:x0 - wx0 + tm.shape[1]]
            out[y0:y0 + S, x0:x0 + S][tm] = blk[tm]
    return out


def lab_anchor(ex, Dm, timing="auto", g=None):
    """冲印店定光: 每层底片密度的锚点 m (该密度印成码值 118)。full 与 grain 模式共用 (T55j 起 grain 模式的颗粒传递不再用它)。
    timing "auto": 冲印店自动定光 (同 filmlab T47 的预扫), 只校正曝光、保持中性平衡 (T55j): 黑白 = 无颗粒密度的整帧平均;
        彩色 = 该片中性灰在曝光 H* 下的三层密度, H* 使其 BT.601 加权密度等于整帧平均密度的同一加权 (颜色不随画面内容变)。
        依据: RPL 32 帧彩负的扫描, 整帧平均颜色保留 (ln R/G 中位 +0.26、ln B/G −0.26), 中性墙接近中性 (+0.04 / −0.09);
        灰世界分数 a = −0.07 ± 0.05 (R/G)、−0.17 ± 0.06 (B/G) (validation/t55j_fixes.py)。
    "greyworld": 每层各自把整帧平均印成中灰 (= 灰世界自动色彩平衡; T55b–T55i 的 "auto", 只为对照)。
    "fixed": 测光中灰 (H = 10/EI) 的平均密度。
    g (T55p): 已算好的整帧平均 Dm.reshape(-1, layers).mean(0) (分条管线), 此时 Dm 可为 None。"""
    em = ex.emulsion
    if g is None:
        layers = Dm.shape[-1]
        g = Dm.reshape(-1, layers).mean(0)
    layers = len(g)
    if timing == "greyworld" or (timing == "auto" and layers == 1):
        return g
    if timing == "auto":
        w = LUMA_601
        target = float(w @ g)
        lo, hi = -8.0, 4.0                                               # log10 H (lux·s)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(w @ em.mean_density(np.full(3, 10.0 ** mid))) < target:
                lo = mid
            else:
                hi = mid
        return np.asarray(em.mean_density(np.full(3, 10.0 ** (0.5 * (lo + hi)))), float)
    if timing == "fixed":
        Hg = ex.info["H_grey_lux_s"]
        return np.atleast_1d(em.mean_density(Hg if em.film.is_bw else np.full(3, Hg)))
    raise ValueError("timing: 'auto' / 'greyworld' / 'fixed'")


def finish_lab(ex, rr, aux=None, mode="grain", lab="rpl_noritsu", timing="auto", scanner_key=None, release=False,
               print_position="photo"):
    """T55b 的步骤 4–5 (冲印店实测影调)。返回 (线性输出, 信息)。见模块说明。"""
    from .labtone import tone
    em, rgb = ex.emulsion, ex.rgb
    f = em.film
    h, w = rgb.shape[:2]
    sc = get_scanner(scanner_key)
    grid = ex.info.get("scan_grid")
    ccd = grid["ccd_axis"] if grid else 0
    lab_px = None if (sc is None or grid or sc.native) else sc.pitch_um * format_long_mm(ex.format) / 36.0 / ex.px_um
    layers = 1 if f.is_bw else 3
    D = rr.density.reshape(h, w, layers)
    Dm = rr.mean.reshape(h, w, layers)
    info = dict(mode=mode, lab=lab, method=rr.method, scanner=None if sc is None else sc.name, lab_px=lab_px)
    reversal = em.path == "dye" and em.curve.design == "reversal"
    dec = lambda c: srgb_decode(np.clip(c, 0.0, 255.0) / 255.0)
    if mode == "full":
        if lab_px is not None:                                  # 扫描光学 (透射率上) + 孔径 (T51 的口径)
            D = np.stack([-np.log10(np.clip(_box(_gauss(10.0 ** -D[..., c], sc.optics_px), lab_px), 1e-12, None))
                          for c in range(layers)], -1)
        if reversal:
            Dmin = em.curve.density_curves.min(0)
            out = 10.0 ** -(D - Dmin[None, None, :])
            info["scan"] = dict(kind="reversal_transmittance", D_min=Dmin.tolist())
        else:
            T = tone(lab, "bw" if f.is_bw else "colour")
            m = lab_anchor(ex, Dm, timing)
            code = np.empty(D.shape)                            # T55k: 逐通道写入 (= np.stack, 同一数值)
            for c in range(layers):
                code[..., c] = T[c].code_of(D[..., c] - m[c])
            if release:
                D = Dm = None; rr.density = rr.mean = rr.exposure = None; ex.rgb = None
            out = dec(code); del code
            info["scan"] = dict(kind="lab_tone", timing=timing, D_anchor=np.asarray(m).tolist())
        res = np.repeat(out, 3, -1) if layers == 1 else out
        del out
        if sc is not None:
            box = [srgb_encode(res)]; del res
            res = srgb_decode(_software_consume(box, sc, mono=f.is_bw, ccd_axis=ccd))
        if ex.mono_input and layers == 1:
            res = res[..., 0]
        return res, info
    if mode != "grain":
        raise ValueError("mode: 'grain' / 'full'")
    # grain 模式作用在照片显示出来的样子上: 线性值 > 1 (HDR 输入) 显示为白, 按 1 处理 (否则中性限制会把 HDR 高光压暗、改变影调)
    G = ex.gamut
    rel_rgb = release and ex.own                                         # T55p: 调用者的数组 (ex.own = False) 不原位改写
    if G is not None:
        # T55l: 广色域照片 (Display P3 / Adobe RGB / ProPhoto / RAW): 显示出来的样子 = 照片自己色彩空间里截到 0–1;
        # 工作空间 (线性 sRGB 原色) 里这些颜色可以 < 0 或 > 1, 原样保留 (颗粒因子逐通道乘上去, 写文件时回到照片的空间)
        Gi = np.linalg.inv(G)
        if not rel_rgb:
            rgb = rgb.copy()
        for r0 in range(0, h, EXPOSE_ROWS):                              # 按行条原位 (内存)
            x = rgb[r0:r0 + EXPOSE_ROWS] @ G.T
            np.clip(x, 0.0, 1.0, out=x)
            rgb[r0:r0 + EXPOSE_ROWS] = x @ Gi.T
        del x
    elif rel_rgb:                                                        # T55k: ex.rgb 是 load_image 自己的副本, 原位截断 (同一结果)
        rgb = np.clip(rgb, 0.0, 1.0, out=rgb)
    else:
        rgb = np.clip(rgb, 0.0, 1.0)
    if release:                                                          # 调用者不保留渲染结果: 逐像素密度用完即放
        delta = D                                                        # T55k: 原位 (D − Dm, 同一逐元素运算), 不另占一份
        delta -= Dm
        D = None
        rr.density = None
        rr.exposure = None
    else:
        delta = D - Dm
    if lab_px is not None:
        delta = np.stack([_box(_gauss(delta[..., c], sc.optics_px), lab_px) for c in range(layers)], -1)
    film_density = aux is None                                           # T55d: 底片密度来自该片自己的光谱曝光 (expose)
    if film_density and not reversal:
        T = tone(lab, "bw" if f.is_bw else "colour")
        m = lab_anchor(ex, Dm, timing)
        if print_position == "photo":
            # T55j: 起伏 δ 属于底片 (该片自己的光谱曝光、该片的 D̄); 印片的传递属于这一点在相纸上的位置 —— grain 模式里就是
            # 照片显示出来的影调: u_p = T⁻¹(照片码值) (彩色每通道, 黑白用 BT.709 亮度)。该片印出的影调与照片相同时与 T55d 逐点相同。
            # T55m: 被截断的通道 (码值 255 / 0) 的一致位置是半直线, 取其中离该片自己的印片位置最近的一点 (_clipped_factor);
            # 黑白按亮度判断 (u_p 由亮度定; 只有亮度本身到 255 / 0 时 T⁻¹ 才不唯一)。该片的印片位置 u_film = D̄ − m_c 的锚 m_c
            # 与照片的影调同一个锚: 照片的中灰 (0.18 → 码值 118 → u_p = 0) 在该片上的平均密度 (不依赖定光, 见 clip_anchor)。
            mc = clip_anchor(ex, m)
            info["clip_anchor"] = dict(kind=CLIP_ANCHOR, D=None if mc is None else mc.tolist())
            if f.is_bw:
                Yd = rgb @ LUMA_709
                code = 255.0 * srgb_encode(Yd if G is None else np.minimum(Yd, 1.0))
                del Yd
                up = T[0].u_of(code)[..., None]
                clip = None if mc is None else [_clip_sites(code >= 255.0 - CLIP_CODE_TOL, code <= CLIP_CODE_TOL, Dm[..., 0], mc[0])]
                del code
            else:
                clip = None if mc is None else [_clip_sites(rgb[..., c] >= _V_HI, rgb[..., c] <= _V_LO, Dm[..., c], mc[c]) for c in range(3)]
                if G is None:                                            # T55k: 每通道用到时再算 (同一逐元素运算), 不存三层
                    up = _LazyU(lambda c, T=T, rgb=rgb: T[c].u_of(255.0 * srgb_encode(rgb[..., c])))
                else:                                                    # T55l: sRGB 之外的通道在色域边界上取印片位置
                    up = _LazyU(lambda c, T=T, rgb=rgb: T[c].u_of(255.0 * srgb_encode(np.minimum(rgb[..., c], 1.0))))
        elif print_position == "film":                                    # T55d: 该片自己印出的位置 (只为对照)
            up = Dm - m[None, None, :]
            clip = None
        else:
            raise ValueError("print_position: 'photo' / 'film'")
        aux = dict(kind="film", tones=T, u=up, base=None, anchor=np.asarray(m).tolist(), clip=clip)
        if release and print_position == "photo":                        # T55k: Dm 只用于定光锚点, 之后不再需要
            Dm = None
            rr.mean = None
        info["grain_density"] = "film"; info["print_position"] = print_position
        info["anchor_D"] = aux["anchor"]; info["timing"] = timing
    elif not reversal:
        info["grain_density"] = "photo"
    changed = None                                                       # T55m: 被截断而改了印片位置的像素
    if reversal:
        Dmin = em.curve.density_curves.min(0) if film_density else np.asarray(aux["D_min"])
        b = Dm                                                           # 正片: v = 10^−(D − D_min), 斜率 −1 (透射率本身)
        o = np.empty_like(rgb)
        for c in range(3):
            g = lambda x, c=c: 10.0 ** -(x - Dmin[c])
            y1 = _mean_fix(g(b[..., c] + delta[..., c]), b[..., c], delta[..., c], g)
            o[..., c] = rgb[..., c] * y1 / np.maximum(g(b[..., c]), EPS)
        info["mean_rel_shift"] = [float(np.mean(o[..., c]) / max(np.mean(rgb[..., c]), EPS) - 1) for c in range(3)]
    else:
        T = aux["tones"]
        fac = np.empty((h, w, layers)) if layers == 1 else None
        o = None if layers == 1 else np.empty_like(rgb)
        mean_fac = []
        clip = aux.get("clip")
        changed = []                                                     # T55m: 每层 (行, 列, 原来的 fc)
        for c in range(layers):
            u = aux["u"][..., c]
            g = lambda x, c=c: dec(T[c].code_of(x))
            y1 = _mean_fix(g(u + delta[..., c]), u, delta[..., c], g)
            y0 = g(u)
            fc = np.where(y0 > EPS, y1 / np.maximum(y0, EPS), 1.0)
            del y1, y0
            if clip is not None:                                         # T55m: 被截断的通道
                ch, cnt = _clipped_factor(fc, u, delta[..., c], g, clip[c])
                if ch is not None and layers == 3:                       # 彩色: 记下原来的输出值 (rgb · fc)
                    ch = (ch[0], ch[1], rgb[ch[0], ch[1], c] * ch[2])
                changed.append(ch)
                info.setdefault("clipped", []).append(cnt)
            info.setdefault("slope_code_per_D", []).append(float(np.median(T[c].slope(u))))
            mean_fac.append(float(np.mean(fc)))
            if layers == 1:
                fac[..., c] = fc
            else:                                                        # 彩色: 每层颗粒进对应通道 (= rgb * fac, 逐通道)
                o[..., c] = rgb[..., c] * fc
            del fc, u
        if clip is not None:
            aux["clip"] = None
        changed = changed if any(x is not None for x in changed) else None
        if layers == 1:
            # 黑白银粒 = 中性密度调制: 亮度 Y' = Y·k (k 对三通道相同, 色相不变)。亮的颗粒 = 该处底片密度低于平均
            # (显影晶体少于平均), 在正像上比平均亮; Y' 本身不超过冲印店影调的白 (≤ 1)。某个通道会超过正像的白 (1.0) 时,
            # 不截断亮度 (逐通道截断会改色相; 只把 k 压到 1/最亮通道会砍掉亮的颗粒、留下黑点: T55c 的分布检验),
            # 而是保持 Y' 与色相、把色度向白收 (o = Y' + t·(rgb·k − Y'), t 使最亮通道 = 1): 同相纸上接近纸白时颜色变淡。
            k = fac[..., 0]
            Yl = rgb @ LUMA_709                                          # 显示出来的照片 (已截到 0–1) 的亮度
            Yp = np.clip(Yl * k, 0.0, 1.0)
            if sc is not None:                                           # 冲印店软件 (USM) 作用于亮度的变化 (编码域), 仍是中性的
                e0 = srgb_encode(Yl)
                rc = d_old = None
                if changed is not None:                                  # T55m: 改了的像素原来的值 (同一逐元素运算)
                    r_, c_, k_old = changed[0]
                    rc, d_old = (r_, c_), srgb_encode(np.clip(Yl[r_, c_] * k_old, 0.0, 1.0)) - e0[r_, c_]
                Yp = np.clip(srgb_decode(np.clip(e0 + _software_patched(srgb_encode(Yp) - e0, rc, d_old, sc, mono=True, ccd_axis=ccd),
                                                 0.0, 1.0)), 0.0, 1.0)
                k = np.where(Yl > EPS, Yp / np.maximum(Yl, EPS), 1.0)
            if release:                                                  # T55k: 原位 (rgb 之后不再用)
                o = rgb; o *= k[..., None]; rgb = None; ex.rgb = None
            else:
                o = rgb * k[..., None]
            mx = o.max(-1) if G is None else (o @ G.T).max(-1)            # T55l: 广色域照片在它自己的空间里判断超白
            over = mx > 1.0
            if over.any():
                t = np.clip((1.0 - Yp[over]) / np.maximum(mx[over] - Yp[over], EPS), 0.0, 1.0)
                o[over] = Yp[over][:, None] + t[:, None] * (o[over] - Yp[over][:, None])
            dark = (aux["base"][..., 0] <= EPS) if aux["kind"] == "bw" else np.zeros(Yl.shape, bool)   # T55c: 全黑像素的中性颗粒
            if dark.any():
                yv = dec(T[0].code_of(aux["u"][..., 0] + delta[..., 0]))
                o[dark] = np.minimum(yv[dark], 1.0)[:, None]
            info["desaturated_fraction"] = float(np.mean(over))
        info["mean_rel_shift"] = [x - 1.0 for x in mean_fac]
        del fac
    if sc is not None and not f.is_bw:                                   # 彩色: 冲印店软件作用于编码后的差 (亮度 USM / 色度降噪)
        del delta
        enc, dec_ = (srgb_encode, srgb_decode) if G is None else (_encode_signed, _decode_signed)   # T55l: 广色域的负分量保留符号
        ev = enc(rgb)
        if release:
            rgb = None; ex.rgb = None
        d = enc(o); del o
        d -= ev                                                          # T55k: 原位 (同一逐元素运算)
        rc = d_old = None
        if changed is not None:                                          # T55m: 改了的像素 (任一通道) 原来的编码差
            M = np.zeros(d.shape[:2], bool)
            for ch in changed:
                if ch is not None:
                    M[ch[0], ch[1]] = True
            rc = np.nonzero(M); del M
            flat = rc[0].astype(np.int64) * d.shape[1] + rc[1]
            d_old = d[rc].copy()
            for c, ch in enumerate(changed):
                if ch is not None:
                    pos = np.searchsorted(flat, ch[0].astype(np.int64) * d.shape[1] + ch[1])
                    d_old[pos, c] = enc(ch[2]) - ev[ch[0], ch[1], c]
            del flat
        del changed
        d = _software_patched(d, rc, d_old, sc, mono=False, ccd_axis=ccd)
        d += ev; del ev
        if G is None:                                                    # 广色域: 截断在写文件时于照片自己的空间里做
            np.clip(d, 0.0, 1.0, out=d)
        o = dec_(d); del d
    res = o[..., 0] if (ex.mono_input and layers == 1) else o
    return res, info


EXPOSE_ROWS = 512              # T55k: 光谱曝光的行条 (只影响内存)
# T55k: 每个并行单元的峰值内存 (字节; 26 MP 原生网格实测, 见 docs T55k) —— "auto" 按可用内存的一半封顶
WORKER_BYTES = {"dye": 0.45e9, "closed_form": 0.12e9, "explicit": 0.35e9}
MAX_WORKERS = 8


def _mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    return 4e9


def _worker_kind(em, shape, px_um, method):
    from .render import choose_method
    return "dye" if em.path == "dye" else choose_method(em, shape, px_um, method)


def auto_workers(kind, workers="auto"):
    """并行数: 整数照用; "auto" = min(CPU 数, MAX_WORKERS, 可用内存的一半 / 每单元内存), 至少 1。结果与并行数无关。"""
    import os
    if workers != "auto":
        return max(1, int(workers))
    try:
        cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu = os.cpu_count() or 1
    return max(1, min(cpu, MAX_WORKERS, int(0.5 * _mem_available() // WORKER_BYTES[kind])))


def apply_to_image(image, film="kodak_trix_400", developer=None, grain_scale=1.0, format="35mm", output_px=None,
                   mode="grain", exposure_ev=0.0, metering="fixed", filter=None, filter_compensate=True, scanner="auto",
                   lab="rpl_noritsu", timing="auto", grain_density="film", seed=0, method="auto", encoding="auto", workers="auto",
                   keep_render=False, film_gauge=None):
    """给照片加银盐颗粒。返回 GrainImage (linear, info)。参数:
    image: 路径或数组 (整数 = sRGB 编码; 浮点 = 线性, encoding="srgb" 时先解码)。
    film / developer: 胶片与显影液 (films.films() / films.developers(); None = 原生冲洗)。grain_scale: 颗粒粗细 k (0.5–3)。
    format: 画幅 ("35mm", "half", "110", "645", "6x7", … 或长边 mm)。output_px: 输出长边像素 (None = 原尺寸)。
    mode: "grain" (只加颗粒, 默认) / "full" (整卷胶片: 该片的影调 + 颗粒)。exposure_ev: 曝光补偿 (档)。
    lab: 冲印店影调 (实测, data/lab_tone.json): "rpl_noritsu" (默认); None = T55 的旧做法 (场景线性 + 直线反转, 只为对照)。
    grain_density: grain 模式的颗粒: "film" (默认, T55j: 起伏 δ 来自该片自己的光谱曝光 (与 full 模式同一底片), 传递在照片
                   显示出来的影调上) / "film_print" (T55d: 传递在该片自己印出的位置, 只为对照) / "lab_negative" (T55j 的备选:
                   印成这张照片的底片 + 该片的颜色响应, 只为对照) / "photo" (T55b/c: 由照片码值经冲印店影调反推, 只为对照)。
    timing: full 模式的冲印店定光 (T55j 起 grain 模式的颗粒不再依赖它): "auto" (默认: 只校正曝光, 保持中性平衡; 彩色按中性灰
            的 BT.601 加权密度匹配整帧平均, 黑白 = 整帧平均) / "greyworld" (每通道把整帧平均印成中灰, T55b–T55i 的 "auto",
            只为对照) / "fixed" (测光中灰 → 中灰码值)。
    metering: "fixed" (线性值 0.18 = 中灰) / "average" (图像的对数平均亮度 = 中灰, 相机平均测光)。
    filter: Wratten 号 ("8", "11", "15", "25", "47", "58" …; 黑白常用; 只影响 full 模式的曝光); filter_compensate: 按中性灰补偿。
    scanner: "auto" (默认: 与 lab 同一家冲印店 —— rpl_noritsu → "noritsu_rpl" 的空间传递; lab=None 时不加) / None (不加) /
             "noritsu_rpl" / "frontier_epfl" (T51 实测的冲印店空间传递: 光学、孔径、USM、色度降噪)。
    method: 黑白颗粒的渲染法 "auto" / "explicit" / "closed_form" (见 render)。
    film_gauge: 片带 "135" / "120" (None = 由画幅推断; 线阵扫描仪的原生采样间距按片带, 见 scan_grid)。
    workers: 并行数 (T55k): "auto" (默认: CPU 数, 按可用内存封顶) 或整数。结果与 workers 无关 (逐位相同)。"""
    t0 = time.time()
    if scanner == "auto":                                        # 一家完整的冲印店: 影调与空间传递来自同一家
        scanner = LAB_SCANNER.get(lab)
    ex = expose(image, film, developer, grain_scale, format, output_px, exposure_ev, metering, filter, filter_compensate, encoding,
                _lazy=True)
    sc = get_scanner(scanner)
    grid = scan_grid(ex.rgb.shape, ex.px_um, format, sc, film_gauge)
    from . import stream
    if stream.eligible(ex, mode, lab, grain_density, keep_render, sc, grid, method, metering):
        # T55p: 分条管线 (曝光、原生网格的渲染、冲印店影调与软件都按行条; 与下面的整幅路径逐位相同, 峰值内存小得多)
        ex.info["scan_grid"] = grid
        shp = tuple(grid["shape_native"])
        nw = auto_workers(_worker_kind(ex.emulsion, shp, grid["px_native"], method), workers)
        t1 = time.time()
        res, info2 = stream.run(ex, sc, grid, seed, method, nw, timing, lab)
        t2 = time.time()
        info = dict(ex.info, **info2)
        info["seconds"] = dict(exposure=t1 - t0, grain=t2 - t1, finish=0.0, total=time.time() - t0)
        params = dict(film=ex.info["film"], developer=ex.info["developer"], grain_scale=grain_scale, format=format, mode=mode,
                      filter=filter, exposure_ev=exposure_ev, seed=seed, output_px=output_px, lab=lab, scanner=scanner, timing=timing)
        if nw > 1:
            from .render import _trim
            _trim()
        return GrainImage(res, info, None, ex.source, params)
    if ex.H is None:
        ex.H = _full_exposure(ex)
    aux = None
    H = ex.H
    if lab is not None and mode == "grain" and grain_density == "photo":     # T55b/c 的做法 (只为对照)
        H, aux = lab_grain_exposure(ex, lab)
    elif lab is not None and mode == "grain" and grain_density == "lab_negative":   # T55j 的备选 (只为对照, 见 film_grain_exposure)
        H, _ = film_grain_exposure(ex, lab)
    elif grain_density not in ("film", "lab_negative", "film_print", "photo"):
        raise ValueError("grain_density: 'film' / 'lab_negative' / 'film_print' / 'photo'")
    t1 = time.time()
    if grid is not None:                                         # T55e: 线阵 CCD 在原生间距上采样 (像素孔径 = 原生像素)
        ex.info["scan_grid"] = grid
        shp = tuple(grid["shape_native"])
        if H is ex.H:                                            # T55k: 照片网格上的曝光之后不再用 (finish 只用 ex.rgb 与 ex.info): 原位取对数
            lHp = np.clip(H, 1e-30, None, out=H); np.log(lHp, out=lHp)
        else:
            lHp = np.log(np.clip(H, 1e-30, None))
        H = None; ex.H = None
        Hn = resample2(lHp, shp) if shp != ex.rgb.shape[:2] else lHp
        del lHp
        Hn = np.exp(Hn, out=Hn)
        nw = auto_workers(_worker_kind(ex.emulsion, shp, grid["px_native"], method), workers)
        if ex.emulsion.path == "dye" and lab is not None and not keep_render:
            # T55k: 染料云的颗粒只由平均密度决定; 先算平均密度、放掉原生曝光, 再渲染 (逐位相同, 省一份原生数组)
            Dmean = ex.emulsion.mean_density(Hn)
            del Hn
            rr = render(ex.emulsion, density=Dmean, px_um=grid["px_native"], seed=seed, method=method, workers=nw, need_exposure=False)
            del Dmean
        else:
            rr = render(ex.emulsion, exposure=Hn, px_um=grid["px_native"], seed=seed, method=method, workers=nw)
            del Hn
        layers = 1 if ex.emulsion.film.is_bw else 3
        rr_native_method = rr.method
        if shp != ex.rgb.shape[:2]:
            rr = _to_output_grid(rr, shp, ex.rgb.shape[:2], layers, exposure=keep_render or lab is None)
        rr.method = rr_native_method
    else:
        nw = auto_workers(_worker_kind(ex.emulsion, ex.rgb.shape[:2], ex.px_um, method), workers)
        rr = render(ex.emulsion, exposure=H, px_um=ex.px_um, seed=seed, method=method, workers=nw)
    t2 = time.time()
    if lab is None:
        res, info2 = finish(ex, rr, mode, scanner)
    else:
        res, info2 = finish_lab(ex, rr, aux, mode, lab, timing, scanner, release=not keep_render,
                                print_position="film" if grain_density == "film_print" else "photo")
    info = dict(ex.info, **info2)
    info["seconds"] = dict(exposure=t1 - t0, grain=t2 - t1, finish=time.time() - t2, total=time.time() - t0)
    params = dict(film=ex.info["film"], developer=ex.info["developer"], grain_scale=grain_scale, format=format, mode=mode,
                  filter=filter, exposure_ev=exposure_ev, seed=seed, output_px=output_px, lab=lab, scanner=scanner, timing=timing)
    return GrainImage(res, info, rr if keep_render else None, ex.source, params)
